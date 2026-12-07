"""The US picks programme's stop and promote rule (reports/us_model_review_1207.md section 5, Paper-to-live gate;
ledger us-picks-programme-rule). Reads only: it prints a verdict and changes nothing (no stage, no limit, no order).

Inputs, each a file:
    --daily     the settled daily P&L at the BSP: one row a racing day, columns ``day`` and ``net`` (us/settle.by_day's
                output: commission on each market's net winnings at us.config.COMMISSION_US)
    --panel     the us-benter-hrn-psr-1205 read's JSON (us/benter.py --read): every "verdict" in it is read
    --ledger    the bettor's day ledgers (us/bets/<YYYY-MM-DD>.jsonl, us/bettor.py), for the days the day-loss stop
                fired: a line refused by the risk kernel for the day's loss (us/guard.py, status "REFUSED (risk)")

The rule, read every 30 days:
    back to paper   the panel fails; or the last WINDOW_DAYS racing days' settled P&L at the BSP has the upper end of
                    its 90% day-bootstrap interval (percentile BOOT_HI of BOOT_N resampled sums, seed BOOT_SEED) below
                    0; or the day-loss stop fired on STOP_DAYS or more of the last STOP_WINDOW ledger days
    promote         none of the above, the panel passes, and the whole settled daily P&L at the BSP passes us/gate.py
                    (the deflated Sharpe with every US trial counted, at least research.overfit.MIN_OBS days)
    hold            anything else (too few days, the panel not yet read)

The panel passes when any block's verdict is "pass"; it fails when every block's verdict is "fail" or the Holm
conditional (two conditional blocks cannot both pass: each needs the other's p at or under the first Holm level);
anything else, or no file, is pending. Fewer than WINDOW_DAYS days leaves the bootstrap rule unread.

    python -m us.programme_check --daily daily.csv --panel panel.json --ledger us_bets/*.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_DAYS = 30           # the stop rule's window: the last 30 racing days (reports/us_model_review_1207.md section 5)
BOOT_N = 10_000            # day resamples
BOOT_SEED = 20261207       # fixed, so a rerun gives the same bound
BOOT_LO, BOOT_HI = 5, 95   # percentiles of the two-sided 90% interval; the stop reads the upper one
STOP_DAYS, STOP_WINDOW = 3, 10     # the day-loss stop on 3 of the last 10 days
REFUSED = "REFUSED (risk)"
DAY_LOSS = "day loss"
DAY_FILE = re.compile(r"(\d{4}-\d{2}-\d{2})\.jsonl$")      # live ledgers only: a '_paper' file does not match


def load_daily(path) -> tuple[pd.DataFrame, dict]:
    """The daily series in day order, and its checks: rows in and out, rows dropped and why, duplicates, range."""
    d = pd.read_csv(path, dtype={"day": str})
    if not {"day", "net"} <= set(d.columns):
        raise SystemExit(f"{path}: needs columns day and net (us/settle.by_day)")
    n_in = len(d)
    d["net"] = pd.to_numeric(d["net"], errors="coerce")
    no_day, no_net = int(d["day"].isna().sum()), int(d["net"].isna().sum())
    dup = int(d["day"].duplicated().sum())
    if dup:
        raise SystemExit(f"{path}: {dup} days appear twice: one row a racing day")
    d = d.dropna(subset=["day", "net"]).sort_values("day").reset_index(drop=True)
    return d, {"rows_in": n_in, "rows_out": len(d), "dropped": {"no day": no_day, "no net": no_net},
               "duplicate_days": dup, "range": [d["day"].iloc[0], d["day"].iloc[-1]] if len(d) else None}


def boot_upper(net, n: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """The day bootstrap of the window's summed P&L: the 90% interval of the sum over resampled days."""
    v = np.asarray(net, float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n, len(v)))
    sums = v[idx].sum(1)
    return {"days": int(len(v)), "sum": round(float(v.sum()), 2),
            "ci90": [round(float(np.percentile(sums, BOOT_LO)), 2), round(float(np.percentile(sums, BOOT_HI)), 2)],
            "n": n, "seed": seed}


def _verdicts(x) -> list[str]:
    if isinstance(x, dict):
        out = [str(x["verdict"])] if "verdict" in x else []
        for k, v in x.items():
            if k != "verdict":
                out += _verdicts(v)
        return out
    if isinstance(x, list):
        return [v for y in x for v in _verdicts(y)]
    return []


def panel_status(panel: dict | None) -> tuple[str, list[str]]:
    """'pass', 'fail' or 'pending' from the panel read's verdicts (module docstring)."""
    if panel is None:
        return "pending", []
    vs = _verdicts(panel)
    if not vs:
        return "pending", vs
    if any(v == "pass" for v in vs):
        return "pass", vs
    if all(v == "fail" or v.startswith("pass only if") for v in vs):
        return "fail", vs
    return "pending", vs


def stop_days(ledgers) -> dict:
    """The live ledger days, and those on which the risk kernel refused a bet for the day's loss."""
    days, fired = set(), set()
    for p in ledgers:
        m = DAY_FILE.search(str(p))
        if not m:
            continue
        days.add(m.group(1))
        for raw in Path(p).read_text().splitlines():
            try:
                st = str(json.loads(raw).get("status") or "")
            except (ValueError, AttributeError):
                continue
            if st.startswith(REFUSED) and DAY_LOSS in st:
                fired.add(m.group(1))
                break
    last = sorted(days)[-STOP_WINDOW:]
    return {"ledger_days": len(days), "window": last, "fired": sorted(fired & set(last)),
            "fired_in_window": len(fired & set(last))}


def verdict(daily: pd.DataFrame, panel: dict | None, ledgers=(), ledger_path=None) -> dict:
    from us.gate import gate
    pst, pvs = panel_status(panel)
    out = {"rule": "us-picks-programme-rule", "panel": {"status": pst, "verdicts": pvs}}
    stops = []
    if pst == "fail":
        stops.append("the panel fails")
    last = daily.tail(WINDOW_DAYS)
    if len(last) >= WINDOW_DAYS:
        b = boot_upper(last["net"].to_numpy())
        b["range"] = [last["day"].iloc[0], last["day"].iloc[-1]]
        out["window"] = b
        if b["ci90"][1] < 0:
            stops.append(f"the last {WINDOW_DAYS} days' 90% day-bootstrap upper bound is below 0")
    else:
        out["window"] = {"days": int(len(last)), "read": f"not read: fewer than {WINDOW_DAYS} days"}
    sd = stop_days(ledgers)
    out["day_loss_stop"] = sd
    if sd["fired_in_window"] >= STOP_DAYS:
        stops.append(f"the day-loss stop fired on {sd['fired_in_window']} of the last {len(sd['window'])} days")
    g = gate(daily["net"].to_numpy(), ledger_path)
    out["gate"] = {k: g[k] for k in ("passed", "rule", "days", "total_pnl", "dsr", "n_trials", "reason")}
    if stops:
        out["verdict"], out["why"] = "back to paper", stops
    elif pst == "pass" and g["passed"]:
        out["verdict"], out["why"] = "promote", ["the panel passes and us/gate.py passes"]
    else:
        out["verdict"] = "hold"
        out["why"] = [w for w, bad in ((f"panel {pst}", pst != "pass"), ("us/gate.py does not pass", not g["passed"]))
                      if bad]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--daily", required=True, help="CSV: day, net (us/settle.by_day)")
    ap.add_argument("--panel", default=None, help="the us-benter-hrn-psr-1205 read's JSON")
    ap.add_argument("--ledger", nargs="*", default=[], help="the bettor's live day ledgers (us/bets/<day>.jsonl)")
    ap.add_argument("--research-ledger", default=None, help="reports/research_ledger.jsonl by default (us/gate.py)")
    a = ap.parse_args(argv)
    daily, checks = load_daily(a.daily)
    panel = json.loads(Path(a.panel).read_text()) if a.panel and Path(a.panel).exists() else None
    out = {"daily": checks, **verdict(daily, panel, a.ledger, a.research_ledger)}
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
