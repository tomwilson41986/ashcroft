"""The US promotion gate as code: "a pass needs the deflated Sharpe >= 0.95 with every trial counted".

That sentence is in the reading of every US registration (reports/research_ledger.jsonl: us-bsp-model-1202,
us-b2l-stream-1203, us-lay-bsp-1204) and until 4 Dec 2026 no code in us/ computed it (US review, section 2 item 8).
This module wraps research/overfit.py (dsr_check, DSR_THRESHOLD, MIN_OBS) by import and changes nothing there.

The count. A rule picked as the best of N tried is judged against the best of N rules with no edge, so N is every
rule the US programme has scored, not the rules in the test at hand:

  - the ledger: n_rules summed over every line whose tag starts 'us-' (a registration's rules; a result line may
    carry n_rules too, when a run scored more than its registration counted: the lay study's cells);
  - plus CONTEST_RULE_VARIANTS = 150, the pick rules searched to choose lines B and D, the two lines the bettor
    plays. They are not in this repository's ledger. Source: winchell_ea_ratings contests/scripts/eval_pick_rules.py,
    the ``families`` dict: 4 fixed ranks + 21 B lead thresholds (range(0, 41, 2)) + 120 D rules (6 leads x 4 x 5
    morning-line bands) + 5 morning-line-favourite rules = 150 (counted from the file, 4 Dec 2026);
  - plus ``extra_trials``: the rules of the test in hand if they are not in the ledger yet.

The series. One number a racing day: the rule's settled P&L, net of commission on each market's net winnings
(us/settle.by_day(...)["net"]). Not CLV: a mean of price ratios has a high Sharpe whatever the count
(research/overfit.dsr_check). Fewer than research.overfit.MIN_OBS (30) days never passes.

The per-trial Sharpes are not held (the ledger keeps counts, not daily series), so the spread of the trials' Sharpes
is the null's, 1 / (days - 1), as research/overfit.dsr_check does when given none.

    python -m us.gate --count                       # the count and where it comes from
    python -m us.gate --pnl daily.csv --col net     # the gate on a daily P&L file
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from research.overfit import DSR_THRESHOLD, MIN_OBS, dsr_check

LEDGER = Path(__file__).resolve().parents[1] / "reports" / "research_ledger.jsonl"
TAG_PREFIX = "us-"
#: the deflated Sharpe a pass needs: research/overfit.py's bar, named here so no bare figure sits in us/
DSR_PASS = DSR_THRESHOLD
#: the pick rules searched behind contest lines B and D (the module docstring gives the file and the sum)
CONTEST_RULE_VARIANTS = 150
CONTEST_RULE_SOURCE = "winchell_ea_ratings contests/scripts/eval_pick_rules.py (families: 4 + 21 + 120 + 5)"


def us_trials(ledger: str | Path | None = None, extra_trials: int = 0) -> dict:
    """Every US rule scored so far: the ledger's n_rules by 'us-' tag, the contest variants, and any extra."""
    path = Path(ledger) if ledger is not None else LEDGER
    by_tag: dict[str, int] = {}
    for n, raw in enumerate(path.read_text().splitlines(), 1):
        if not raw.strip():
            continue
        try:
            d = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} line {n} is not JSON: the count cannot be trusted ({exc})") from exc
        tag, k = str(d.get("tag") or ""), d.get("n_rules")
        if tag.startswith(TAG_PREFIX) and isinstance(k, int) and not isinstance(k, bool) and k > 0:
            by_tag[tag] = by_tag.get(tag, 0) + k
    extra = int(extra_trials or 0)
    if extra < 0:
        raise ValueError("extra_trials cannot lower the count")
    ledger_rules = sum(by_tag.values())
    return {"ledger": str(path), "ledger_rules": ledger_rules, "by_tag": by_tag,
            "contest_rule_variants": CONTEST_RULE_VARIANTS, "contest_rule_source": CONTEST_RULE_SOURCE,
            "extra_trials": extra, "n_trials": ledger_rules + CONTEST_RULE_VARIANTS + extra}


def gate(daily_pnl, ledger: str | Path | None = None, extra_trials: int = 0) -> dict:
    """Pass or fail for one rule's daily settled P&L (one number a racing day, net of commission), with the numbers.

    ``passed`` is True only with at least MIN_OBS days and a deflated Sharpe at or above DSR_PASS, deflated by every
    US trial (``us_trials``). The threshold and the minimum days are research/overfit.py's and cannot be passed in:
    a gate with a movable bar is not a gate."""
    r = np.asarray(list(daily_pnl.values()) if isinstance(daily_pnl, dict) else daily_pnl, float)
    r = r[np.isfinite(r)]
    trials = us_trials(ledger, extra_trials)
    res = dsr_check(r, trials["n_trials"], threshold=DSR_PASS, min_obs=MIN_OBS)
    return {"passed": bool(res["passed"]), "rule": f"deflated Sharpe >= {DSR_PASS} with every US trial counted, "
                                                     f"on at least {MIN_OBS} days of settled P&L",
            "days": int(len(r)), "total_pnl": round(float(r.sum()), 2) if len(r) else 0.0,
            "mean_daily_pnl": round(float(r.mean()), 4) if len(r) else None,
            "sharpe_daily": res.get("sharpe"), "sharpe_needed": res.get("sr_star"), "dsr": res.get("dsr"),
            "dsr_pass": DSR_PASS, "min_days": MIN_OBS, "n_trials": trials["n_trials"],
            "sr_variance_source": res.get("sr_variance_source"), "reason": res.get("reason", ""), "trials": trials}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--count", action="store_true", help="print the US trial count and stop")
    ap.add_argument("--pnl", help="a CSV with one row a racing day")
    ap.add_argument("--col", default="net", help="the daily P&L column (us/settle.by_day writes 'net')")
    ap.add_argument("--extra-trials", type=int, default=0, help="rules of the test in hand not yet in the ledger")
    a = ap.parse_args(argv)
    if a.count or not a.pnl:
        print(json.dumps(us_trials(extra_trials=a.extra_trials), indent=1))
        return 0
    import pandas as pd
    out = gate(pd.read_csv(a.pnl)[a.col], extra_trials=a.extra_trials)
    print(json.dumps(out, indent=1))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
