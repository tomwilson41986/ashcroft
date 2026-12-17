"""Is the lay at the SP cut when a non-runner cuts the back? (model-review-1217, hedge-trueup-after-nonrunners, step 1;
ledger hedge-trueup-1217). Read-only, descriptive, 0 rules.

The trader lays each back at the Betfair SP for a liability of matched x (matched price - 1), fixed at the fill
(trading/session.py _unhedged, _lay_at_bsp). A later non-runner cuts the back's price. Two readings stand in the
repository (TRADING.md "lay not cut" against live-by-hour-1104 "Betfair cuts the SP lay's liability"). This settles it
from Betfair's own settled figures, which the ledger's settle rows carry (settle_live: pnl_back and pnl_lay are the
profits Betfair paid on the backs and the lays, avg_price the price Betfair settled the back at, hedge_liability the
liability the trader asked the lays for).

On a WINNER whose settled price P is below its matched price Pm, the lay's loss is compared with
  (a) the liability asked (hedge_liability, about matched x (Pm - 1)): the lay was NOT cut;
  (b) matched x (P - 1): the lay WAS cut with the back.
If not cut: the excess liability e = hedge_liability - matched x (P - 1) on every reduced horse, and the day's result as
settled against the same days with e closed by a back at the BSP (winner +e, loser -e / (BSP - 1); both legs at the
BSP, so no expected return), before commission. Days 30 Sep - 16 Dec 2026, s3 trading/live/<day>/ledger.csv.
"""
import io
import os

import boto3
import numpy as np
import pandas as pd

s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")
bucket = os.environ.get("PRED_BUCKET") or "ashcroft"
pd.set_option("display.width", 250)
K = ["market_id", "selection_id"]
DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-09-30", "2026-12-16")]
rng = np.random.default_rng(7)

rows, missing = [], []
for day in DAYS:
    try:
        raw = s3.get_object(Bucket=bucket, Key=f"trading/live/{day}/ledger.csv")["Body"].read()
    except Exception:  # noqa: BLE001
        missing.append(day)
        continue
    led = pd.read_csv(io.BytesIO(raw), dtype={"market_id": str}, low_memory=False)
    for c in ("matched", "avg_price", "bsp", "selection_id", "hedge_liability", "pnl_back", "pnl_lay", "pnl"):
        if c not in led.columns:
            led[c] = np.nan
        led[c] = pd.to_numeric(led[c], errors="coerce")
    led["t"] = pd.to_datetime(led.ts, utc=True, errors="coerce")
    st = led[led.event == "settle"].sort_values("t").drop_duplicates(K, keep="last")
    st = st[K + ["result", "bsp", "avg_price", "matched", "hedge_liability", "pnl_back", "pnl_lay", "reason"]] \
        .rename(columns={"avg_price": "P", "bsp": "B", "hedge_liability": "L", "matched": "S"})
    b = led[(led.event == "back") & (led.matched > 0)].copy()
    if b.empty or st.empty:
        continue
    b["sxp"] = b.matched * b.avg_price
    hm = b.groupby(K).agg(m=("matched", "sum"), sxp=("sxp", "sum")).reset_index()
    hm["Pm"] = hm.sxp / hm.m
    to = led[(led.event == "trade_out") & led.status.isin(["PENDING", "SUCCESS"])].groupby(K).hedge_liability.sum() \
        .rename("L_asked").reset_index()
    h = st.merge(hm[K + ["Pm", "m"]], on=K, how="left").merge(to, on=K, how="left")
    h["day"] = day
    rows.append(h)

print(f"days with a ledger {len(rows)} of {len(DAYS)}; no data found: {', '.join(missing) or 'none'}")
h = pd.concat(rows, ignore_index=True)
h = h[h.result.isin(["WINNER", "LOSER"]) & (h.S > 0)]
live = h.reason.astype(str).str.contains("Betfair's record")
print(f"settled horses {len(h):,}; settled from Betfair's record {int(live.sum()):,} (only these carry Betfair's own figures)")
h = h[live & h.Pm.notna() & (h.P > 1)].copy()
h["reduced"] = h.P < h.Pm - 0.005
h["L_full"] = h.S * (h.Pm - 1)          # the liability the trader asked for at the fill
h["L_cut"] = h.S * (h.P - 1)            # the liability if Betfair cut the lay with the back
print(f"with a matched price: {len(h):,}; price reduced for a non-runner on {int(h.reduced.sum()):,} "
      f"({h.reduced.mean():.1%}); winners {int((h.result == 'WINNER').sum()):,}")
print(f"the ledger's hedge_liability against the trade_out rows' sum: median ratio "
      f"{(h.L / h.L_asked).median():.4f}; against matched x (matched price - 1): median ratio {(h.L / h.L_full).median():.4f}")

print("\n== 1. winners: the lay's settled loss against the two readings")
w = h[(h.result == "WINNER") & (h.L > 0) & (h.pnl_lay < 0)].copy()
w["loss"] = -w.pnl_lay
for name, g in (("not reduced", w[~w.reduced]), ("reduced", w[w.reduced])):
    if g.empty:
        print(f"   {name}: no data found")
        continue
    print(f"   {name}: {len(g):,} winners; lay loss GBP{g.loss.sum():,.2f}; liability asked GBP{g.L.sum():,.2f} "
          f"(loss / asked: sum {g.loss.sum() / g.L.sum():.4f}, median {(g.loss / g.L).median():.4f}); "
          f"matched x (settled price - 1) GBP{g.L_cut.sum():,.2f} (loss / that: sum {g.loss.sum() / g.L_cut.sum():.4f}, "
          f"median {(g.loss / g.L_cut).median():.4f}); back profit GBP{g.pnl_back.sum():,.2f}; "
          f"net on these winners GBP{(g.pnl_back + g.pnl_lay).sum():+,.2f}")
r = w[w.reduced]
if len(r):
    near_full = ((r.loss / r.L - 1).abs() < 0.02).mean()
    near_cut = ((r.loss / r.L_cut - 1).abs() < 0.02).mean()
    print(f"   reduced winners whose lay loss is within 2% of the liability asked: {near_full:.1%}; within 2% of "
          f"matched x (settled price - 1): {near_cut:.1%}")
    verdict = "NOT cut" if near_full > near_cut else "CUT with the back's price"
    print(f"   READING: on a reduced winner Betfair's lay at the SP is {verdict}")
    print("   the largest reduced winners:")
    print(r.assign(net=r.pnl_back + r.pnl_lay).sort_values("L", ascending=False)
          [["day", "S", "Pm", "P", "B", "L", "loss", "L_cut", "pnl_back", "net"]].head(12).round(2).to_string(index=False))

print("\n== 2. losers: the lay's profit against liability asked / (BSP - 1)")
lo = h[(h.result == "LOSER") & (h.L > 0) & (h.B > 1)].copy()
lo["exp_full"] = lo.L / (lo.B - 1)
lo["exp_cut"] = lo.L_cut / (lo.B - 1)
for name, g in (("not reduced", lo[~lo.reduced]), ("reduced", lo[lo.reduced])):
    if len(g):
        print(f"   {name}: {len(g):,} losers; lay profit GBP{g.pnl_lay.sum():,.2f}; asked / (BSP - 1) GBP{g.exp_full.sum():,.2f} "
              f"(ratio {g.pnl_lay.sum() / g.exp_full.sum():.4f}); cut reading GBP{g.exp_cut.sum():,.2f} "
              f"(ratio {g.pnl_lay.sum() / g.exp_cut.sum():.4f})")

print("\n== 3. the excess liability on reduced horses, and the day's result with it closed at the BSP (before commission)")
h["e"] = np.where(h.reduced & (h.L > 0), (h.L - h.L_cut).clip(lower=0), 0.0)
h["pnl_s"] = h.pnl_back.fillna(0) + h.pnl_lay.fillna(0)
h["adj"] = np.where(h.result == "WINNER", h.e, np.where(h.B > 1, -h.e / (h.B - 1), 0.0))
h["pnl_t"] = h.pnl_s + h.adj
red = h[h.reduced]
print(f"   reduced horses {len(red):,} on {red.day.nunique()} days; excess liability GBP{red.e.sum():,.2f} "
      f"(median GBP{red.e.median():.2f} a horse, a day mean GBP{red.groupby('day').e.sum().mean():,.2f}); "
      f"reduced winners {int((red.result == 'WINNER').sum())}: net as settled GBP{red[red.result == 'WINNER'].pnl_s.sum():+,.2f}; "
      f"reduced losers net GBP{red[red.result == 'LOSER'].pnl_s.sum():+,.2f}")
d = h.groupby("day").agg(settled=("pnl_s", "sum"), trued=("pnl_t", "sum"), excess=("e", "sum")).reset_index()
x, y = d.settled.to_numpy(), d.trued.to_numpy()
idx = rng.integers(0, len(d), (10000, len(d)))
ratio = y[idx].std(axis=1, ddof=1) / x[idx].std(axis=1, ddof=1)
dm = (y - x)[idx].mean(axis=1)
print(f"   {len(d)} days: as settled mean GBP{x.mean():+.2f} a day, sd GBP{x.std(ddof=1):.2f}, worst GBP{x.min():+.2f}; "
      f"with the excess closed mean GBP{y.mean():+.2f}, sd GBP{y.std(ddof=1):.2f}, worst GBP{y.min():+.2f}")
print(f"   sd ratio (closed / as settled) {y.std(ddof=1) / x.std(ddof=1):.4f} (90% {np.percentile(ratio, 5):.4f} to "
      f"{np.percentile(ratio, 95):.4f}); mean difference GBP{(y - x).mean():+.2f} a day (90% {np.percentile(dm, 5):+.2f} to "
      f"{np.percentile(dm, 95):+.2f})")
print("   (section 3 means something only if section 1 reads NOT cut)")
print("done")
