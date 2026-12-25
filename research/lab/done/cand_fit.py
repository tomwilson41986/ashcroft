"""cand_fit (ledger cand-fit-1225): the four boosters of the candidate's second version, kept as text for a shadow price on each morning's card.

    m    long_race_lin's settings: the race loss, every feature, the ridge column            }
    c    long_ce's: the race cross-entropy alone                                             } fitted on every row the lab may teach: 1 January 2021 to 27 March 2026
    p    long_plain's: m's ways with ordinary split points and 63 leaves of 1,000 rows       } and 1 October to 21 December 2026 less its last 40 races (the locked days between are not there)
    q    long_ce_plain's: c with the same change                                             }
    h    q as live_prices.py would have made it: fitted to 27 March 2026, the days since 1 October priced BLIND. The last-five-runs layer reads our own out-of-sample
         misses of those days, and m, c and p have theirs already (runs 51692347562 and 51700185362)

Nothing is scored. Out: the boosters and the ridge as text (research/lab/frozen.py), one price a runner for h. Check: each fit's price made again from its text.
"""
# parts: m c p q h
# live: yes
import json
import os

import numpy as np
import pandas as pd

from research.lab import candidate as cand, cells, core, frozen, linear as ln, race_trees as rt

PLAIN = {"extra_trees": False, "num_leaves": 63, "min_child_samples": 1000}
WAYS = {"m": ("main", {}, "ridge", {}), "c": ("ce", {"absolute": 0.0}, None, {}), "p": ("main_plain", {}, "sum", PLAIN), "q": ("ce_plain", {"absolute": 0.0}, None, PLAIN)}
COLUMNS = {"ridge": rt.ridge_columns, "sum": cells.sum_columns}
ROUNDS, RATE = int(os.environ.get("CAND_FIT_ROUNDS", 12000)), 0.04


def run(lab):
    k = os.environ["LAB_FOLD"]
    dev, live = lab.live_rows()
    if k == "h":
        m = {**cand.EVERY, "name": "ce_plain", "loss": "ce", "rate": RATE, "rounds": ROUNDS, "params": PLAIN}
        cand.save(lab, "cand_fit_h", live, {"ce_plain": cand.fit_member(lab, m, dev, live, "live", blind=True)})
        return
    name, loss, kind, params = WAYS[k]
    te = live[lab.race[live] > lab.race[live].max() - 40]                 # the last 40 races are not taught: their prices, results taken away, compare the text with the fit
    tr, y, held = np.setdiff1d(np.r_[dev, live], te), lab.y.copy(), {}
    y[te] = np.nan
    extra = kind and (lambda *a: COLUMNS[kind](*a, keep=frozen.keeper(kind, held)))
    (_, u), = rt.fit(cand.view(lab, _folds=[(0, tr, te)], y=y), name, **loss, extra=extra, folds=(0,), params=params, rate=RATE, rounds=ROUNDS, minutes=300.0, report=False,
                     stretch=False, whole=True, keep=lambda f, b, columns: held.update(b=b, columns=columns))
    said = {"rounds": held["b"].current_iteration(), "rate": RATE, "rows": len(tr), "first": lab.meta["race_date"].iloc[tr].min(), "last": lab.meta["race_date"].iloc[tr].max(),
            "matrix": lab.info.get("key")}
    frozen.save(core.out_dir(), name, held["b"], held["columns"], kind, held.get("form"), **said)
    x, of = pd.DataFrame(lab.X(te), columns=lab.names), {g: lab.names_of(g) for g in lab.groups()}
    again = frozen.price(x, lab.race[te], lab.meta["code"].to_numpy()[te], frozen.load(core.out_dir(), name), of, lab.info["cats"])
    off = np.abs(again - ln.logshare(u, lab.race[te]))
    core.say(f"{name}: {said}; its price made again from the text on {len(te):,} rows: mean {off.mean():.1e}, largest {off.max():.1e} apart")
    if k == "m":                                                          # what a card has to be built with
        (core.out_dir() / "frozen_lab.json").write_text(json.dumps({"names": lab.names, "groups": {n: g for g, ns in of.items() for n in ns}, "cats": lab.info["cats"]}))
    if off.max() > 1e-2 or off.mean() > 1e-4:
        raise SystemExit("the text does not give the fit's price again")


core.main(run)
