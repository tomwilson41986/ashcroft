"""live_prices_plain: done/live_prices.py for one booster more, long_plain's settings (long_sum with ordinary split points and 63 leaves of 1,000): blind as they were. What follows is that
file's own account.

live_prices: the trees that may stand in tonight's candidate, fitted once on every development row (1 January 2021 to 27 March 2026), pricing the runners of
1 October to 21 December 2026 BLIND: those days' results are taken away before anything is fitted, nothing about how well a price did is printed, and nothing
is chosen here. Which of them the candidate is made of is fixed on the folds and written in the ledger before research/queries reads the prices, once, on the
books the trader recorded.
    m    main: the race loss, every feature, the cross-fitted sum as a column (long_race_lin's settings)
    c    ce: the race cross-entropy alone, every feature (long_ce's settings)
    t    twin: today's way of learning, runner by runner, without composite, class_move and the seven blocks, the same rounds and rate
12,000 rounds at 0.04, 63 bins, seed 42, each. A fit the clock would cut is an error, not a price.
"""
# parts: p
# live: yes
import os

from research.lab import candidate as cand, core

LONG = {"rate": 0.04, "rounds": 12000}
MEMBERS = {"p": {"name": "main", "loss": "race", "extras": ["sum"], "params": {"extra_trees": False, "num_leaves": 63, "min_child_samples": 1000}}}


def run(lab):
    k = os.environ["LAB_FOLD"]
    dev, live = lab.live_rows()
    m = {**cand.EVERY, **LONG, **MEMBERS[k]}
    cand.save(lab, f"live_prices_plain_{k}", live, {m["name"]: cand.fit_member(lab, m, dev, live, "live", blind=True)})


core.main(run)
