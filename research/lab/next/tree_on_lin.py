"""tree_on_lin: LightGBM started from the ridge's forecast, so the trees fit only what the sum of the features misses.

Idea: the served trees spend their rounds rebuilding sums out of steps; here lin_ridge has done the sums and the trees
(the served main member's settings) add bends and interactions. The start on the training rows is each quarter's
forecast by the ridge WITHOUT that quarter, so the trees do not learn from a start that has seen the answer.
Arms: tree_on_lin (Huber on log BSP, as served) and tree_on_lin_l1 (absolute error on the race-centred target), then
their mean. Folds 2 and 4, as the other tree files; the rounds are what fits the time, the learning rate set to suit
(served: 12,000 at 0.02): read the error by rounds before calling it a loss.

Pass: its error is below cx2's on the same rows, or its blend with cx2 beats cx2 (90% race interval below zero)."""
import gc
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from research.lab import core, linear as ln  # noqa: E402

FOLDS = (2, 4)


def run():
    import lightgbm as lgb
    lab, clock = core.open_lab(), ln.Clock()
    bsp = lab.meta["bfsp"].to_numpy(float)
    a1, a2, both = [], [], []
    todo = 2 * len(FOLDS)
    for k, tr, te in lab.folds():
        if k not in FOLDS:
            continue
        ln.say(f"fold {k}")
        d = ln.frame(lab, tr, te)
        g = ln.gram(d)
        ch = ln.select(d, g)
        s_tr, s_te = ln.without(d, g, ch), ln.predict(d, ln.final(d, g, ch)[0], d.n_tr)
        n, rows, race, ly, y = d.n_tr, d.rows, d.race, d.ly, d.y
        del d, g
        gc.collect()
        ln.say(f"  ridge: error {ln.error(s_tr, race[:n], ly[:n]).mean():.5f} on the quarters left out, "
               f"{ln.error(s_te, race[n:], ly[n:]).mean():.5f} scored")
        X, Xt = lab.X(rows[:n]), lab.X(rows[n:])
        ds = lgb.Dataset(X, label=y[:n], params=ln.DATA).construct()
        del X
        gc.collect()
        # the log price is less the log share, near enough: the book of the BSP sums to about one
        arms = (("huber on log BSP", "huber", -1.0, np.log(bsp[rows[:n]]), -ln.logshare(s_tr, race[:n]), -ln.logshare(s_te, race[n:]), a1),
                ("absolute, race-centred", "l1", 1.0, y[:n], s_tr, s_te, a2))
        for nm, obj, sign, label, i_tr, i_te, keep in arms:
            ln.say(f"  {nm}")
            ds.set_label(label)
            ds.set_init_score(i_tr)
            b, _, _ = ln.grow({**ln.SERVED, "objective": obj}, ds, clock.share(todo, overhead=6.0), 200.0, (0.02, 0.1))
            todo -= 1
            u = sign * (i_te + b.predict(Xt))
            ln.curve(b, Xt, i_te, race[n:], ly[n:], sign)
            keep.append((rows[n:], u))
            del b
        u = (ln.logshare(a1[-1][1], race[n:]) + ln.logshare(a2[-1][1], race[n:])) / 2
        both.append((rows[n:], u))
        ln.say(f"  fold {k} mean of the two: error {ln.error(u, race[n:], ly[n:]).mean():.5f}")
        del ds, Xt
        gc.collect()
    for tag, p in (("tree_on_lin", a1), ("tree_on_lin_l1", a2), ("tree_on_lin_both", both)):
        ln.report(lab, tag, p, f"(folds {FOLDS})")


if __name__ == "__main__":
    core.main(run)
