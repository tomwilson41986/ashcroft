"""Single-feature screens for the 2yo blocks: how much each feature, alone, tells about the run (2yo model).

The owner's rule (18 Nov 2026): a test of a feature's predictiveness reads race-centred pounds beaten first and the
normalised finishing position beside it, never the win alone. On two-year-old rows of the cached feature matrix,
with the named blocks attached exactly as an arm attaches them, each feature's Spearman rank correlation with the
run's own lbsc and nfp is read per season (a feature is built from earlier days only, so this is its
out-of-sample information), with the season-to-season spread and a 90% interval from bootstrapping seasons.

    python -m juvenile.screen --feature-cache .feature_cache --start-date 2021-01-01 \\
        --blocks juv_trainer_runs,juv_trainer_intent,juv_trainer_ped,juv_trainer_imp,juv_trainer_rating \\
        --out reports/juvenile/screen_trainer
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

HOLDOUT_FROM = "2026-04-01"


def screen(df: pd.DataFrame, features: list[str], seed: int = 7, draws: int = 2000) -> list[dict]:
    from model.form_windows import run_measures
    m = run_measures(df)
    season = pd.to_datetime(df["race_date"]).dt.year.to_numpy()
    out = []
    rng = np.random.default_rng(seed)
    for f in features:
        x = pd.to_numeric(df[f], errors="coerce")
        row = {"feature": f, "coverage_pct": round(100 * float(x.notna().mean()), 1)}
        for target in ("lbsc", "nfp"):
            y = pd.Series(m[target], index=df.index)
            per = []
            for s in sorted(set(season)):
                ok = (season == s) & x.notna().to_numpy() & y.notna().to_numpy()
                if ok.sum() >= 200 and x[ok].nunique() > 1:
                    per.append((int(s), float(x[ok].rank().corr(y[ok].rank())), int(ok.sum())))
            r = np.array([p[1] for p in per])
            if len(r):
                boot = [rng.choice(r, len(r)).mean() for _ in range(draws)] if len(r) > 1 else [r[0]]
                row[f"rho_{target}"] = round(float(r.mean()), 4)
                row[f"rho_{target}_ci90"] = [round(float(np.quantile(boot, 0.05)), 4),
                                             round(float(np.quantile(boot, 0.95)), 4)]
                row[f"rho_{target}_by_season"] = {str(s): round(v, 4) for s, v, _ in per}
            else:
                row[f"rho_{target}"] = None
        out.append(row)
    return sorted(out, key=lambda r: -abs(r.get("rho_lbsc") or 0))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="horse_racing.db")
    ap.add_argument("--start-date", default="2021-01-01")
    ap.add_argument("--feature-cache", default=".feature_cache")
    ap.add_argument("--blocks", required=True)
    ap.add_argument("--out", required=True, help="path stem: writes <out>.json and <out>.md")
    a = ap.parse_args(argv)
    import evaluate_oos
    from juvenile.evaluate import two_year_old_races
    from model import blocks, feature_cache
    df, _ = feature_cache.build_or_load(lambda: evaluate_oos.build_feature_frame(a.db, a.start_date), a.db,
                                        start_date=a.start_date, cache_dir=a.feature_cache)
    names = [b.strip() for b in a.blocks.split(",") if b.strip()]
    df, cols = blocks.attach(df, names)
    df = df[two_year_old_races(df) & (df["race_date"].astype(str).str[:10] < HOLDOUT_FROM)]
    rows = screen(df, cols)
    rep = {"blocks": names, "rows": int(len(df)), "date_min": str(df["race_date"].min())[:10],
           "date_max": str(df["race_date"].max())[:10], "features": rows}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".json", "w") as f:
        json.dump(rep, f, indent=1)
    lines = [f"# racing² - 2yo feature screen ({', '.join(rep['blocks'])})\n\n{rep['rows']} two-year-old runners, {rep['date_min']} to "
             f"{rep['date_max']}; Spearman rank correlation with the run's race-centred pounds beaten (lbsc) and "
             "normalised finishing position (nfp), mean over seasons, 90% interval by season bootstrap.\n\n",
             "| feature | coverage % | rho lbsc | 90% | rho nfp | 90% |\n|---|---|---|---|---|---|\n"]
    for r in rows:
        lines.append(f"| {r['feature']} | {r['coverage_pct']} | {r.get('rho_lbsc')} | {r.get('rho_lbsc_ci90')} | "
                     f"{r.get('rho_nfp')} | {r.get('rho_nfp_ci90')} |\n")
    with open(a.out + ".md", "w") as f:
        f.write("".join(lines))
    print("".join(lines)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
