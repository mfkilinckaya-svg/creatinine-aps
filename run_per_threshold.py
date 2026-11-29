"""APS for creatinine u_rel at EACH decision threshold separately.

For every threshold c the analysis is restricted to patients whose true value lies within
+/-band of c, and agreement is the share classified on the correct side of c only.
This shows whether the requirement at low thresholds (15, 30) differs from the pooled value.

Examples
--------
python3 run_per_threshold.py --csv mimic_tables/mimic_with_weight.csv --round 0.01 --no-weights --out sonuc_mimic_thr
python3 run_per_threshold.py --nhanes nhanes --out sonuc_nhanes_thr
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from creatinine_aps import data
from creatinine_aps import simulate as sim


def per_threshold(df, settings, grid, analyses, band=0.20, min_n=100):
    rows = []
    for a in analyses:
        v = sim.kfun(df, a.equation, df["scr"].to_numpy(float))
        for c in a.cuts:
            m = (v >= c * (1 - band)) & (v < c * (1 + band))
            n = int(m.sum())
            if n < min_n:
                print(f"skip {a.name} @ {c:g}: n = {n}")
                continue
            sub = df[m].reset_index(drop=True)
            one = sim.Analysis(a.name, a.equation, (c,), a.unit)
            curves = sim.agreement_curves(sub, one, settings)
            s = sim.summarise_aps(curves, grid, metric="overall")
            s.insert(0, "n", n)
            s.insert(0, "threshold", c)
            s.insert(0, "analysis", a.name)
            rows.append(s)
            print(f"done {a.name} @ {c:g} (n = {n})")
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--nhanes")
    src.add_argument("--knhanes")
    src.add_argument("--csv")
    src.add_argument("--synthetic", action="store_true")
    ap.add_argument("--cycles", nargs="*")
    ap.add_argument("--years", nargs="*", type=int)
    ap.add_argument("--scr-unit", default="mg/dL")
    ap.add_argument("--round", type=float, default=0.01)
    ap.add_argument("--no-weights", action="store_true")
    ap.add_argument("--band", type=float, default=0.20, help="relative band around each threshold")
    ap.add_argument("--out", default="results_thr")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    if a.nhanes:
        df = data.load_nhanes(a.nhanes, a.cycles)
    elif a.knhanes:
        df = data.load_knhanes(a.knhanes, a.years)
    elif a.csv:
        df = data.load_csv(a.csv, a.scr_unit)
    else:
        df = data.synthetic_population()
    use_w = not a.no_weights and "wt" in df
    grid = np.round(np.arange(0, 20.05 if a.quick else 33.35, 0.1), 1)
    settings = sim.APSSettings(urel_grid=grid, n_seeds=10 if a.quick else 40,
                               round_step=a.round, use_weights=use_w)
    res = per_threshold(df, settings, grid, sim.DEFAULT_ANALYSES + sim.SENSITIVITY_ANALYSES, a.band)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "aps_per_threshold.csv", index=False)
    show = res[["analysis", "threshold", "n", "level", "aps_report", "ci_low", "ci_high", "rme_pct"]]
    print("\nAPS for creatinine u_rel (%), agreement at each threshold, "
          f"patients within +/-{a.band:.0%} of the threshold:\n")
    print(show.to_string(index=False))
    print(f"\nDone in {time.time() - t0:.0f} s. Output: {out.resolve()}")


if __name__ == "__main__":
    main()
