"""Reproduce model 1b threshold-band and incremental-criterion scenarios.

Input follows the repository's generic patient CSV schema. For the eICU
reporting-resolution comparison, supply a `reporting_step` column containing
0.01 or 0.1 (mg/dL), as assigned by the source hospital's predominant format.
This script does not infer historical reporting precision from float values.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def aps_from_curve(curve, grid, target):
    """First-failure APS; target can differ between simulation seeds."""
    ok = np.asarray(curve) >= target
    if not ok[0]:
        return 0.0
    failures = np.flatnonzero(~ok)
    return float(grid[failures[0] - 1] if failures.size else grid[-1])


def summarise(values, grid):
    """40-seed empirical Monte Carlo interval, not a sampling confidence interval."""
    ordered = np.sort(np.asarray(values, dtype=float))
    lo, hi = ((ordered[1], ordered[-2]) if len(ordered) >= 40 else
              tuple(np.quantile(ordered, [0.025, 0.975])))
    mean = float(ordered.mean())
    censored = bool(np.all(ordered >= grid[-1]))
    return dict(aps_urel_pct=round(mean, 2), mc_low=float(lo), mc_high=float(hi),
                rme_pct=(round(100 * (hi - lo) / (2 * mean), 2)
                         if mean and not censored else np.nan),
                censored=censored, n_seeds=len(ordered))


def criterion_summaries(agreement, grid, allowance=0.05,
                        baselines=(1.0, 1.5, 2.0, 2.3)):
    """Absolute A(u)<=allowance and incremental A(u)-A(u0)<=allowance."""
    absolute = [aps_from_curve(c, grid, 1 - allowance) for c in agreement]
    rows = [dict(criterion="absolute", baseline_urel_pct=0.0,
                 allowance_pp=100 * allowance, **summarise(absolute, grid))]
    for baseline in baselines:
        ix = np.flatnonzero(np.isclose(grid, baseline, atol=1e-9))
        if ix.size != 1:
            raise ValueError(f"baseline {baseline:g}% is absent from uncertainty grid")
        vals = []
        for c in agreement:
            baseline_alt = 1 - c[ix[0]]
            vals.append(aps_from_curve(c, grid, 1 - baseline_alt - allowance))
        rows.append(dict(criterion="incremental", baseline_urel_pct=baseline,
                         allowance_pp=100 * allowance, **summarise(vals, grid)))
    return rows


def run_cohort(df, label, band, round_step, allowances, quick=False):
    from creatinine_aps import simulate as sim

    grid = np.round(np.arange(0, 20.05 if quick else 33.35, 0.1), 1)
    settings = sim.APSSettings(urel_grid=grid, n_seeds=10 if quick else 40,
                               round_step=round_step, use_weights="wt" in df)
    records = []
    for analysis in sim.DEFAULT_ANALYSES + sim.SENSITIVITY_ANALYSES:
        reference = sim.kfun(df, analysis.equation, df["scr"].to_numpy(float))
        for threshold in analysis.cuts:
            mask = (reference >= threshold * (1 - band)) & (reference < threshold * (1 + band))
            if mask.sum() < 100:
                continue
            sub = df.loc[mask].reset_index(drop=True)
            single = sim.Analysis(analysis.name, analysis.equation, (threshold,), analysis.unit)
            agreement = sim.agreement_curves(sub, single, settings)["overall"]
            for allowance in allowances:
                for row in criterion_summaries(agreement, grid, allowance):
                    records.append(dict(cohort=label, analysis=analysis.name,
                                        equation=analysis.equation, threshold=threshold,
                                        n=len(sub), band=band, simulated_step_mgdl=round_step,
                                        **row))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv")
    source.add_argument("--nhanes")
    source.add_argument("--knhanes")
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--cycles", nargs="*")
    parser.add_argument("--years", type=int, nargs="*")
    parser.add_argument("--scr-unit", default="mg/dL")
    parser.add_argument("--no-weights", action="store_true")
    parser.add_argument("--band", type=float, nargs="+", default=[0.10, 0.20, 0.30])
    parser.add_argument("--allowance", type=float, nargs="+", default=[0.05, 0.019],
                        help="absolute or incremental permitted reclassification fraction")
    parser.add_argument("--round", type=float, default=0.01)
    parser.add_argument("--compare-hospital-resolution", action="store_true",
                        help="requires reporting_step=0.01 or 0.1 in the input CSV")
    parser.add_argument("--quick", action="store_true", help="10 seeds; pipeline check only")
    parser.add_argument("--out", default="results/manuscript_sensitivity.csv")
    args = parser.parse_args()

    from creatinine_aps import data
    if args.csv:
        df = data.load_csv(args.csv, args.scr_unit)
    elif args.nhanes:
        df = data.load_nhanes(args.nhanes, args.cycles)
    elif args.knhanes:
        df = data.load_knhanes(args.knhanes, args.years)
    else:
        df = data.synthetic_population(300 if args.quick else 20000)
    if args.no_weights and "wt" in df:
        df = df.drop(columns="wt")
    df = df[(df.scr.between(0.05, 40)) & (df.age >= 18)]
    df = df[df.weight.between(25, 300)] if "weight" in df else df
    df = df.reset_index(drop=True)

    if any(not 0 < b < 1 for b in args.band):
        parser.error("each --band must be a proportion between 0 and 1")
    if any(not 0 < a < 1 for a in args.allowance):
        parser.error("each --allowance must be a proportion between 0 and 1")
    settings = [(df, "all", args.round)]
    if args.compare_hospital_resolution:
        if "reporting_step" not in df:
            parser.error("--compare-hospital-resolution needs reporting_step in the CSV")
        step = pd.to_numeric(df.reporting_step, errors="coerce")
        fine = df.loc[np.isclose(step, 0.01)].reset_index(drop=True)
        coarse = df.loc[np.isclose(step, 0.1)].reset_index(drop=True)
        settings = [(fine, "fine_original", 0.01),
                    (fine, "fine_simulated_coarse", 0.1),
                    (coarse, "coarse_original", 0.1)]
    rows = []
    for subset, label, round_step in settings:
        if subset.empty:
            continue
        for band in args.band:
            rows.extend(run_cohort(subset, label, band, round_step, args.allowance, args.quick))
    if not rows:
        raise ValueError("No threshold had at least 100 eligible patients")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).drop_duplicates().to_csv(out, index=False)
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
