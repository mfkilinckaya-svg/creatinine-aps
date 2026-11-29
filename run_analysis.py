"""Run the full analysis and write tables and figures.

Examples
--------
python run_analysis.py --synthetic --quick                 # pipeline test, fast
python run_analysis.py --nhanes data/nhanes --out results/nhanes
python run_analysis.py --csv mimic_extract.csv --scr-unit mg/dL --out results/mimic --no-weights
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from creatinine_aps import data, plots
from creatinine_aps import simulate as sim

HERE = Path(__file__).parent
DEFAULT_SCENARIOS = HERE / "data" / "creatinine_bias_cv_scenarios.csv"

PROFILES_FOR_CURVES = {
    # name: (equation, threshold, age, female, weight, unit)
    "CG 30 mL/min, woman 80 y 60 kg": ("CG", 30, 80, True, 60, "mL/min"),
    "CG 50 mL/min, woman 80 y 60 kg": ("CG", 50, 80, True, 60, "mL/min"),
    "CG 30 mL/min, man 65 y 85 kg": ("CG", 30, 65, False, 85, "mL/min"),
    "CKD-EPI 2021 60, woman 70 y": ("CKD-EPI 2021", 60, 70, True, None, "mL/min/1.73 m2"),
    "EKFC 60, woman 70 y": ("EKFC", 60, 70, True, None, "mL/min/1.73 m2"),
    "CKD-EPI 2021 30, man 70 y": ("CKD-EPI 2021", 30, 70, False, None, "mL/min/1.73 m2"),
    "EKFC 30, man 70 y": ("EKFC", 30, 70, False, None, "mL/min/1.73 m2"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--nhanes", help="folder with NHANES .XPT files")
    src.add_argument("--knhanes", help="folder with KNHANES HNyy_ALL.sas7bdat files")
    src.add_argument("--csv", help="CSV with scr, age, sex/female, weight[, wt]")
    src.add_argument("--synthetic", action="store_true", help="synthetic test population")
    ap.add_argument("--cycles", nargs="*", help="NHANES cycles, e.g. 2011-2012 2013-2014")
    ap.add_argument("--years", nargs="*", type=int, help="KNHANES years, e.g. 2016 2017 2018")
    ap.add_argument("--scr-unit", default="mg/dL", help="unit of scr in --csv (mg/dL or umol/L)")
    ap.add_argument("--round", type=float, default=0.01,
                    help="reporting step of creatinine in mg/dL (0.01 = NHANES; 1/88.4 = whole umol/L)")
    ap.add_argument("--no-weights", action="store_true", help="ignore survey weights")
    ap.add_argument("--scenarios", default=str(DEFAULT_SCENARIOS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="10 seeds, coarse grids (testing only)")
    ap.add_argument("--max-n", type=int, default=0, help="random subsample size (0 = all)")
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    figs = out / "figures"

    # ------------------------------------------------------------------ data
    if args.nhanes:
        df = data.load_nhanes(args.nhanes, args.cycles)
    elif args.knhanes:
        df = data.load_knhanes(args.knhanes, args.years)
    elif args.csv:
        df = data.load_csv(args.csv, args.scr_unit)
    else:
        df = data.synthetic_population()
    if args.max_n and len(df) > args.max_n:
        df = df.sample(args.max_n, random_state=1).reset_index(drop=True)
    use_w = not args.no_weights and "wt" in df

    desc = {
        "n": int(len(df)), "female_pct": round(100 * df["female"].mean(), 1),
        "age_median": float(df["age"].median()), "age_iqr": df["age"].quantile([.25, .75]).tolist(),
        "age_ge_80_pct": round(100 * (df["age"] >= 80).mean(), 1),
        "scr_median_mgdl": float(df["scr"].median()),
        "weight_median": float(df["weight"].median()) if "weight" in df else None,
        "source": str(df["source"].iloc[0]), "weights_used": bool(use_w),
    }
    (out / "tables" / "descriptives.json").write_text(json.dumps(desc, indent=2))

    n_seeds = 10 if args.quick else 40
    grid = np.round(np.arange(0, 20.05 if args.quick else 33.35, 0.1), 1)
    settings = sim.APSSettings(urel_grid=grid, n_seeds=n_seeds, round_step=args.round, use_weights=use_w)
    analyses = sim.DEFAULT_ANALYSES + sim.SENSITIVITY_ANALYSES

    # ---------------------------------------- near-threshold sample sizes
    pd.concat([sim.near_threshold_counts(df, a) for a in analyses]).to_csv(
        out / "tables" / "near_threshold_n.csv", index=False)

    # ---------------------------------------- primary: APS for MU, by subgroup
    # Overall agreement in a general population is dominated by people far from the
    # cut-offs; the near-threshold subgroup shows the requirement where decisions flip.
    subgroups = {
        "all": lambda d, a: np.ones(len(d), bool),
        "age>=65": lambda d, a: (d["age"] >= 65).to_numpy(),
        "near threshold (+/-20%)": lambda d, a: sim.near_threshold_mask(d, a, 0.20),
    }
    aps_rows, curves_by = [], {g: {} for g in subgroups}
    for gname, gfun in subgroups.items():
        for a in analyses:
            sub = df[gfun(df, a)].reset_index(drop=True)
            if len(sub) < 100:
                print(f"skip {gname} / {a.name}: n = {len(sub)}")
                continue
            curves = sim.agreement_curves(sub, a, settings)
            curves_by[gname][a.name] = curves
            for m in ["overall"] + [f"agree_{c:g}" for c in a.cuts]:
                s = sim.summarise_aps(curves, grid, metric=m)
                s.insert(0, "n", len(sub))
                s.insert(0, "subgroup", gname)
                s.insert(0, "analysis", a.name)
                aps_rows.append(s)
            mean_curve = pd.DataFrame({"urel_pct": grid, **{k: v.mean(axis=0) for k, v in curves.items()}})
            mean_curve.insert(0, "subgroup", gname)
            mean_curve.insert(0, "analysis", a.name)
            mean_curve.to_csv(out / "tables" / f"curve_{_slug(gname)}_{_slug(a.name)}.csv", index=False)
    aps = pd.concat(aps_rows, ignore_index=True)
    aps.to_csv(out / "tables" / "aps_mu.csv", index=False)
    for k, gname in enumerate(subgroups):
        sel = {a.name: curves_by[gname][a.name] for a in sim.DEFAULT_ANALYSES if a.name in curves_by[gname]}
        if sel:
            plots.agreement_vs_urel(sel, grid, figs, name=f"fig1{'abc'[k]}_agreement_{_slug(gname)}",
                                    title=f"Population: {gname}")

    # ---------------------------------------- real-world method profiles
    prof_rows = []
    profiles_median = sim.load_profiles(args.scenarios, "median")
    profiles_assay = sim.load_profiles(args.scenarios, "assay")
    for gname, gfun in subgroups.items():
        for a in analyses:
            sub = df[gfun(df, a)].reset_index(drop=True)
            if len(sub) < 100:
                continue
            for p in profiles_median + profiles_assay:
                for inc in (True, False):
                    rec = sim.profile_agreement(sub, a, p, n_seeds=n_seeds, round_step=args.round,
                                                use_weights=use_w, include_bias=inc)
                    rec["subgroup"], rec["n"] = gname, len(sub)
                    prof_rows.append(rec)
    pd.DataFrame(prof_rows).to_csv(out / "tables" / "method_profiles.csv", index=False)

    # ---------------------------------------- secondary: bias x CV grid
    gb = np.arange(-10, 10.5, 2.0 if args.quick else 1.0)
    gc = np.arange(0, 10.5, 1.0 if args.quick else 0.5)
    grids = pd.concat([sim.bias_cv_grid(df, a, gb, gc, n_seeds=3 if args.quick else 10,
                                        round_step=args.round, use_weights=use_w)
                       for a in sim.DEFAULT_ANALYSES], ignore_index=True)
    grids.to_csv(out / "tables" / "bias_cv_grid.csv", index=False)
    marks = _profile_marks(profiles_median, df)
    for i, a in enumerate(sim.DEFAULT_ANALYSES):
        plots.bias_cv_heatmap(grids, a.name, figs, f"fig2{'abc'[i]}_bias_cv_{_slug(a.name)}", marks)

    # ---------------------------------------- pre-IDMS calibration scenario
    # Only for Cockcroft-Gault: CKD-EPI 2021 and EKFC were developed with standardised creatinine
    pd.DataFrame([sim.idms_scenario(df, a, use_w) for a in analyses if a.equation == "CG"]).to_csv(
        out / "tables" / "idms_scenario.csv", index=False)

    # ---------------------------------------- conditional misclassification
    cond = []
    enz = next(p for p in profiles_median if p.name.startswith("enzymatic"))
    jaf = next(p for p in profiles_median if p.name.startswith("compensated"))
    scen = {
        "u_rel 2.5%, no bias": (lambda s: np.zeros_like(s), lambda s: np.full_like(s, 0.025)),
        "u_rel 5%, no bias": (lambda s: np.zeros_like(s), lambda s: np.full_like(s, 0.05)),
        enz.name: (lambda s, p=enz: p.at(s)[0], lambda s, p=enz: p.at(s)[1]),
        jaf.name: (lambda s, p=jaf: p.at(s)[0], lambda s, p=jaf: p.at(s)[1]),
    }
    for pname, (eqn, thr, age, fem, wt, unit) in PROFILES_FOR_CURVES.items():
        for lab, (bf, cf) in scen.items():
            c = sim.conditional_curve(eqn, thr, age, fem, wt, bf, cf)
            c["profile"], c["label"], c["unit"] = pname, lab, unit
            cond.append(c)
    cond = pd.concat(cond, ignore_index=True)
    cond.to_csv(out / "tables" / "conditional_curves.csv", index=False)
    for k, pname in enumerate(PROFILES_FOR_CURVES):
        plots.conditional_curves(cond[cond["profile"] == pname], figs,
                                 f"fig3_{k + 1}_{_slug(pname)}", pname)
    emp = pd.concat([sim.empirical_conditional(df, a, c, urel_pct=5.0, round_step=args.round,
                                               n_rep=50 if args.quick else 200)
                     for a in sim.DEFAULT_ANALYSES for c in a.cuts], ignore_index=True)
    emp.to_csv(out / "tables" / "empirical_conditional_urel5.csv", index=False)

    # ---------------------------------------- summary
    summary = aps[aps["metric"] == "overall"][["analysis", "subgroup", "n", "level", "aps_report",
                                                "ci_low", "ci_high", "rme_pct"]]
    print(f"\nData: {desc['source']}, n = {desc['n']}  (weights: {use_w})")
    print("\nAPS for creatinine u_rel (%), overall agreement:")
    print(summary.to_string(index=False))
    print(f"\nDone in {time.time() - t0:.0f} s. Output: {out.resolve()}")


def _profile_marks(profiles, df):
    """Representative (bias, CV) of each method at the population median creatinine, for the heatmap."""
    s = np.array([df["scr"].median()])
    rows = []
    for p in profiles:
        b, c = p.at(s)
        rows.append({"label": p.name.replace(" (median)", ""), "bias_pct": b[0] * 100, "cv_pct": c[0] * 100})
    return pd.DataFrame(rows)


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_").lower()[:40]


if __name__ == "__main__":
    main()
