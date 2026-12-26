"""Recalculate the Abbott Alinity c creatinine QC summaries from deidentified rows.

Input: data/abbott_creatinine_qc_deidentified.csv. It has no sample, operator,
instrument serial, exact timestamp, or original reagent/control lot identifiers.
The pseudonymous lot identifiers preserve the within-lot variance calculation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def pooled_within_lot(group):
    lots = group.groupby("control_lot", dropna=False).result_mgdl.agg(["size", "mean", "std"])
    degrees = lots["size"] - 1
    variance = (degrees * lots["std"].fillna(0).pow(2)).sum() / degrees.sum()
    grand_mean = np.average(lots["mean"], weights=lots["size"])
    return 100 * np.sqrt(variance) / grand_mean


def summary(df):
    df = df.copy()
    for col in ("result_mgdl", "min_mgdl", "max_mgdl"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    process = df.result_mgdl.isna()
    no_bounds = ~process & (df.min_mgdl.isna() | df.max_mgdl.isna())
    outside = ~process & ~no_bounds & (
        (df.result_mgdl < df.min_mgdl) | (df.result_mgdl > df.max_mgdl))
    accepted = df.loc[~(process | no_bounds | outside)].copy()
    counts = dict(exported=len(df), processing_error=int(process.sum()),
                  missing_limits=int(no_bounds.sum()), outside_limits=int(outside.sum()),
                  accepted=len(accepted), reagent_lots=df.reagent_lot.nunique(),
                  control_lot_level_combinations=accepted[["control_lot", "control_level"]].drop_duplicates().shape[0])
    rows = []
    for (product, level), g in accepted.groupby(["product", "control_level"]):
        if len(g) < 2:
            continue
        module_cvs = {module: pooled_within_lot(v) for module, v in g.groupby("module")}
        worst = max(module_cvs, key=module_cvs.get)
        rows.append(dict(product=product, control_level=level, mean_mgdl=g.result_mgdl.mean(),
                         accepted_n=len(g), worst_module=worst,
                         worst_module_cv_pct=module_cvs[worst],
                         both_modules_within_lot_cv_pct=pooled_within_lot(g),
                         across_all_lots_cv_pct=100 * g.result_mgdl.std(ddof=1) / g.result_mgdl.mean(),
                         module_cvs=module_cvs))
    return counts, pd.DataFrame(rows), accepted, outside


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="data/abbott_creatinine_qc_deidentified.csv")
    ap.add_argument("--out", default="results/abbott_qc_audit.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.input, dtype={"control_lot": str, "reagent_lot": str})
    counts, summary_table, accepted, outside = summary(df)
    print("Exclusions:", counts)
    print(summary_table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    # The main paper reports the Technopath concentrations around 1.96 and 5.63 mg/dL.
    if counts["exported"] == 7283:
        assert (counts["processing_error"], counts["missing_limits"],
                counts["outside_limits"], counts["accepted"]) == (405, 2, 122, 6754)
        t = summary_table[summary_table["product"] == "Technopath"].set_index("control_level")
        assert abs(t.loc["Level2", "worst_module_cv_pct"] - 4.10) < 0.015
        assert abs(t.loc["Level3", "worst_module_cv_pct"] - 3.18) < 0.015
        # Restore rejected observations to show outlier sensitivity only.
        restored = df.loc[~(df.result_mgdl.isna() | df.min_mgdl.isna() | df.max_mgdl.isna())]
        for level, expected in (("Level2", 8.67), ("Level3", 5.12)):
            g = restored[(restored["product"] == "Technopath") &
                         (restored["control_level"] == level)]
            cv = max(pooled_within_lot(v) for _, v in g.groupby("module"))
            assert abs(cv - expected) < 0.025, (level, cv)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary_table.drop(columns="module_cvs").to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
