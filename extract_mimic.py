#!/usr/bin/env python3
"""Build a creatinine analysis table from a LOCAL copy of MIMIC-IV.

Run this on your own computer only. MIMIC-IV is credentialed data: do not upload the
MIMIC files or the CSV files written here to Claude or any other online service. Only
aggregate results (the tables and figures from run_analysis.py) may be shared.

Expected layout (as downloaded from PhysioNet):
    <mimic-dir>/hosp/patients.csv.gz, d_labitems.csv.gz, labevents.csv.gz, omr.csv.gz
    <mimic-dir>/icu/chartevents.csv.gz            (only with --icu-weight; large)

One row per patient: the first blood creatinine (mg/dL) on record, age at that
measurement, sex, and the body weight (kg) closest in time to it.

Outputs (in --out-dir):
    mimic_all.csv          every adult with a creatinine (weight may be empty)
    mimic_with_weight.csv  subset with a plausible weight (use for Cockcroft-Gault and
                           for comparing all equations on one population)

Usage:
    python3 extract_mimic.py --mimic-dir /path/to/mimiciv/3.1 --out-dir mimic_tables
    python3 run_analysis.py --csv mimic_tables/mimic_with_weight.csv --round 0.1 \
        --no-weights --out sonuc_mimic
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LB_TO_KG = 0.45359237
CREATININE_BLOOD_LABELS = {"creatinine"}      # d_labitems label, fluid Blood
ICU_WEIGHT_ITEMIDS = {226512: 1.0, 224639: 1.0, 226846: 1.0, 226531: LB_TO_KG}  # -> kg
WEIGHT_RANGE_KG = (25.0, 300.0)
AGE_CAP = 90          # MIMIC-IV gives anchor_age 91 to everyone over 89


def _find(mimic: Path, rel: str) -> Path:
    for cand in (mimic / rel, mimic / (rel + ".gz"), mimic / rel.replace(".csv.gz", ".csv")):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{rel} not found under {mimic}")


def creatinine_itemids(mimic: Path) -> list[int]:
    d = pd.read_csv(_find(mimic, "hosp/d_labitems.csv.gz"))
    m = d["label"].str.strip().str.lower().isin(CREATININE_BLOOD_LABELS) & d["fluid"].str.lower().eq("blood")
    ids = sorted(d.loc[m, "itemid"].astype(int))
    if not ids:
        raise RuntimeError("no blood creatinine itemid found in d_labitems")
    return ids


def first_creatinine(mimic: Path, itemids: list[int], chunksize: int = 2_000_000) -> pd.DataFrame:
    keep = []
    cols = ["subject_id", "itemid", "charttime", "valuenum", "valueuom"]
    for ch in pd.read_csv(_find(mimic, "hosp/labevents.csv.gz"), usecols=cols, chunksize=chunksize,
                          parse_dates=["charttime"]):
        ch = ch[ch["itemid"].isin(itemids) & ch["valuenum"].notna() & (ch["valuenum"] > 0)]
        ch = ch[ch["valueuom"].astype(str).str.lower().eq("mg/dl")]
        if len(ch):
            keep.append(ch.sort_values("charttime").groupby("subject_id", as_index=False).first())
    lab = pd.concat(keep, ignore_index=True)
    lab = lab.sort_values("charttime").groupby("subject_id", as_index=False).first()
    return lab.rename(columns={"valuenum": "scr"})[["subject_id", "charttime", "scr"]]


def add_demographics(lab: pd.DataFrame, mimic: Path) -> pd.DataFrame:
    p = pd.read_csv(_find(mimic, "hosp/patients.csv.gz"),
                    usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    d = lab.merge(p, on="subject_id", how="inner")
    d["age"] = d["anchor_age"] + d["charttime"].dt.year - d["anchor_year"]
    d["age"] = d["age"].clip(upper=AGE_CAP)
    d["female"] = d["gender"].eq("F")
    return d[d["age"] >= 18].reset_index(drop=True)


def omr_weights(mimic: Path) -> pd.DataFrame:
    o = pd.read_csv(_find(mimic, "hosp/omr.csv.gz"), parse_dates=["chartdate"],
                    usecols=["subject_id", "chartdate", "result_name", "result_value"])
    name = o["result_name"].str.strip().str.lower()
    lb = o[name.eq("weight (lbs)")].copy()
    kg = o[name.eq("weight (kg)")].copy()
    lb["kg"] = pd.to_numeric(lb["result_value"], errors="coerce") * LB_TO_KG
    kg["kg"] = pd.to_numeric(kg["result_value"], errors="coerce")
    w = pd.concat([lb, kg])[["subject_id", "chartdate", "kg"]].dropna()
    return w.rename(columns={"chartdate": "wtime"})


def icu_weights(mimic: Path, subjects: set[int], chunksize: int = 3_000_000) -> pd.DataFrame:
    keep = []
    cols = ["subject_id", "charttime", "itemid", "valuenum"]
    for ch in pd.read_csv(_find(mimic, "icu/chartevents.csv.gz"), usecols=cols, chunksize=chunksize,
                          parse_dates=["charttime"]):
        ch = ch[ch["itemid"].isin(ICU_WEIGHT_ITEMIDS) & ch["valuenum"].notna() & ch["subject_id"].isin(subjects)]
        if len(ch):
            ch = ch.assign(kg=ch["valuenum"] * ch["itemid"].map(ICU_WEIGHT_ITEMIDS))
            keep.append(ch[["subject_id", "charttime", "kg"]])
    if not keep:
        return pd.DataFrame(columns=["subject_id", "wtime", "kg"])
    return pd.concat(keep).rename(columns={"charttime": "wtime"})


def nearest_weight(d: pd.DataFrame, w: pd.DataFrame, max_days: int = 365) -> pd.Series:
    """Weight (kg) closest in time to the creatinine, within max_days, plausible range only."""
    w = w[(w["kg"] >= WEIGHT_RANGE_KG[0]) & (w["kg"] <= WEIGHT_RANGE_KG[1])]
    m = d[["subject_id", "charttime"]].merge(w, on="subject_id", how="inner")
    m["gap"] = (m["wtime"] - m["charttime"].dt.normalize()).abs().dt.days
    m = m[m["gap"] <= max_days].sort_values(["subject_id", "gap"]).groupby("subject_id").first()
    return d["subject_id"].map(m["kg"])


def build(mimic: Path, icu_weight: bool = False) -> pd.DataFrame:
    ids = creatinine_itemids(mimic)
    print(f"creatinine itemids used: {ids}")
    d = add_demographics(first_creatinine(mimic, ids), mimic)
    w = omr_weights(mimic)
    d["weight"] = nearest_weight(d, w)
    if icu_weight:
        missing = set(d.loc[d["weight"].isna(), "subject_id"])
        wi = icu_weights(mimic, missing)
        fill = nearest_weight(d[d["subject_id"].isin(missing)], wi)
        d.loc[fill.index, "weight"] = d.loc[fill.index, "weight"].fillna(fill)
    return d[["subject_id", "scr", "age", "female", "weight"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimic-dir", required=True, help="folder that contains hosp/ (and icu/)")
    ap.add_argument("--out-dir", default="mimic_tables")
    ap.add_argument("--icu-weight", action="store_true",
                    help="also use ICU chartevents weights where omr has none (reads a very large file)")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = build(Path(a.mimic_dir), a.icu_weight)
    allp = d.drop(columns="subject_id")      # no identifiers in the files we write
    allp.to_csv(out / "mimic_all.csv", index=False)
    wp = allp.dropna(subset=["weight"])
    wp.to_csv(out / "mimic_with_weight.csv", index=False)
    print(f"adults with a creatinine: n = {len(allp)}; with weight: n = {len(wp)} "
          f"({100 * len(wp) / max(len(allp), 1):.1f}%)")
    print(f"women {100 * allp['female'].mean():.1f}%; median age {allp['age'].median():.0f}; "
          f"median creatinine {allp['scr'].median():.2f} mg/dL; creatinine <1.0: "
          f"{100 * (allp['scr'] < 1.0).mean():.1f}%")


if __name__ == "__main__":
    main()
