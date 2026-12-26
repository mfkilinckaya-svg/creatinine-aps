"""Prepare the first-stay eICU-CRD creatinine cohort and hospital precision.

Requires credentialed local copies of patient.csv(.gz) and lab.csv(.gz).
Hospital reporting_step is the predominant decimal form of labresulttext
among hospitals with at least 50 numeric creatinine results. Patient-level
output must remain local and is excluded from version control.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def source_file(folder, name):
    for candidate in (folder / f"{name}.csv.gz", folder / f"{name}.csv"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing {name}.csv or {name}.csv.gz in {folder}")


def decimal_step(text):
    """Classify explicit 1- or 2+-decimal numeric text, without float coercion."""
    s = text.astype("string").str.strip()
    numeric = s.str.fullmatch(r"[+]?(?:\d+\.?\d*|\.\d+)").fillna(False)
    decimals = s.str.extract(r"\.(\d+)$", expand=False).str.len()
    return pd.Series(np.where(numeric & decimals.ge(2).fillna(False), 0.01,
                              np.where(numeric & decimals.eq(1).fillna(False), 0.1, np.nan)),
                     index=text.index)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eicu-dir", required=True)
    ap.add_argument("--out", default="eicu_creatinine.csv")
    ap.add_argument("--chunksize", type=int, default=500000)
    args = ap.parse_args()
    folder = Path(args.eicu_dir)
    patient = pd.read_csv(source_file(folder, "patient"), low_memory=False)
    need = {"patientunitstayid", "uniquepid", "hospitalid", "age", "gender", "admissionweight"}
    if not need.issubset(patient):
        raise ValueError(f"patient table lacks columns {need - set(patient)}")
    patient = patient.dropna(subset=["patientunitstayid", "uniquepid"])
    patient.patientunitstayid = pd.to_numeric(patient.patientunitstayid, errors="coerce")
    patient = patient.dropna(subset=["patientunitstayid"])
    # Unit-stay ID provides the ordering here; confirm against local source metadata.
    first_stays = (patient.sort_values("patientunitstayid")
                   .drop_duplicates("uniquepid", keep="first").copy())
    hospitals = patient.set_index("patientunitstayid").hospitalid

    precision = []
    first_lab = []
    for chunk in pd.read_csv(source_file(folder, "lab"), chunksize=args.chunksize,
                             dtype={"labresulttext": "string"}, low_memory=False):
        required = {"patientunitstayid", "labname", "labresult", "labresultoffset", "labresulttext"}
        if not required.issubset(chunk):
            raise ValueError(f"lab table lacks columns {required - set(chunk)}")
        creat = chunk[chunk.labname.astype("string").str.strip().str.casefold().eq("creatinine")].copy()
        if creat.empty:
            continue
        creat.patientunitstayid = pd.to_numeric(creat.patientunitstayid, errors="coerce")
        creat.labresult = pd.to_numeric(creat.labresult, errors="coerce")
        creat = creat[creat.labresult.between(0.05, 40)].copy()
        creat["hospitalid"] = creat.patientunitstayid.map(hospitals)
        creat["step"] = decimal_step(creat.labresulttext)
        precision.append(creat.groupby(["hospitalid", "step"]).size())
        creat = creat[creat.patientunitstayid.isin(first_stays.patientunitstayid)]
        if not creat.empty:
            first_lab.append(creat[["patientunitstayid", "labresultoffset", "labresult"]])
    if not first_lab:
        raise ValueError("No creatinine results found for first ICU stays")
    prec = pd.concat(precision).groupby(level=[0, 1]).sum().unstack(fill_value=0)
    for step in (0.01, 0.1):
        if step not in prec:
            prec[step] = 0
    total = prec[0.01] + prec[0.1]
    prec["reporting_step"] = np.where((total >= 50) & (prec[0.01] > prec[0.1]), 0.01,
                                      np.where((total >= 50) & (prec[0.1] > prec[0.01]), 0.1, np.nan))
    lab = pd.concat(first_lab, ignore_index=True)
    lab.labresultoffset = pd.to_numeric(lab.labresultoffset, errors="coerce")
    lab = lab.sort_values(["patientunitstayid", "labresultoffset"]).drop_duplicates("patientunitstayid")
    out = first_stays.merge(lab, on="patientunitstayid", how="inner")
    out["reporting_step"] = out.hospitalid.map(prec.reporting_step)
    age_text = out.age.astype("string").str.strip()
    out["age"] = pd.to_numeric(age_text.str.replace(">", "", regex=False), errors="coerce")
    out.loc[age_text.str.startswith(">").fillna(False) | out.age.gt(89), "age"] = 90
    out["weight"] = pd.to_numeric(out.admissionweight, errors="coerce")
    out = out[out.age.ge(18) & out.weight.between(25, 300) &
              out.gender.astype("string").str.casefold().isin(["male", "female"])]
    result = pd.DataFrame({"scr": out.labresult, "age": out.age,
                           "female": out.gender.astype("string").str.casefold().eq("female"),
                           "weight": out.weight, "reporting_step": out.reporting_step})
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    counts = prec.reporting_step.value_counts(dropna=False)
    print(f"Hospital precision groups: {counts.to_dict()}; patient rows: {len(result)}")
    print(f"Wrote local patient-level file: {output}")


if __name__ == "__main__":
    main()
