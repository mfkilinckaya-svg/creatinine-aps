"""Data loading: NHANES XPT files, a generic CSV, and a synthetic demo population.

Standard columns produced: scr (mg/dL), age (years), female (bool),
weight (kg), wt (survey weight, optional), source.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# NHANES file triplets (download the .XPT files from https://wwwn.cdc.gov/nchs/nhanes/).
# Creatinine: LBXSCR (mg/dL). The 2001-2002 and 2003-2004 cycles store it in L40_B / L40_C.
# Use released NHANES values: the 2007 values already incorporate the published
# standardisation adjustment; later procedures include a change to enzymatic
# measurement in 2017-2020. See cycle laboratory documentation and supplement.
NHANES_CYCLES = {
    "2001-2002": ("DEMO_B.XPT", "L40_B.XPT", "BMX_B.XPT"),
    "2003-2004": ("DEMO_C.XPT", "L40_C.XPT", "BMX_C.XPT"),
    "2005-2006": ("DEMO_D.XPT", "BIOPRO_D.XPT", "BMX_D.XPT"),
    "2007-2008": ("DEMO_E.XPT", "BIOPRO_E.XPT", "BMX_E.XPT"),
    "2009-2010": ("DEMO_F.XPT", "BIOPRO_F.XPT", "BMX_F.XPT"),
    "2011-2012": ("DEMO_G.XPT", "BIOPRO_G.XPT", "BMX_G.XPT"),
    "2013-2014": ("DEMO_H.XPT", "BIOPRO_H.XPT", "BMX_H.XPT"),
    "2015-2016": ("DEMO_I.XPT", "BIOPRO_I.XPT", "BMX_I.XPT"),
    "2017-2020": ("P_DEMO.XPT", "P_BIOPRO.XPT", "P_BMX.XPT"),
}


def _read_xpt(path: Path) -> pd.DataFrame:
    return pd.read_sas(path, format="xport", encoding="latin1")


def load_nhanes(folder: str | Path, cycles: list[str] | None = None,
                min_age: int = 18) -> pd.DataFrame:
    """Merge DEMO + creatinine + body measures for the requested cycles.

    Survey weights: MEC weight (WTMEC2YR, or WTMECPRP for 2017-2020) divided by
    the number of combined cycles; the 2017-2020 file covers 3.2 years and is
    weighted accordingly (NCHS guidance; adjust if a stricter scheme is needed).
    Age is top-coded in NHANES (80 or 85 years), which matters for Cockcroft-Gault
    and is reported as a limitation.
    """
    folder = Path(folder)
    cycles = cycles or [c for c, f in NHANES_CYCLES.items() if (folder / f[0]).exists()]
    if not cycles:
        raise FileNotFoundError(f"No NHANES DEMO files found in {folder}")
    frames, years = [], []
    for c in cycles:
        demo_f, lab_f, bmx_f = NHANES_CYCLES[c]
        demo = _read_xpt(folder / demo_f)
        lab = _read_xpt(folder / lab_f)
        bmx = _read_xpt(folder / bmx_f)
        wcol = "WTMECPRP" if "WTMECPRP" in demo else "WTMEC2YR"
        keep = ["SEQN", "RIAGENDR", "RIDAGEYR", wcol] + (["RIDEXPRG"] if "RIDEXPRG" in demo else [])
        d = (demo[keep].merge(lab[["SEQN", "LBXSCR"]], on="SEQN")
             .merge(bmx[["SEQN", "BMXWT"]], on="SEQN"))
        d = d.rename(columns={wcol: "wt_raw"})
        d["cycle"] = c
        frames.append(d)
        years.append(3.2 if c == "2017-2020" else 2.0)
    df = pd.concat(frames, ignore_index=True)
    total_years = sum(years)
    span = dict(zip(cycles, years))
    df["wt"] = df["wt_raw"] * df["cycle"].map(span) / total_years
    out = pd.DataFrame({
        "seqn": df["SEQN"].astype(int),
        "cycle": df["cycle"],
        "scr": df["LBXSCR"].astype(float),
        "age": df["RIDAGEYR"].astype(float),
        "female": df["RIAGENDR"].eq(2),
        "weight": df["BMXWT"].astype(float),
        "wt": df["wt"].astype(float),
        "pregnant": df["RIDEXPRG"].eq(1) if "RIDEXPRG" in df else False,
    })
    out = out[(out["age"] >= min_age) & ~out["pregnant"]]
    out = out.dropna(subset=["scr", "age", "weight", "wt"])
    out = out[(out["scr"] > 0) & (out["wt"] > 0)]
    out["source"] = "NHANES"
    return out.drop(columns="pregnant").reset_index(drop=True)


def load_csv(path: str | Path, scr_unit: str = "mg/dL") -> pd.DataFrame:
    """Generic CSV with columns scr, age, sex (F/M or female True/False), weight[, wt]."""
    d = pd.read_csv(path)
    if "female" not in d:
        d["female"] = d["sex"].astype(str).str.upper().str.startswith(("F", "K", "2"))
    if scr_unit.lower().startswith("umol") or scr_unit.lower().startswith("µmol"):
        d["scr"] = d["scr"] / 88.4
    d["female"] = d["female"].astype(bool)
    d["source"] = Path(path).stem
    return d.dropna(subset=["scr", "age"]).reset_index(drop=True)


def synthetic_population(n: int = 20000, seed: int = 1) -> pd.DataFrame:
    """Plausible adult population for testing the pipeline only (not for results).

    Creatinine is log-normal around sex-specific medians with an age effect and
    a 12% chronic kidney disease tail, reported to 2 decimals as in NHANES.
    """
    rng = np.random.default_rng(seed)
    age = np.clip(rng.gamma(4.0, 12.5, n) + 18, 18, 90).round()
    female = rng.random(n) < 0.52
    weight = np.where(female, rng.normal(74, 17, n), rng.normal(88, 18, n)).clip(38, 200).round(1)
    med = np.where(female, 0.72, 0.93) * (1 + 0.006 * np.clip(age - 40, 0, None))
    scr = med * np.exp(rng.normal(0, 0.16, n))
    ckd = rng.random(n) < 0.12 * (age / 60)
    scr = np.where(ckd, scr * np.exp(rng.normal(0.55, 0.45, n)).clip(1.0, None), scr)
    return pd.DataFrame({"scr": scr.round(2).clip(0.2, 15), "age": age, "female": female,
                         "weight": weight, "wt": 1.0, "source": "synthetic"})

# ---------------------------------------------------------------------------
# KNHANES (Korea National Health and Nutrition Examination Survey)
# ---------------------------------------------------------------------------
# One SAS file per survey year: hn16_all.sas7bdat (2016) ... hn24_all.sas7bdat.
# Names checked in the 2016-2024 files: HE_crea (serum creatinine, mg/dL), age,
# sex (1 = male, 2 = female), HE_wt (kg), wt_itvex (interview + examination weight),
# HE_prg (pregnant: 1 = yes, 0 = no, 8 = not applicable).
KNHANES_VARS = {
    "scr": "HE_crea",
    "age": "age",
    "sex": "sex",
    "weight": "HE_wt",
    "wt": "wt_itvex",
    "preg": "HE_prg",
}


def _read_sas(path, cols):
    try:
        import pyreadstat
        d, _ = pyreadstat.read_sas7bdat(str(path), usecols=cols)
        return d
    except ImportError:
        return pd.read_sas(path, format="sas7bdat", encoding="latin1")[cols]


def load_knhanes(folder: str | Path, years: list[int] | None = None,
                 varmap: dict | None = None, min_age: int = 18) -> pd.DataFrame:
    """Read KNHANES yearly SAS files (hnyy_all.sas7bdat) and return standard columns.

    Pregnant women (HE_prg == 1) are excluded. When several years are pooled the
    examination weight is divided by the number of years (KNHANES guidance).
    """
    folder = Path(folder)
    vm = {**KNHANES_VARS, **(varmap or {})}
    files = sorted(f for f in folder.iterdir()
                   if f.suffix.lower() == ".sas7bdat" and f.name.lower().startswith("hn")
                   and f.name.lower()[4:8] == "_all")
    if years:
        files = [f for f in files if 2000 + int(f.name[2:4]) in years]
    if not files:
        raise FileNotFoundError(f"No hnyy_all.sas7bdat files in {folder}")
    frames = []
    for f in files:
        d = _read_sas(f, list(vm.values()))
        missing = [v for v in vm.values() if v not in d.columns]
        if missing:
            raise KeyError(f"{f.name}: variables not found {missing}; pass varmap=...")
        out = pd.DataFrame({k: d[v].to_numpy() for k, v in vm.items()})
        out["year"] = 2000 + int(f.name[2:4])
        frames.append(out)
    df = pd.concat(frames, ignore_index=True)
    df["wt"] = df["wt"] / len(files)
    df["female"] = df["sex"].eq(2)
    df = df[(df["age"] >= min_age) & ~df["preg"].eq(1)]
    df = df.dropna(subset=["scr", "age", "weight", "wt"])
    df = df[(df["scr"] > 0) & (df["wt"] > 0)]
    df["source"] = "KNHANES"
    return df.drop(columns=["sex", "preg"]).reset_index(drop=True)
