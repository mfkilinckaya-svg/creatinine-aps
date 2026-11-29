"""Kidney function equations used in the study.

All functions are vectorised (NumPy) and take serum creatinine in mg/dL.
Sex is coded as a boolean array ``female`` (True = female).

References
----------
Cockcroft DW, Gault MH. Nephron 1976;16:31-41.
Inker LA et al. (CKD-EPI 2021). N Engl J Med 2021;385:1737-49.
Pottel H et al. (EKFC). Ann Intern Med 2021;174:183-91.
"""
from __future__ import annotations

import numpy as np

UMOL_PER_MGDL = 88.4


def to_mgdl(scr_umol):
    return np.asarray(scr_umol, dtype=float) / UMOL_PER_MGDL


def to_umol(scr_mgdl):
    return np.asarray(scr_mgdl, dtype=float) * UMOL_PER_MGDL


def cockcroft_gault(scr, age, weight, female):
    """Creatinine clearance in mL/min (absolute, not indexed to BSA)."""
    scr = np.asarray(scr, dtype=float)
    age = np.asarray(age, dtype=float)
    weight = np.asarray(weight, dtype=float)
    female = np.asarray(female, dtype=bool)
    crcl = (140.0 - age) * weight / (72.0 * scr)
    return np.where(female, crcl * 0.85, crcl)


def ckd_epi_2021(scr, age, female):
    """Race-free CKD-EPI 2021 creatinine equation, mL/min/1.73 m2."""
    scr = np.asarray(scr, dtype=float)
    age = np.asarray(age, dtype=float)
    female = np.asarray(female, dtype=bool)
    kappa = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)
    ratio = scr / kappa
    egfr = (142.0
            * np.minimum(ratio, 1.0) ** alpha
            * np.maximum(ratio, 1.0) ** -1.200
            * 0.9938 ** age)
    return np.where(female, egfr * 1.012, egfr)


def ekfc_q(age, female):
    """EKFC Q value (median creatinine of healthy population) in mg/dL.

    Age >= 25: 0.90 (male) and 0.70 (female) mg/dL (80 and 62 umol/L).
    Age 2-25: age-dependent polynomial from Pottel et al. (values in umol/L).
    """
    age = np.asarray(age, dtype=float)
    female = np.asarray(female, dtype=bool)
    a = np.clip(age, 2.0, 25.0)
    ln_q_male = 3.200 + 0.259 * a - 0.543 * np.log(a) - 0.00763 * a ** 2 + 0.0000790 * a ** 3
    ln_q_female = 3.080 + 0.177 * a - 0.223 * np.log(a) - 0.00596 * a ** 2 + 0.0000686 * a ** 3
    q_young = np.exp(np.where(female, ln_q_female, ln_q_male)) / UMOL_PER_MGDL
    q_adult = np.where(female, 0.70, 0.90)
    return np.where(age < 25.0, q_young, q_adult)


def ekfc(scr, age, female):
    """EKFC creatinine equation, mL/min/1.73 m2 (age >= 18 used in this study)."""
    scr = np.asarray(scr, dtype=float)
    age = np.asarray(age, dtype=float)
    q = ekfc_q(age, female)
    ratio = scr / q
    alpha = np.where(ratio < 1.0, -0.322, -1.132)
    egfr = 107.3 * ratio ** alpha
    return np.where(age > 40.0, egfr * 0.990 ** (age - 40.0), egfr)


EQUATIONS = {
    "CG": "crcl",          # needs weight
    "CKD-EPI 2021": "egfr",
    "EKFC": "egfr",
}


def compute(name, scr, age, female, weight=None):
    """Dispatch by equation name."""
    if name == "CG":
        if weight is None:
            raise ValueError("Cockcroft-Gault needs weight")
        return cockcroft_gault(scr, age, weight, female)
    if name == "CKD-EPI 2021":
        return ckd_epi_2021(scr, age, female)
    if name == "EKFC":
        return ekfc(scr, age, female)
    raise KeyError(name)
