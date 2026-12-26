"""Simulation core: measurement-uncertainty rerun model, agreement metrics,
APS derivation, bias x CV grid, method profiles, conditional misclassification
and the pre-IDMS calibration scenario.

Measurement model (modified Boyd-Bruns, as in the APS Calculator,
Cubukcu et al. CCLM 2024;62:597-607):

    Scr_sim = Scr_orig * (1 + b) * (1 + z * u_rel),   z ~ N(0, 1)

with b = 0 in the primary (MU-only) analysis. Simulated creatinine is rounded
to the reporting precision before it enters the kidney-function equation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import equations as eq

# ---------------------------------------------------------------------------
# Analyses: which equation is classified against which decision limits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Analysis:
    name: str
    equation: str                 # "CG", "CKD-EPI 2021" or "EKFC"
    cuts: tuple[float, ...]       # decision limits, ascending
    unit: str


KDIGO_CUTS = (15.0, 30.0, 45.0, 60.0, 90.0)
DRUG_CUTS = (30.0, 50.0)
DRUG_CUTS_SENS = (15.0, 30.0, 50.0, 60.0)

DEFAULT_ANALYSES = (
    Analysis("KDIGO / CKD-EPI 2021", "CKD-EPI 2021", KDIGO_CUTS, "mL/min/1.73 m2"),
    Analysis("KDIGO / EKFC", "EKFC", KDIGO_CUTS, "mL/min/1.73 m2"),
    Analysis("Drug dosing / CG", "CG", DRUG_CUTS, "mL/min"),
)

SENSITIVITY_ANALYSES = (
    Analysis("Drug dosing (15/30/50/60) / CG", "CG", DRUG_CUTS_SENS, "mL/min"),
)

AGREEMENT_TARGETS = {"minimum": 0.90, "desirable": 0.95, "optimum": 0.99}

# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------


def round_to(x: np.ndarray, step: float | None) -> np.ndarray:
    """Round to reporting precision (step in mg/dL). None = no rounding."""
    if not step:
        return x
    return np.round(x / step) * step


def kfun(df: pd.DataFrame, equation: str, scr: np.ndarray) -> np.ndarray:
    """Kidney-function value for every patient given a creatinine vector."""
    weight = df["weight"].to_numpy() if equation == "CG" else None
    return eq.compute(equation, scr, df["age"].to_numpy(), df["female"].to_numpy(), weight)


def categorise(values: np.ndarray, cuts: Sequence[float]) -> np.ndarray:
    """Category index; a value equal to a cut belongs to the upper category
    (e.g. eGFR 60 -> G2, CrCl 30 -> '30-49')."""
    return np.digitize(values, cuts, right=False)


def weighted_mean(x: np.ndarray, w: np.ndarray | None, axis=-1) -> np.ndarray:
    if w is None:
        return x.mean(axis=axis)
    return (x * w).sum(axis=axis) / w.sum()


# ---------------------------------------------------------------------------
# Agreement metrics
# ---------------------------------------------------------------------------


def agreement_metrics(cat_true: np.ndarray, cat_sim: np.ndarray, cuts: Sequence[float],
                      w: np.ndarray | None = None) -> dict:
    """Overall agreement plus per-threshold sensitivity, specificity, agreement.

    For threshold k, 'positive' means below the threshold (reduced function).
    Works on the last axis, so cat_sim may be (m, n) with cat_true (n,).
    """
    out = {"overall": weighted_mean((cat_true == cat_sim).astype(float), w)}
    for k, c in enumerate(cuts):
        pos_t = cat_true <= k          # below cut k
        pos_s = cat_sim <= k
        tp = weighted_mean((pos_t & pos_s).astype(float), w)
        tn = weighted_mean((~pos_t & ~pos_s).astype(float), w)
        p = weighted_mean(pos_t.astype(float), w)
        out[f"agree_{c:g}"] = tp + tn
        # NaN (same shape as tp) when nobody is below / above the cut, so curve lengths stay equal
        out[f"sens_{c:g}"] = tp / p if np.all(p > 0) else np.full_like(np.asarray(tp, float), np.nan)
        out[f"spec_{c:g}"] = tn / (1 - p) if np.all(p < 1) else np.full_like(np.asarray(tn, float), np.nan)
    return out


# ---------------------------------------------------------------------------
# Primary analysis: APS for measurement uncertainty (no bias)
# ---------------------------------------------------------------------------


@dataclass
class APSSettings:
    urel_grid: np.ndarray = field(default_factory=lambda: np.round(np.arange(0, 33.35, 0.1), 1))  # %
    n_seeds: int = 40
    base_seed: int = 20261114
    round_step: float | None = 0.01      # mg/dL (NHANES reports 2 decimals)
    use_weights: bool = True
    chunk: int = 40                      # urel values per vectorised block


def agreement_curves(df: pd.DataFrame, analysis: Analysis, settings: APSSettings,
                     bias: float = 0.0) -> dict[str, np.ndarray]:
    """Agreement metric curves, shape (n_seeds, len(urel_grid)) per metric."""
    scr = df["scr"].to_numpy(float)
    w = df["wt"].to_numpy(float) if (settings.use_weights and "wt" in df) else None
    cat_true = categorise(kfun(df, analysis.equation, scr), analysis.cuts)
    grid = settings.urel_grid / 100.0
    curves: dict[str, list] = {}
    for s in range(settings.n_seeds):
        rng = np.random.default_rng(settings.base_seed + s)
        z = rng.standard_normal(scr.size)       # one draw per patient and seed (APS Calculator)
        rows: dict[str, list] = {}
        for i0 in range(0, grid.size, settings.chunk):
            u = grid[i0:i0 + settings.chunk, None]
            sim = scr[None, :] * (1 + bias) * (1 + z[None, :] * u)
            sim = np.clip(round_to(sim, settings.round_step), 0.05, None)
            cat_sim = categorise(_kfun_2d(df, analysis.equation, sim), analysis.cuts)
            m = agreement_metrics(cat_true, cat_sim, analysis.cuts, w)
            for k, v in m.items():
                rows.setdefault(k, []).append(np.atleast_1d(v))
        for k, v in rows.items():
            curves.setdefault(k, []).append(np.concatenate(v))
    return {k: np.vstack(v) for k, v in curves.items()}


def _kfun_2d(df: pd.DataFrame, equation: str, sim: np.ndarray) -> np.ndarray:
    age = df["age"].to_numpy()[None, :]
    female = df["female"].to_numpy()[None, :]
    weight = df["weight"].to_numpy()[None, :] if equation == "CG" else None
    return eq.compute(equation, sim, age, female, weight)


def aps_from_curve(curve: np.ndarray, grid_pct: np.ndarray, target: float) -> float:
    """Largest u_rel such that agreement >= target at it and at every smaller u_rel."""
    ok = curve >= target
    if not ok[0]:
        return 0.0
    first_fail = np.argmin(ok) if not ok.all() else ok.size
    return float(grid_pct[first_fail - 1])


def summarise_aps(curves: dict[str, np.ndarray], grid_pct: np.ndarray,
                  metric: str = "overall", targets: dict = AGREEMENT_TARGETS) -> pd.DataFrame:
    """Mean APS over seeds and empirical Monte Carlo interval (2nd and 39th
    of 40 ordered values). Legacy CSV fields ci_low/ci_high are interval bounds,
    not a confidence interval for the mean or a patient-sampling interval."""
    rows = []
    for level, t in targets.items():
        vals = np.sort([aps_from_curve(c, grid_pct, t) for c in curves[metric]])
        n = vals.size
        lo, hi = (vals[1], vals[-2]) if n >= 40 else (np.quantile(vals, 0.025), np.quantile(vals, 0.975))
        mean = vals.mean()
        # If agreement never fell below the target inside the grid, the APS is only a lower bound
        censored = bool(np.all(vals >= grid_pct[-1]))
        rows.append({"metric": metric, "level": level, "target_agreement": t,
                     "aps_urel_pct": round(mean, 2), "ci_low": lo, "ci_high": hi,
                     "rme_pct": (round(100 * (hi - lo) / (2 * mean), 2) if mean > 0 and not censored else np.nan),
                     "censored": censored,
                     "aps_report": (f">{grid_pct[-1]:g}" if censored else f"{mean:.2f}"),
                     "n_seeds": n})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Secondary analysis: bias x CV grid
# ---------------------------------------------------------------------------


def bias_cv_grid(df: pd.DataFrame, analysis: Analysis,
                 biases_pct=np.arange(-10, 10.5, 1.0), cvs_pct=np.arange(0, 10.5, 0.5),
                 n_seeds: int = 10, base_seed: int = 7, round_step: float | None = 0.01,
                 use_weights: bool = True) -> pd.DataFrame:
    """Mean overall agreement for every (bias, CV) cell."""
    settings = APSSettings(urel_grid=np.asarray(cvs_pct, float), n_seeds=n_seeds,
                           base_seed=base_seed, round_step=round_step, use_weights=use_weights)
    out = []
    for b in biases_pct:
        curves = agreement_curves(df, analysis, settings, bias=b / 100.0)
        for j, cv in enumerate(cvs_pct):
            rec = {"analysis": analysis.name, "bias_pct": b, "cv_pct": cv}
            for k, v in curves.items():
                rec[k] = float(np.nanmean(v[:, j]))
            out.append(rec)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Real-world method profiles (concentration-dependent bias and CV)
# ---------------------------------------------------------------------------


@dataclass
class MethodProfile:
    name: str
    conc_umol: np.ndarray
    bias_pct: np.ndarray
    cv_pct: np.ndarray

    def at(self, scr_mgdl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bias and CV (fractions) at the given creatinine, linear in log
        concentration, constant outside the measured range."""
        x = np.log(eq.to_umol(scr_mgdl))
        xp = np.log(self.conc_umol)
        b = np.interp(x, xp, self.bias_pct) / 100.0
        c = np.interp(x, xp, self.cv_pct) / 100.0
        return b, c


def load_profiles(csv_path: str, how: str = "median") -> list[MethodProfile]:
    """Build profiles from creatinine_bias_cv_scenarios.csv.

    how="median": one profile per method class (enzymatic, compensated Jaffe),
                  median bias and CV at each concentration.
    how="assay":  one profile per assay and method (duplicates across the two
                  SFBC papers are averaged).
    """
    d = pd.read_csv(csv_path)
    profs = []
    if how == "median":
        for m, g in d.groupby("method"):
            s = g.groupby("target_umolL")[["bias_pct", "cv_pct"]].median().sort_index()
            profs.append(MethodProfile(f"{m} (median)", s.index.to_numpy(float),
                                       s["bias_pct"].to_numpy(), s["cv_pct"].to_numpy()))
    else:
        for (m, a), g in d.groupby(["method", "assay"]):
            s = g.groupby("target_umolL")[["bias_pct", "cv_pct"]].mean().sort_index()
            profs.append(MethodProfile(f"{m}: {a}", s.index.to_numpy(float),
                                       s["bias_pct"].to_numpy(), s["cv_pct"].to_numpy()))
    return profs


def profile_agreement(df: pd.DataFrame, analysis: Analysis, profile: MethodProfile,
                      n_seeds: int = 40, base_seed: int = 99, round_step: float | None = 0.01,
                      use_weights: bool = True, include_bias: bool = True) -> dict:
    scr = df["scr"].to_numpy(float)
    w = df["wt"].to_numpy(float) if (use_weights and "wt" in df) else None
    cat_true = categorise(kfun(df, analysis.equation, scr), analysis.cuts)
    b, c = profile.at(scr)
    if not include_bias:
        b = np.zeros_like(b)
    rng = np.random.default_rng(base_seed)
    z = rng.standard_normal((n_seeds, scr.size))
    sim = np.clip(round_to(scr * (1 + b) * (1 + z * c), round_step), 0.05, None)
    cat_sim = categorise(_kfun_2d(df, analysis.equation, sim), analysis.cuts)
    m = agreement_metrics(cat_true, cat_sim, analysis.cuts, w)
    rec = {"analysis": analysis.name, "profile": profile.name, "bias_included": include_bias}
    for k, v in m.items():
        rec[k] = float(np.mean(v))
        rec[k + "_sd"] = float(np.std(v))
    return rec


# ---------------------------------------------------------------------------
# Pre-IDMS calibration scenario (Selvin et al. AJKD 2007, NHANES III Jaffe)
# ---------------------------------------------------------------------------

SELVIN_NHANES3 = (-0.184, 0.960)   # standard = a + b * original (mg/dL)


def pre_idms_creatinine(scr_std: np.ndarray, a: float = SELVIN_NHANES3[0],
                        b: float = SELVIN_NHANES3[1]) -> np.ndarray:
    """Jaffe-era (NHANES III laboratory) value that corresponds to a standardised
    (IDMS-traceable) creatinine, by inverting the Selvin calibration equation."""
    return (np.asarray(scr_std, float) - a) / b


def idms_scenario(df: pd.DataFrame, analysis: Analysis, use_weights: bool = True) -> dict:
    """Reclassification when the same patients are classified with Jaffe-era
    creatinine instead of IDMS-traceable creatinine (deterministic)."""
    scr = df["scr"].to_numpy(float)
    w = df["wt"].to_numpy(float) if (use_weights and "wt" in df) else None
    cat_std = categorise(kfun(df, analysis.equation, scr), analysis.cuts)
    cat_old = categorise(kfun(df, analysis.equation, pre_idms_creatinine(scr)), analysis.cuts)
    m = agreement_metrics(cat_std, cat_old, analysis.cuts, w)
    rec = {"analysis": analysis.name, "scenario": "pre-IDMS (Selvin NHANES III)"}
    rec.update({k: float(v) for k, v in m.items()})
    return rec


# ---------------------------------------------------------------------------
# Conditional misclassification (distribution-free)
# ---------------------------------------------------------------------------


def threshold_creatinine(equation: str, threshold: float, age: float, female: bool,
                         weight: float | None = None) -> float:
    """Creatinine (mg/dL) at which the equation equals the threshold for a profile."""
    f = lambda s: float(eq.compute(equation, s, age, female, weight)) - threshold
    return optimize.brentq(f, 0.05, 40.0)


def conditional_curve(equation: str, threshold: float, age: float, female: bool,
                      weight: float | None, bias_fn: Callable, cv_fn: Callable,
                      rel_range=(0.6, 1.6), n=401) -> pd.DataFrame:
    """P(misclassification at `threshold`) as a function of the true value,
    for one patient profile. Analytic (normal model, rounding ignored).

    bias_fn, cv_fn: functions of true creatinine (mg/dL) returning fractions.
    """
    s_t = threshold_creatinine(equation, threshold, age, female, weight)
    true_vals = threshold * np.linspace(*rel_range, n)
    # creatinine giving each true value (monotone decreasing function)
    scr_true = np.array([threshold_creatinine(equation, v, age, female, weight) for v in true_vals])
    b, c = bias_fn(scr_true), cv_fn(scr_true)
    c = np.maximum(c, 1e-9)
    # measured creatinine above s_t <=> classified below threshold
    zcrit = (s_t / (scr_true * (1 + b)) - 1) / c
    p_below = 1 - stats.norm.cdf(zcrit)
    p_mis = np.where(true_vals >= threshold, p_below, 1 - p_below)
    return pd.DataFrame({"equation": equation, "threshold": threshold, "age": age,
                         "female": female, "weight": weight, "true_value": true_vals,
                         "true_scr_mgdl": scr_true, "p_misclass": p_mis})


def empirical_conditional(df: pd.DataFrame, analysis: Analysis, threshold: float,
                          urel_pct: float, bias_pct: float = 0.0, n_rep: int = 200,
                          bin_width: float = 1.0, seed: int = 11,
                          round_step: float | None = 0.01) -> pd.DataFrame:
    """Observed misclassification probability by bins of the true value (data-driven)."""
    scr = df["scr"].to_numpy(float)
    v_true = kfun(df, analysis.equation, scr)
    below_true = v_true < threshold
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_rep, scr.size))
    sim = np.clip(round_to(scr * (1 + bias_pct / 100) * (1 + z * urel_pct / 100), round_step), 0.05, None)
    below_sim = _kfun_2d(df, analysis.equation, sim) < threshold
    p = (below_sim != below_true[None, :]).mean(axis=0)
    lo, hi = threshold * 0.5, threshold * 1.5
    keep = (v_true >= lo) & (v_true < hi)
    bins = np.floor(v_true[keep] / bin_width) * bin_width
    out = (pd.DataFrame({"bin": bins, "p": p[keep]}).groupby("bin")
           .agg(p_misclass=("p", "mean"), n=("p", "size")).reset_index())
    out.insert(0, "threshold", threshold)
    out.insert(0, "analysis", analysis.name)
    out["urel_pct"], out["bias_pct"] = urel_pct, bias_pct
    return out


def near_threshold_mask(df: pd.DataFrame, analysis: Analysis, band: float = 0.20) -> np.ndarray:
    """True for patients whose true value lies within +/-band (relative) of any cut."""
    v = kfun(df, analysis.equation, df["scr"].to_numpy(float))
    m = np.zeros(v.size, bool)
    for c in analysis.cuts:
        m |= (v >= c * (1 - band)) & (v < c * (1 + band))
    return m


def near_threshold_counts(df: pd.DataFrame, analysis: Analysis, band: float = 0.20) -> pd.DataFrame:
    """Number of patients within +/-band (relative) of each threshold."""
    v = kfun(df, analysis.equation, df["scr"].to_numpy(float))
    rows = []
    for c in analysis.cuts:
        n = int(((v >= c * (1 - band)) & (v < c * (1 + band))).sum())
        rows.append({"analysis": analysis.name, "threshold": c, "band": f"+/-{band:.0%}", "n": n})
    return pd.DataFrame(rows)
