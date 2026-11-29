# creatinine-aps

Simulation code for an indirect outcome-based (Milan model 1b) study of
**analytical performance specifications (APS) for serum creatinine** at
CKD-staging (KDIGO; CKD-EPI 2021 and EKFC) and renal drug-dosing
(Cockcroft-Gault CrCl 30 and 50 mL/min, with 15/30/50/60 as a sensitivity
analysis) decision limits.

The measurement model follows the APS Calculator (Çubukçu et al., CCLM
2024;62:597-607): `Scr_sim = Scr × (1 + b) × (1 + z × u_rel)`, with `b = 0`
in the primary analysis. Simulated creatinine is rounded to the reporting
precision before it enters the equation. APS are reported as the mean of 40
seeds with a nonparametric 95% CI (2nd and 39th sorted values) and the
relative margin of error (Çubukçu et al., CCLM 2026).

## Install

```bash
pip install -r requirements.txt
python -m pytest -q          # 18 tests: equations, loaders and simulation core
```

## Run

```bash
# 1) pipeline check on a synthetic population (not for results)
python run_analysis.py --synthetic --quick --out results/test

# 2) NHANES: put DEMO, creatinine (L40_x or BIOPRO_x) and BMX .XPT files in one folder
python run_analysis.py --nhanes data/nhanes --cycles 2011-2012 2013-2014 2015-2016 2017-2020 --out results/nhanes

# 3) KNHANES: put the hnYY_all.sas7bdat files in one folder (needs pyreadstat)
python run_analysis.py --knhanes data/knhanes --years 2016 2017 2018 2019 2020 2021 --out results/knhanes

# 4) Any other dataset (MIMIC-IV extract, local LIS) as CSV
#    columns: scr, age, sex (F/M) or female (True/False), weight [, wt]
python run_analysis.py --csv mimic.csv --scr-unit mg/dL --no-weights --out results/mimic

# 5) APS at each decision limit separately, restricted to patients near that limit
python run_per_threshold.py --csv mimic.csv --round 0.1 --no-weights --out results/mimic_thr
```

### Building a MIMIC-IV table

`extract_mimic.py` reads a local copy of MIMIC-IV and writes the CSV the runner
expects. It takes the first blood creatinine per patient, the age at that
measurement (capped at 90, since MIMIC assigns anchor_age 91 to everyone over
89), sex, and the body weight closest in time to it. Run it on your own
machine; the files it writes stay there.

```bash
python extract_mimic.py --mimic-dir /path/to/mimiciv/3.1 --out-dir mimic_tables
python run_analysis.py --csv mimic_tables/mimic_with_weight.csv --round 0.1 --no-weights --out results/mimic
```

Known limitation: the script does not yet exclude dialysis or acute kidney
injury, and roughly half of adult patients have no recorded weight, so the
Cockcroft-Gault analyses run on the subset that does.

`--round` sets the reporting interval and it matters: `0.01` for NHANES and
KNHANES, `0.1` for MIMIC-IV, about `0.011` for whole µmol/L reporting. A coarse
interval masks small analytical errors and loosens the apparent APS, markedly
so at the high-eGFR limits where creatinine is low. A full run with 20 000
people takes about 2.5 minutes on a laptop.

## What it produces

| File | Content |
|---|---|
| `tables/aps_mu.csv` | APS for u_rel (minimum 90 %, desirable 95 %, optimum 99 % agreement) by analysis, subgroup (all, age ≥65, near threshold ±20 %) and metric (overall and per cut-off) |
| `tables/curve_*.csv` | Mean agreement, sensitivity and specificity against u_rel |
| `tables/bias_cv_grid.csv` | Overall agreement over bias −10…+10 % × CV 0…10 % (secondary analysis) |
| `tables/method_profiles.csv` | Real-world enzymatic and compensated Jaffe performance (SFBC data, concentration-dependent), with and without bias |
| `tables/idms_scenario.csv` | Reclassification with Jaffe-era creatinine (Selvin 2007 NHANES III calibration), CG only |
| `tables/conditional_curves.csv` | P(misclassification) against the true value for patient profiles (distribution-free) |
| `tables/empirical_conditional_urel5.csv` | The same, observed in the data at u_rel 5 % |
| `tables/near_threshold_n.csv` | People within ±20 % of each cut-off |
| `figures/` | Fig 1 agreement vs u_rel (per subgroup), Fig 2 bias × CV heatmaps, Fig 3 conditional curves (PNG 300 dpi + PDF) |

## Reproducibility check

KNHANES 2016-2021 (n = 35 483, survey weights applied) gives a desirable APS of
**3.88 %** for `KDIGO / CKD-EPI 2021`, subgroup `all`. A run that reproduces
that number reproduces every other value in that dataset.

## Data governance

No dataset is distributed with this code and none may be committed to it.
MIMIC-IV and HiRID require the analyst's own PhysioNet credentialing and data
use agreement; their files and any patient-level table derived from them stay
on the analyst's own machine. NHANES and KNHANES are obtained from their own
providers under their own terms. `.gitignore` is written to keep data out of
the repository; check it before adding files.

## Data notes

* **NHANES**: from 2001-2002 onwards creatinine needs no recalibration
  (Selvin et al. AJKD 2007); do not use NHANES III or 1999-2000 without the
  published correction. Age is top-coded (80 or 85 years), which affects
  Cockcroft-Gault in the oldest group. Survey weights are combined across
  cycles in proportion to cycle length.
* **KNHANES**: pooled survey weights are `wt_itvex` divided by the number of
  years pooled; pregnant respondents (`HE_prg == 1`) are excluded; age is
  top-coded at 80.
* **MIMIC-IV** (PhysioNet credentialed access): creatinine from
  `hosp.labevents` (blood creatinine items, read from `d_labitems`), weight
  from `hosp.omr`, age from `hosp.patients.anchor_age`. Creatinine is reported
  at 0.1 mg/dL, so run with `--round 0.1`.
* **Real-world method data** (`data/creatinine_bias_cv_scenarios.csv`):
  Piéroni et al. CCA 2011;412:2070 (Table 2; bias computed from means vs GC-IDMS
  targets) and Boutten et al. CCA 2013;419:132 (Table 1). Values above
  174.5 µmol/L are extrapolated as constant.

## Layout

```
creatinine_aps/equations.py   CG, CKD-EPI 2021, EKFC
creatinine_aps/simulate.py    measurement model, metrics, APS, grids, profiles, IDMS, conditional curves
creatinine_aps/data.py        NHANES XPT loader, KNHANES SAS loader, CSV loader, synthetic population
creatinine_aps/plots.py       figures
run_analysis.py               command-line runner
run_per_threshold.py          APS at each decision limit separately
extract_mimic.py              build an analysis table from a local MIMIC-IV copy
tests/                        pytest
```

License: MIT.
