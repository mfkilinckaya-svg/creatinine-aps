# creatinine-aps

Code for simulations of **indirect, outcome-based analytical performance specifications (APS; Milan model 1b)** for serum creatinine. The accompanying CCLM manuscript asks how an APS changes with the population counted, proximity to a clinical decision limit, equation, reporting interval, and criterion for agreement. These are specifications derived from simulated classification changes, not direct evidence of patient outcomes (model 1a).

The study considers KDIGO eGFR categories (CKD-EPI 2021 and EKFC) and Cockcroft–Gault creatinine-clearance thresholds relevant to renal drug dosing. Its four data sources are NHANES (2007–2020), KNHANES (2016–2021), MIMIC-IV 3.1, and eICU-CRD 2.0. Survey weights are used for the two surveys. The manuscript also describes observed imprecision in two routine laboratories as a separate, real-world comparison; those control results do not define the outcome-based APS.

## Model and interpretation

The core model, following the APS Calculator, is `Scr_sim = Scr_recorded × (1 + b) × (1 + z × u_rel)`, where `z` is standard normal, `u_rel` is **relative standard measurement uncertainty (k = 1)**, and `b = 0` for the primary analysis. The recorded result supplies the reference classification. One normal draw per patient and seed is reused across the uncertainty grid. Simulated results are rounded to the chosen reporting interval before kidney function is calculated. The full grid is 0–33.3% in 0.1 percentage-point steps, with 40 seeds.

The minimum, desirable, and optimum labels correspond to conventional 90%, 95%, and 99% classification-agreement targets; they are not independently validated clinical risk tolerances. An APS is the largest uncertainty at which the target holds at that and every lower grid point. A result that reaches 33.3% in every seed is a lower bound, not an estimate beyond the grid.

The reported APS is the mean of the 40 seed-specific estimates. The interval from their 2nd to 39th ordered values is an **empirical Monte Carlo interval**: it describes variation between simulation seeds. It is neither a 95% confidence interval for the mean nor a patient-sampling confidence interval. Existing CSV fields named `ci_low` and `ci_high` are retained by the current code for compatibility; interpret them as Monte Carlo interval bounds. Relative margin of error is the interval half-width divided by the mean.

For threshold-specific analyses, patients are selected according to their *recorded* kidney-function value within a relative band around each threshold (usually ±20%; ±10% and ±30% in sensitivity analyses). Classification is then judged at that threshold alone. A minimum of 100 patients is required. Whole-population agreement and near-threshold agreement answer different questions.

## What is in this repository

`creatinine_aps/` contains the equations, data loaders, simulation core, and plots. `run_analysis.py` runs whole-population and pooled near-threshold analyses, plus several ancillary bias/CV and method-profile scenarios from earlier exploratory work. `run_per_threshold.py` runs individual thresholds with a selectable `--band`. `run_manuscript_sensitivity.py` evaluates the absolute and incremental criteria and, if a hospital precision indicator is supplied, the within-patient and between-hospital reporting scenarios. `extract_mimic.py` and `extract_eicu.py` prepare local clinical tables. `audit_abbott_qc.py` re-derives the Abbott laboratory's imprecision from the deidentified, non-patient rows in `data/abbott_creatinine_qc_deidentified.csv`. The older method profiles in `data/creatinine_bias_cv_scenarios.csv` come from published multicentre studies; **they are separate from the two laboratories' observed control data**.

The analysis uses several runners and source-specific preparations; there is no one-command reproduction of every manuscript table and figure. The repository does not contain the survey or clinical patient data, laboratory A's original control data, or the manuscript's final figure assembly. Do not identify the legacy `figures/` output of `run_analysis.py` with the manuscript's Figures 1 and 2. The manuscript cites the fixed [v1.1.0 Zenodo archive, DOI 10.5281/zenodo.25666370](https://doi.org/10.5281/zenodo.25666370), corresponding to GitHub commit `5367706`. The earlier [v1.0.0 archive](https://doi.org/10.5281/zenodo.25655536) predates the manuscript-specific sensitivity and laboratory-audit scripts. This evolving `main` branch may acquire later documentation changes; use the tagged v1.1.0 release for the cited snapshot.

## Install and run the available core

```bash
pip install -r requirements.txt
python -m pytest -q

# Pipeline check on synthetic data; not a scientific result.
python run_analysis.py --synthetic --quick --out results/test

# Place the applicable NHANES DEMO, creatinine and BMX .XPT files locally.
python run_analysis.py --nhanes data/nhanes --cycles 2007-2008 2009-2010 2011-2012 2013-2014 2015-2016 2017-2020 --out results/nhanes

# Place KNHANES HNyy_ALL.sas7bdat files locally (requires pyreadstat).
python run_analysis.py --knhanes data/knhanes --years 2016 2017 2018 2019 2020 2021 --out results/knhanes

# For a prepared clinical CSV: scr, age, sex (F/M) or female (boolean), weight;
# optional wt for survey weights. scr is mg/dL unless --scr-unit is set.
python run_per_threshold.py --csv clinical.csv --no-weights --round 0.01 --band 0.20 --out results/clinical_thresholds

# Absolute and incremental criteria at ±10%, ±20%, ±30%; 5 and 1.9 percentage points.
python run_manuscript_sensitivity.py --csv clinical.csv --no-weights --round 0.01 --out results/clinical_sensitivity.csv

# Recalculate the Abbott laboratory audit from pseudonymised control observations.
python audit_abbott_qc.py --out results/abbott_qc_audit.csv
```

Use separate runs with `--band 0.10`, `0.20`, and `0.30` for the available band sensitivity. `--round` gives the *simulated* creatinine reporting step in mg/dL: `0.01` for the common-interval comparison, `0.1` for a one-decimal scenario, or `0.0113122` (approximately 1/88.4) for whole µmol/L. Changing this option does not undo rounding in the source's recorded reference values. The `--quick` option reduces seeds and the grid and is only for checking the pipeline.

For local MIMIC-IV files, `extract_mimic.py --mimic-dir /path/to/mimiciv/3.1 --out-dir mimic_tables` produces `mimic_tables/mimic_with_weight.csv`. It uses the first recorded blood creatinine per patient, age from the source record, and an available weight close in time. The weight-available subset and source exclusions matter; consult the manuscript's Supplementary Methods before treating this convenience extraction as a final analysis cohort. For local eICU-CRD files, `extract_eicu.py --eicu-dir /path/to/eicu --out eicu_creatinine.csv` prepares the first-stay cohort and assigns a hospital reporting step from numeric result text when at least 50 observations are available and one format predominates. Confirm the source cohort counts and hospital assignments against Supplementary Methods before using it as the final manuscript cohort.

For eICU's resolution comparisons, use `python run_manuscript_sensitivity.py --csv eicu_creatinine.csv --no-weights --compare-hospital-resolution --band 0.10 0.20 0.30 --allowance 0.05 0.019 --out results/eicu_resolution.csv`. The `fine_original` and `fine_simulated_coarse` groups contain the same patients with different *simulated* reporting steps; `coarse_original` uses different hospitals whose recorded reference values were already coarsely resolved. The reported 138 versus 47 hospital grouping and 149,148 eligible patients cannot be checked without credentialed eICU-CRD files.

Outputs include `tables/aps_mu.csv`, `tables/near_threshold_n.csv`, and `tables/curve_*.csv` from `run_analysis.py`; `aps_per_threshold.csv` from `run_per_threshold.py`; the selected sensitivity CSV from `run_manuscript_sensitivity.py`; and the selected audit CSV from `audit_abbott_qc.py`. The full runner also produces ancillary `method_profiles.csv`, `bias_cv_grid.csv`, `idms_scenario.csv`, conditional curves, and plots; these are exploratory outputs and should not be confused with the current manuscript's complete results.

## Data and provenance

No patient-level NHANES, KNHANES, MIMIC-IV, or eICU-CRD data are distributed here. Obtain the surveys from their providers and the clinical databases through the applicable credentialing and data-use agreements. Keep local patient extracts and original laboratory exports outside the repository. The committed Abbott file preserves 7,283 control observations but replaces module, control-lot and reagent-lot identifiers with aliases, limits dates to month, and omits sample, operator, instrument serial and exact timestamps. It has no patient information. The audit script excludes 405 processing failures, 2 rows without control limits, and 122 results outside the laboratory's own control limits, leaving 6,754 observations. Pooled *within-control-lot* CVs from the module with higher imprecision are 4.10% at about 173 µmol/L and 3.18% at about 498 µmol/L. These observed control CVs are not complete measurement-uncertainty budgets and contain no bias or external quality-assessment results. Laboratory A's published routine QC values are discussed in the manuscript but its row-level export is not included.

NHANES creatinine procedures and standardisation changed across the study period. Use the released participant values without applying an additional global recalibration: the released 2007 values include their published adjustment, while the 2017–March 2020 enzymatic procedure and earlier Jaffe procedures need to be described separately. MIMIC-IV's recorded 0.1 mg/dL precision remains in its reference values even when simulated results are rounded to the common 0.01 mg/dL step. Survey weights, age top-coding, missing weight, and source-specific exclusions are detailed in the manuscript and supplement.

## Relevant work

- Çubukçu HC, Vanstapel F, Thelen M, et al. APS Calculator: a data-driven tool for setting outcome-based APS for measurement uncertainty. *Clin Chem Lab Med*. 2024;62:597–607. [doi:10.1515/cclm-2023-0740](https://doi.org/10.1515/cclm-2023-0740).
- Çubukçu HC. Computer simulation approaches to evaluate analytical performance and clinical (mis)classification. *Clin Chem Lab Med*. 2025;63:1292–1300. [doi:10.1515/cclm-2024-1195](https://doi.org/10.1515/cclm-2024-1195).
- Çubukçu HC, Alp HH, Zengi O, Güngören MS, Thelen M, Panteghini M. Impact of sample size and data origin on simulation-based APS derivation. *Clin Chem Lab Med*. 2026. [doi:10.1515/cclm-2026-0112](https://doi.org/10.1515/cclm-2026-0112).
- Horvath AR, Sandberg S, Thelen MHM, Panteghini M, Çubukçu HC, et al. Model 1b APS: report on the Prague 2025 workshop. *Clin Chem Lab Med*. 2026. [doi:10.1515/cclm-2026-1024](https://doi.org/10.1515/cclm-2026-1024).
- Horvath AR, Loh TP, Sandberg S, Theodorsson E, et al. The Prague 2025 consensus checklist for reporting indirect outcome studies of model 1b APS. *Clin Chem Lab Med*. 2026. [doi:10.1515/cclm-2026-1472](https://doi.org/10.1515/cclm-2026-1472).

License: MIT.
