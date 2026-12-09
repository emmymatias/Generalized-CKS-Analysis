# Generalized CKS Analysis: Composite Kinematic Score for Rodent Motor Recovery

An open-source Python pipeline that turns TSE MotoRater gait recordings into a single recovery score, the **Composite Kinematic Score (CKS)**, with permutation-calibrated statistics for preclinical motor recovery studies.

Developed by Emilly Matias and Matthew Scarmuzza in the laboratory of Dr. Hassan Al-Ali at the Miami Project to Cure Paralysis, University of Miami.

---

## What it does

Observer-based scales such as the BBB are subjective, coarse, and prone to ceiling effects. The MotoRater records 46 kinematic parameters per walking trial (joint angles, segment heights, step length and width, toe clearance, paw velocity and acceleration, and more). This pipeline condenses that data into one objective score per animal and tests treatment effects on it.

**Pipeline stages**

1. **Feature extraction.** TSFresh computes statistical and signal-processing features from each of the 46 kinematic channels in every trial. Extraction runs in chunks and caches results to disk, so an interrupted run resumes where it stopped.
2. **Injury relevance filter (label-blind).** Features are kept if they differ between baseline and the injury reference timepoint, with all treatment groups pooled and no treatment labels used (Benjamini-Hochberg FDR at 1%; top 500 features, at most 20 per kinematic channel).
3. **Transformation and PCA.** Skewed features receive a Yeo-Johnson transform, all features are z-scored, and PCA reduces them to the first 10 principal components.
4. **CKS scoring.** Each trial is scored by its Mahalanobis distance from the baseline distribution in PC space, negated so higher means closer to healthy gait, and rescaled so the mean of all baseline trials = 100 and the mean of reference-group (e.g. Vehicle) trials at the injury reference timepoint = 0.
5. **Permutation calibration.** Treatment effects are tested with a dose-ordered trend test (Spearman) and pairwise comparisons against the reference group. All p-values are calibrated against the same set of treatment-label permutations (shuffled across animals).
6. **Feature profile (descriptive).** For each selected feature, the pipeline reports how much of the injury change each group reversed relative to the reference group (Welch t-test, Cohen's d, Benjamini-Hochberg FDR). This step runs after the CKS and never feeds back into it.

**Outcomes**

- **Primary:** per-animal CKS improvement from the injury reference timepoint to the last timepoint
- **Secondary:** per-animal recovery slope over the same window
- Group recovery rates are also estimated with a linear mixed model (random intercept per animal) for visualization.

---

## Experimental designs supported

The pipeline reads the animal key, determines which kinds of data are present (baseline, post-injury timepoints, number of treatment groups), and runs only the analyses those data support. It handles nine scenario types:

| Data present | What the pipeline computes |
|---|---|
| Baseline **and** injury reference | Full CKS (0 to 100) and, with two or more groups, permutation-calibrated group tests |
| Baseline only (uninjured designs) | Mahalanobis distance from baseline; no CKS |
| Injured only (no baseline) | Mahalanobis distance from the reference group at each timepoint; no CKS |

Each case is handled for no treatment, a single treatment, or multiple treatments.

**Uninjured longitudinal designs must be declared.** The data alone cannot distinguish an uninjured design with several timepoints from an injured one, and if the injury reference timepoint is left empty, the pipeline uses the earliest post-baseline timepoint. For uninjured studies, set `scenario_override: baseline_only` in the config file.

---

## Installation

Tested with Python 3.13, NumPy 2.1.3, pandas 2.2.3, and TSFresh 0.21.2.

```bash
git clone https://github.com/emmymatias/Generalized-CKS-Analysis.git
cd Generalized-CKS-Analysis/CKS_reanalysis
pip install -r requirements.txt
```

The pipeline also runs on Google Colab: upload the scripts, your config file, the animal key, and the data folder, then run `run_cks.py`.

> **Note on NumPy:** with NumPy 2.2 or later, TSFresh cannot process signals that are constant to within floating-point precision. The pipeline handles this through the `drop_degenerate_series` option (default `auto`), or you can install `numpy<2.2`.

---

## Input data

### 1. MotoRater exports

Place the MotoRater export files (one per trial) in the data folder set by `paths.data_subdir` (default `data/`).

### 2. Animal key (`animal_data_key.xlsx`)

The animal key is the master index the pipeline uses to find each data file and know what it is: which animal, which group, which day, and which attempt. **One row = one recording** (one trial, for one animal, at one timepoint).

| Column | Header | What it contains |
|---|---|---|
| A | `FileName` | The data file's name, without the extension |
| B | `Animal ID` | Which rodent (2 digits: 01, 02, ...) |
| C | `Treatment Groups` | Which group the rodent is in |
| D | `Timepoint (days)` | Days since baseline (0 = baseline) |
| E | `Trial` | Which attempt at that timepoint (2 digits: 01, 02, ...) |
| F | `Condition` | Treatment group and timepoint combined (for your own reference) |

These are the lab's standard headers. If your columns are named differently, map them in `config.yaml` under `schema_mapping`; only the file name and animal ID columns are strictly required.

**Column A: FileName**

Must exactly match the name of the corresponding data file, without the `.xlsx` or `.csv` extension. It is built from four underscore-separated pieces followed by `_out`:

```
{DateCode}_{AnimalID}_{TimepointLabel}_{Trial}_out
```

| Piece | Meaning | Example |
|---|---|---|
| DateCode | Date the session was recorded (YYYYMMDD) | `20260406` |
| AnimalID | Same ID as column B, 2 digits | `01` |
| TimepointLabel | `Baseline` for day 0, or the day count + `DPI` after that | `Baseline`, `5DPI`, `12DPI` |
| Trial | Attempt number at that timepoint, 2 digits, same as column E | `01` |

Example: `20260406_01_Baseline_01_out` is animal 01, baseline, first attempt, recorded on 2026-04-06. Each piece of the file name should match its own column in the same row.

**Column B: Animal ID.** The same animal gets the same ID on every row it appears in, across every timepoint and trial. This is how the pipeline tracks each animal's recovery over time.

**Column C: Treatment Groups.** An animal stays in the same group on all of its rows.

- Two groups (single treatment): `Vehicle` and `Treatment`
- Three or more groups: give each arm its own label, for example `Vehicle`, `LoDose`, `HiDose`
- Always keep one untreated control group (`Vehicle`). The pipeline compares every other group against it, and it sets the CKS 0 anchor.

**Column D: Timepoint (days).** Numbers only, no "DPI" or other text. `0` = baseline; every other value is days since baseline (for example `5`, `12`).

**Column E: Trial.** If an animal was recorded several times at the same timepoint, each pass gets its own row with its own trial number and the same Animal ID and timepoint.

**Column F: Condition.** The group and timepoint combined with no spaces, `{Treatment Groups}{Timepoint (days)}`, for example `Vehicle0` or `Treatment12`. This column is for your own filtering in Excel.

**Worked example**

| FileName | Animal ID | Treatment Groups | Timepoint (days) | Trial | Condition |
|---|---|---|---|---|---|
| `20260406_01_Baseline_01_out` | 01 | Vehicle | 0 | 01 | Vehicle0 |
| `20260406_01_Baseline_02_out` | 01 | Vehicle | 0 | 02 | Vehicle0 |
| `20260411_01_5DPI_01_out` | 01 | Vehicle | 5 | 01 | Vehicle5 |
| `20260418_01_12DPI_01_out` | 01 | Vehicle | 12 | 01 | Vehicle12 |
| `20260406_02_Baseline_01_out` | 02 | Treatment | 0 | 01 | Treatment0 |
| `20260411_02_5DPI_01_out` | 02 | Treatment | 5 | 01 | Treatment5 |

Animal 01 stays Vehicle on every row, and animal 02 stays Treatment on every row. Each animal gets one row per trial per timepoint, not one row in total.

**Checklist before running the pipeline**

- [ ] Every FileName has a matching data file in the data folder
- [ ] Every FileName is unique (trials are matched to features by file name)
- [ ] Every animal keeps the same Animal ID and Treatment Group on all of its rows
- [ ] Timepoint (days) is numeric, with 0 for baseline
- [ ] The AnimalID and Trial pieces of each FileName match columns B and E in the same row
- [ ] Group names are spelled identically everywhere. A typo such as `Vehicel` instead of `Vehicle` creates a separate group, and Excel will not catch it.

---

## Configuration

All settings live in `config.yaml`. The main sections:

```yaml
paths:
  project_root: null              # null = current directory
  data_subdir: data
  output_subdir: outputs
  animal_key: animal_data_key.xlsx

schema_mapping:
  filename_col: "FileName"
  animal_id_col: "Animal ID"
  treatment_group_col: "Treatment Groups"
  timepoint_days_col: "Timepoint (days)"
  run_number_col: "Trial"
  condition_col: "Condition"
  baseline_timepoint_value: 0

filename_parsing:
  delimiter: "_"
  field_order: [date_code, animal_id, timepoint_label, run_number]

reference:
  injury_reference_timepoint: 7   # set explicitly rather than relying on auto-fill
  reference_group: Vehicle        # control group; sets the CKS 0 anchor
  scenario_override: null         # use baseline_only for uninjured designs

extraction:
  chunk_size: 200
  fdr_level: 0.01
  target_n_features: 500
  top_k_per_original_feature: 20
  drop_degenerate_series: auto

transform_select_advanced:
  skew_threshold: 1.0

recovery_scores:
  metric: mahalanobis
  n_pcs: 10

analysis:
  dose_order: {Vehicle: 0, LoDose: 1, HiDose: 2}
  n_shuffles: 10000               # code default is 2000

feature_profile:
  top_n: 20
```

The column names above match the animal key format described in Input data; change them only if your headers differ. Keep lab-specific paths out of any copy you share publicly.

---

## Running

```bash
python run_cks.py
```

Run it from inside the `CKS_reanalysis` folder: `run_cks.py` reads `config.yaml` from the working directory. Before extraction starts, it prints a summary of the detected design (scenario, groups, timepoints), so data errors can be caught early. Feature extraction is the slowest step; cached chunks are reused on later runs.

---

## Outputs

Written to `paths.output_subdir` (default `outputs/`). File names start with the score name (`CKS`).

**Scores**

- `CKS_scores.csv`: CKS for every trial
- `CKS_by_animal.csv`: mean CKS per animal per timepoint

**Confirmatory analysis**

- `CKS_scores_confirmatory.csv`, `CKS_improvement_confirmatory.csv`, `CKS_slopes_per_animal_confirmatory.csv`
- `CKS_results.json` and `CKS_results.xlsx`: observed statistics, effect sizes, calibrated p-values, and the empirical false-positive rate
- `CKS_trajectory.png`: absolute CKS over time and change from the injury reference
- `CKS_effects_improvement.png`, `CKS_effects_slope.png`: pairwise contrasts and dose-ordered trend

**Exploratory (parametric, not permutation-calibrated)**

- `CKS_dunnett.csv`, `CKS_effects_improvement_dunnett.png`, `CKS_effects_slope_dunnett.png`

**Feature profile (descriptive)**

- `feature_profile/feature_profile.csv`: per-feature injury effect and each group's recovery relative to the reference group
- `feature_profile/feature_profile_by_parameter.csv`: the same, summarized by kinematic parameter
- `feature_profile/feature_profile.png`

**Baseline-only and injured-only designs**

- `mahalanobis_distance_trials.csv`, `mahalanobis_distance_by_animal.csv`

---

## Interpreting results

- **CKS = 100** is the mean of baseline (healthy) trials; **CKS = 0** is the mean of reference-group trials at the injury reference timepoint. Because both anchors are trial-level means, group means based on animals do not fall exactly on 0 or 100.
- **Calibrated p-values** come from shuffling treatment labels across animals. The reported null false-positive rate should be close to 5%; a value well above 5% would mean the nominal tests are miscalibrated.
- **Feature profile results are descriptive.** They show where a treatment's effect appears among the selected features, not independent evidence that the effect exists.

---

## Repository contents

| File | Purpose |
|---|---|
| `run_cks.py` | Main entry point: scoring, statistics, calibration, outputs |
| `cks_core.py` | Data loading, schema mapping, scenario detection, feature extraction, and relevance filtering |
| `feature_profile.py` | Descriptive per-feature treatment profile |
| `figures.py` | Figure generation |
| `config.yaml` | Configuration |
| `requirements.txt` | Python dependencies |

---

## Citation

If you use this pipeline, please cite:

> Matias, E., Scarmuzza, M., & Al-Ali, H. (2026). *CKS: Composite Kinematic Score for rodent motor recovery* [Computer software]. https://github.com/emmymatias/Generalized-CKS-Analysis

Feature extraction uses TSFresh:

> Christ, M., Braun, N., Neuffer, J., & Kempa-Liehr, A. W. (2018). Time series feature extraction on basis of scalable hypothesis tests (tsfresh – A Python package). *Neurocomputing, 307*, 72–77. https://doi.org/10.1016/j.neucom.2018.03.067

---

## Authors

- **Emilly Matias**, Department of Biomedical Engineering, University of Miami
- **Matthew Scarmuzza**, University of Miami
- **Hassan Al-Ali, PhD** (principal investigator), Miami Project to Cure Paralysis, University of Miami

## License

This code is not yet licensed for reuse. All rights are reserved by the authors and the Al-Ali laboratory. For permission to use or share it, contact Dr. Hassan Al-Ali.

## Acknowledgments

This work was conducted in the laboratory of Dr. Hassan Al-Ali at the Miami Project to Cure Paralysis, University of Miami, and was supported by the National Institutes of Health (UH3 NS124630), the Buoniconti Fund to Cure Paralysis, and the Miami Project to Cure Paralysis.
