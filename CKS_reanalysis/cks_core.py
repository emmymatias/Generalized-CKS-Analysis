from __future__ import annotations

import gc
import os
import re
import warnings as _warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from tsfresh import extract_features
from tsfresh.feature_selection.relevance import calculate_relevance_table, combine_relevance_tables
from tsfresh.utilities.dataframe_functions import impute

_warnings.filterwarnings('ignore')

# #############################################################################
# PLATFORM-INDEPENDENT TIE-BREAKING FOR permutation_entropy
# #############################################################################
# np.argsort's default kind='quicksort' has an unspecified tie-break order.
# On small windows (e.g. dimension=7), different platforms/numpy builds can
# resolve ties differently, producing different permutation_entropy
# values from bit-identical input (ex: Windows vs Colab/Linux gave
# entropy differences up to ~0.2 on identical x_final arrays, traced to line inside 
# tsfresh's feature_calculators.permutation_entropy). Forcing kind='stable' makes 
# the tie-break deterministic and reproducible across platforms.
from tsfresh.feature_extraction import feature_calculators as _fc




STANDARD_COLS = [
    "animal_id",
    "treatment_group",
    "timepoint_days",
    "run_number",
    "date_code",
    "filename",
    "condition",
    "injury_status",
]


REQUIRED_SCHEMA_KEYS = ["animal_id_col", "filename_col"]


VALID_SCENARIOS = {
    "baseline_only",
    "injured_only",
    "longitudinal_single_group",
    "longitudinal_multi_group",
}


DEFAULT_GROUP_LABEL = "AllAnimals"


class ConfigError(ValueError):
    """Raised when the config or key file is missing something required."""


@dataclass
class DatasetProfile:
    """Everything downstream stages need to know about the shape of the data."""

    n_rows: int
    groups: list
    timepoints: list
    baseline_value: object
    has_baseline: bool
    has_post_baseline: bool
    has_injured_data: bool
    has_multiple_timepoints: bool
    group_timepoint_counts: pd.DataFrame  # rows=group, cols=timepoint, values=n animals
    animals_per_group: dict
    scenario_detected: str
    scenario_final: str
    scenario_override_used: bool
    resolved_injury_reference_timepoint: Optional[float]
    resolved_reference_group: Optional[str]
    resolved_injury_status_baseline_label: Optional[str] = None
    resolved_injury_status_injured_label: Optional[str] = None
    warnings: list = field(default_factory=list)


_BASELINE_LABEL_ALIASES = {'presci', 'baseline'}


_DEFAULT_PALETTE = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']


def apply_schema_mapping(key_df: pd.DataFrame, schema_cfg: dict) -> pd.DataFrame:
    """
    Rename / synthesize columns in the raw animal key according to
    schema_mapping config, returning a DataFrame with the fixed STANDARD_COLS.

    Required columns: animal_id_col and filename_col must always exist in
    key_df under the names given in schema_cfg. At least one of
    timepoint_days_col or injury_status_col must also be set (see below).
    Missing/misconfigured columns raise ConfigError naming the specific
    problem.

    Optional columns left null in schema_cfg get filled with a single default
    value for every row:
      - treatment_group_col -> "AllAnimals"
      - run_number_col      -> 1
      - date_code_col       -> ""
      - condition_col       -> ""
    """
    warnings = []

    for key in REQUIRED_SCHEMA_KEYS:
        col_name = schema_cfg.get(key)
        if not col_name:
            raise ConfigError(f"schema_mapping.{key} is required but was not set.")
        if col_name not in key_df.columns:
            raise ConfigError(
                f"schema_mapping.{key} = '{col_name}' but no such column exists "
                f"in the animal key file. Columns found: {list(key_df.columns)}"
            )

    std = pd.DataFrame(index=key_df.index)
    std["animal_id"] = key_df[schema_cfg["animal_id_col"]].astype(str)
    std["filename"] = key_df[schema_cfg["filename_col"]].astype(str)

    # If only injury_status_col is set (e.g. a between-subjects design with
    # no repeated time axis at all), timepoint_days gets a constant
    # placeholder instead.
    timepoint_days_col_name = schema_cfg.get("timepoint_days_col")
    injury_status_col_name = schema_cfg.get("injury_status_col")

    if not timepoint_days_col_name and not injury_status_col_name:
        raise ConfigError(
            "At least one of schema_mapping.timepoint_days_col or "
            "schema_mapping.injury_status_col must be set."
        )

    if timepoint_days_col_name:
        if timepoint_days_col_name not in key_df.columns:
            raise ConfigError(
                f"schema_mapping.timepoint_days_col = '{timepoint_days_col_name}' but no such "
                f"column exists in the animal key file. Columns found: {list(key_df.columns)}"
            )
        std["timepoint_days"] = key_df[timepoint_days_col_name]
    else:
        warnings.append(
            "schema_mapping.timepoint_days_col not set; using a constant placeholder "
            "for all rows. Stage 2 (ANOVA-slope feature selection) and Stage 4 (recovery "
            "curves/statistics) require a real time axis and will be skipped."
        )
        std["timepoint_days"] = 0

    def optional_col(cfg_key: str, default_value):
        col_name = schema_cfg.get(cfg_key)
        if col_name is None:
            warnings.append(
                f"schema_mapping.{cfg_key} not set; using default value "
                f"'{default_value}' for all rows."
            )
            return pd.Series(default_value, index=key_df.index)
        if col_name not in key_df.columns:
            raise ConfigError(
                f"schema_mapping.{cfg_key} = '{col_name}' but no such column "
                f"exists in the animal key file. Columns found: {list(key_df.columns)}"
            )
        return key_df[col_name]

    std["treatment_group"] = optional_col("treatment_group_col", DEFAULT_GROUP_LABEL)
    std["run_number"] = optional_col("run_number_col", 1)
    std["date_code"] = optional_col("date_code_col", "")
    std["condition"] = optional_col("condition_col", "")

    # injury_status_col is an opt-in field (see Section B of
    # config.yaml); leave it unset and injury status is inferred from
    # timepoint_days instead.
    injury_status_col_name = schema_cfg.get("injury_status_col")
    if injury_status_col_name is not None:
        if injury_status_col_name not in key_df.columns:
            raise ConfigError(
                f"schema_mapping.injury_status_col = '{injury_status_col_name}' but no such "
                f"column exists in the animal key file. Columns found: {list(key_df.columns)}"
            )
        std["injury_status"] = key_df[injury_status_col_name]
    else:
        std["injury_status"] = None

    std.attrs["warnings"] = warnings
    return std


def _classify_scenario(has_baseline: bool, has_post_baseline: bool, n_groups: int) -> str:
    if has_baseline and not has_post_baseline:
        return "baseline_only"
    if has_post_baseline and not has_baseline:
        return "injured_only"
    if n_groups <= 1:
        return "longitudinal_single_group"
    return "longitudinal_multi_group"


def profile_dataset(std_df: pd.DataFrame, schema_cfg: dict, reference_cfg: dict, baseline_value) -> DatasetProfile:
    """
    Inspect the standardized animal key and produce a DatasetProfile: what
    groups/timepoints exist, whether baseline/injured data are present, per
    group x timepoint sample counts, and the detected/final scenario.

    Injury status ("is this row baseline/healthy or injured") is normally
    inferred purely from timepoint_days (== baseline_value means baseline,
    anything else means some degree of post-injury). If a design doesn't map
    injury status onto timepoint this way (e.g. a between-subjects design), 
    schema_mapping.injury_status_col (+ baseline_label /
    injured_reference_label) specifies injury status directly instead.
    """
    warnings = list(std_df.attrs.get("warnings", []))

    groups = sorted(std_df["treatment_group"].dropna().unique().tolist())
    timepoints = sorted(std_df["timepoint_days"].dropna().unique().tolist())

    # Resolve the injury-status labels
    injury_status_baseline_label = schema_cfg.get("injury_status_baseline_label")
    injury_status_injured_label = schema_cfg.get("injury_status_injured_label")
    uses_injury_status = injury_status_baseline_label is not None

    if uses_injury_status:
        has_baseline = (std_df["injury_status"] == injury_status_baseline_label).any()
        has_injured_data = (
            injury_status_injured_label is not None
            and (std_df["injury_status"] == injury_status_injured_label).any()
        )
        # "post_baseline" is treated as equivalent to has_injured_data here.
        has_post_baseline = has_injured_data
    else:
        has_baseline = baseline_value in timepoints
        has_post_baseline = any(tp != baseline_value for tp in timepoints)
        has_injured_data = has_post_baseline

    # Checks whether there's a real time axis to fit a trajectory against 
    # (Stage 2's ANOVA-slope selection, Stage 4's recovery curves)
    has_multiple_timepoints = len(timepoints) >= 2

    group_timepoint_counts = (
        std_df.groupby(["treatment_group", "timepoint_days"])["animal_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    animals_per_group = std_df.groupby("treatment_group")["animal_id"].nunique().to_dict()

    scenario_detected = _classify_scenario(has_baseline, has_post_baseline, len(groups))

    override = reference_cfg.get("scenario_override")
    scenario_override_used = False
    scenario_final = scenario_detected

    if override:
        if override not in VALID_SCENARIOS:
            raise ConfigError(
                f"reference.scenario_override = '{override}' is not a valid scenario. "
                f"Must be one of {sorted(VALID_SCENARIOS)} or null."
            )
        scenario_override_used = True
        scenario_final = override
        if override != scenario_detected:
            warnings.append(
                f"reference.scenario_override = '{override}' but auto-detection found "
                f"'{scenario_detected}' from the data. Proceeding with the override "
                f"('{override}'); double check this is intentional."
            )

    # Resolve injury_reference_timepoint: use configured value if present in
    # the data, otherwise auto-fill with earliest post-baseline timepoint.
    injury_ref_tp = reference_cfg.get("injury_reference_timepoint")
    if injury_ref_tp is None:
        post_baseline_tps = sorted(tp for tp in timepoints if tp != baseline_value)
        if post_baseline_tps:
            injury_ref_tp = post_baseline_tps[0]
            warnings.append(
                "reference.injury_reference_timepoint not set; auto-using earliest "
                f"post-baseline timepoint found in data: {injury_ref_tp}."
            )
        else:
            injury_ref_tp = None
            if not uses_injury_status:
                warnings.append(
                    "reference.injury_reference_timepoint not set and no post-baseline "
                    "timepoints exist in the data; metrics requiring an injured "
                    "reference will be skipped."
                )
    elif injury_ref_tp not in timepoints:
        warnings.append(
            f"reference.injury_reference_timepoint = {injury_ref_tp} but that "
            f"timepoint was not found in the data (found: {timepoints}). Metrics "
            "requiring an injured reference will be skipped."
        )

    # Resolve reference_group: fall back to "all animals at injury
    # reference timepoint" if configured group doesn't exist in the data.
    reference_group = reference_cfg.get("reference_group")
    if reference_group is not None and reference_group not in groups:
        warnings.append(
            f"reference.reference_group = '{reference_group}' but that group was "
            f"not found in the data (found: {groups}). Falling back to using ALL "
            "animals at the injury reference timepoint as the injured reference."
        )
        reference_group = None

    # No baseline/healthy reference at all: none of the 4 recovery-score
    # metrics can be computed (every one of them requires a baseline
    # reference as a first condition), regardless of group count. Feature selection 
    # may still be meaningful if multiple treatment groups and timepoints exist, so 
    # pipeline is left to run.
    if not has_baseline:
        warnings.append(
            "No baseline/healthy reference data present in this dataset. None of the "
            "4 recovery-score metrics (kNN, Mahalanobis, projected CKS, Ridge) can be computed "
            "without a baseline reference. "
            "TSFresh injury-relevance filtering (Stage 1) will also be skipped. "
            "Feature selection may still run if multiple treatment groups and "
            "timepoints are present."
        )

    return DatasetProfile(
        n_rows=len(std_df),
        groups=groups,
        timepoints=timepoints,
        baseline_value=baseline_value,
        has_baseline=has_baseline,
        has_post_baseline=has_post_baseline,
        has_injured_data=has_injured_data,
        has_multiple_timepoints=has_multiple_timepoints,
        group_timepoint_counts=group_timepoint_counts,
        animals_per_group=animals_per_group,
        scenario_detected=scenario_detected,
        scenario_final=scenario_final,
        scenario_override_used=scenario_override_used,
        resolved_injury_reference_timepoint=injury_ref_tp,
        resolved_reference_group=reference_group,
        resolved_injury_status_baseline_label=injury_status_baseline_label,
        resolved_injury_status_injured_label=injury_status_injured_label,
        warnings=warnings,
    )


def print_profile_summary(profile: DatasetProfile) -> None:
    """Summary, printed before any heavy computation begins."""
    print("=" * 60)
    print("DATASET PROFILE")
    print("=" * 60)
    print(f"  Animal key rows: {profile.n_rows}")
    print(f"  Treatment groups ({len(profile.groups)}): {profile.groups}")
    print(f"  Timepoints (days): {profile.timepoints}")
    print(f"  Baseline (day {profile.baseline_value}) present: {profile.has_baseline}")
    print(f"  Post-baseline data present: {profile.has_post_baseline}")
    print()
    print("  Animals per group:")
    for g, n in profile.animals_per_group.items():
        print(f"    {g}: {n}")
    print()
    print(f"  Scenario detected: {profile.scenario_detected}")
    if profile.scenario_override_used:
        print(f"  Scenario override applied: {profile.scenario_final}")
    print(f"  Resolved injury reference timepoint: {profile.resolved_injury_reference_timepoint}")
    print(f"  Resolved reference group: {profile.resolved_reference_group}")
    if profile.resolved_injury_status_baseline_label is not None:
        print(f"  Injury status resolved via injury_status_col: "
              f"baseline='{profile.resolved_injury_status_baseline_label}', "
              f"injured='{profile.resolved_injury_status_injured_label}'")
    print()
    if profile.warnings:
        print("  Warnings:")
        for w in profile.warnings:
            print(f"    - {w}")
    print("=" * 60)
    print()


def build_dataset_profile(key_df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, DatasetProfile]:
    """
    Main entry point for this section.

    Takes the raw animal key DataFrame (as loaded from Excel) and the full
    parsed config dict. Returns (std_df, profile):
      - std_df:  the standardized key with STANDARD_COLS, for reuse by every
                 downstream stage (so schema mapping only happens once)
      - profile: the DatasetProfile described above
    """
    schema_cfg = config.get("schema_mapping", {})
    reference_cfg = config.get("reference", {})

    if key_df.empty:
        raise ConfigError("Animal key file has no rows.")

    baseline_value = schema_cfg.get("baseline_timepoint_value", 0)

    std_df = apply_schema_mapping(key_df, schema_cfg)
    profile = profile_dataset(std_df, schema_cfg, reference_cfg, baseline_value)
    return std_df, profile


def _resolve_project_paths(config: dict) -> dict:
    """
    Resolve the common project/output paths every stage needs from config,
    and ensure the output directory exists.

    Returns a dict with:
      project_root, data_dir, output_dir
    (individual stages create their own subfolders under output_dir as
    needed, e.g. "extraction_cache", "recovery_scores").
    """
    paths_cfg = config['paths']
    # project_root may be left null in config.yaml, meaning "the folder this
    # file lives in", so a fresh copy runs without editing anything. Set it
    # explicitly only if the data lives elsewhere (e.g. a Drive folder).
    configured_root = paths_cfg.get('project_root')
    if configured_root:
        project_root = Path(configured_root)
    else:
        # This file may sit at the project root or in scripts/ -- both layouts
        # are in use here -- so resolve accordingly.
        _here = Path(__file__).resolve().parent
        project_root = _here.parent if _here.name == "scripts" else _here
    data_dir = project_root / paths_cfg.get('data_subdir', 'data')
    output_dir = project_root / paths_cfg.get('output_subdir', 'outputs')
    output_dir.mkdir(exist_ok=True, parents=True)

    return {
        'project_root': project_root,
        'data_dir': data_dir,
        'output_dir': output_dir,
    }


def _resolve_baseline_injured_masks(df: pd.DataFrame, baseline_value, injury_ref_tp,
                                     reference_group,
                                     injury_status_baseline_label=None,
                                     injury_status_injured_label=None,
                                     timepoint_col: str = 'timepoint_days',
                                     group_col: str = 'treatment_group',
                                     injury_status_col: str = 'injury_status') -> tuple:
    """
    Build the baseline and injured-reference boolean masks used throughout
    Stage 1 (Phase 1) and Stage 3 (recovery scores). Replaces logic that was
    previously copy-pasted in compute_cks, compute_mahalanobis_distance,
    compute_knn_baseline_distance, compute_ridge_recovery_score, and
    _check_metric_availability.

    Two ways to determine injury status, chosen automatically:
      - If injury_status_baseline_label is set (schema_mapping.
        injury_status_col was configured), injury status is read directly
        from df[injury_status_col] (independent of timepoint). This covers
        designs where injury status isn't a function of timepoint.
      - Otherwise (default), injury status is inferred from
        timepoint_days == baseline_value / == injury_ref_tp.
      - If no way to determine an injured reference (injury_ref_tp is None under
        the timepoint path, or injury_status_injured_label is None under the
        label path), injured_mask is all-False.

    Returns (baseline_mask, injured_mask), each a boolean Series aligned to
    df's index.
    """
    if injury_status_baseline_label is not None:
        baseline_mask = df[injury_status_col] == injury_status_baseline_label

        if injury_status_injured_label is None:
            injured_mask = pd.Series(False, index=df.index)
        else:
            injured_mask = df[injury_status_col] == injury_status_injured_label
            if reference_group is not None:
                injured_mask = injured_mask & (df[group_col] == reference_group)

        return baseline_mask, injured_mask

    baseline_mask = df[timepoint_col] == baseline_value

    if injury_ref_tp is None:
        injured_mask = pd.Series(False, index=df.index)
    else:
        injured_mask = df[timepoint_col] == injury_ref_tp
        if reference_group is not None:
            injured_mask = injured_mask & (df[group_col] == reference_group)

    return baseline_mask, injured_mask


def _rescale_to_0_100(scores: np.ndarray, baseline_mask: pd.Series, injured_mask: pd.Series) -> tuple:
    """
    Rescale a raw score array so the mean score of the injured-reference
    group maps to 0 and the mean score of the baseline group maps to 100.

    If injured_mask has no True values, or the baseline/injured means are
    numerically indistinguishable, rescaling is skipped and the raw scores
    are returned unchanged (normalized=False).

    Returns (scores, normalized).
    """
    scores = np.asarray(scores, dtype=float).copy()

    if injured_mask.sum() == 0:
        return scores, False

    centroid_baseline = scores[baseline_mask.values].mean()
    centroid_injured = scores[injured_mask.values].mean()
    max_distance = centroid_baseline - centroid_injured

    if abs(max_distance) > 1e-10:
        scores = 100 * (scores - centroid_injured) / max_distance
        return scores, True

    return scores, False


def _stable_permutation_entropy(x, tau, dimension):
    X = _fc._into_subchunks(x, dimension, tau)
    if len(X) == 0:
        return np.nan
    permutations = np.argsort(np.argsort(X, kind="stable"), kind="stable")
    _, symbol_counts = np.unique(permutations, axis=0, return_counts=True)
    probabilities = symbol_counts / len(permutations)
    return -np.sum(probabilities * np.log(probabilities))


def trim_flat_edges(x: np.ndarray) -> tuple:
    """
    Helper function to remove flatline sections at the beginning and end of a time series.
    Finds first and last points where the signal changes, keeps only that range.
    """
    x = np.asarray(x, dtype=float)
    diffs = np.diff(x)
    nonconst_idx = np.where(diffs != 0)[0]

    if len(nonconst_idx) == 0:
        return x, np.arange(len(x))

    start_idx = nonconst_idx[0]
    end_idx = nonconst_idx[-1] + 1
    kept_idx = np.arange(start_idx, end_idx + 1)

    return x[kept_idx], kept_idx


def _parse_filename(stem: str, delimiter: str, field_order: list, baseline_value):
    """Parse a MotoRater filename stem into its component fields."""
    parts = stem.split(delimiter)
    if len(parts) < len(field_order):
        return None

    fields = dict(zip(field_order, parts))

    timepoint_label = fields.get('timepoint_label', '')
    if timepoint_label.upper() in {a.upper() for a in _BASELINE_LABEL_ALIASES} or timepoint_label == '0':
        timepoint_days = baseline_value
    else:
        numbers = re.findall(r'\d+', timepoint_label)
        timepoint_days = int(numbers[0]) if numbers else baseline_value

    return {
        'date_code': fields.get('date_code', ''),
        'animal_id': fields.get('animal_id', ''),
        'timepoint_label': timepoint_label,
        'timepoint_days': timepoint_days,
        'run_number': fields.get('run_number', ''),
    }


def _normalize_filename(name: str) -> str:
    """Strip a .xlsx extension if present, for comparing key-file filenames to file stems."""
    return re.sub(r'\.xlsx$', '', str(name), flags=re.IGNORECASE)


def _numpy_rejects_degenerate_histograms() -> bool:
    """True if the installed numpy refuses to histogram a range narrower than
    float resolution (numpy >= 2.2). Older numpy -- including Colab's 2.0.x --
    silently bins the noise instead. Probed by behaviour, not version number."""
    try:
        np.histogram(np.array([125.0, 125.0 + 1e-13]), bins=10)
        return False
    except ValueError:
        return True


def _resolve_drop_degenerate(setting) -> bool:
    """Resolve extraction.drop_degenerate_series ("auto", true, false)."""
    rejects = _numpy_rejects_degenerate_histograms()
    if setting == 'auto':
        return rejects
    if setting is True:
        return True
    if setting is False:
        if rejects:
            raise ValueError(
                f"extraction.drop_degenerate_series is false, but numpy "
                f"{np.__version__} cannot process series that are constant to "
                f"within floating-point noise, so tsfresh would crash partway "
                f"through extraction. Set it to auto or true, or install "
                f"numpy < 2.2 (see requirements.txt)."
            )
        return False
    raise ValueError(
        f"extraction.drop_degenerate_series must be auto, true or false; got {setting!r}"
    )


def run_extraction(config: dict, std_df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    """
    Runs the full Stage 1 workflow: load files, extract TSFresh features,
    (if possible) compute two-stage relevance, select features, save CSV.

    Parameters
    ----------
    config : parsed config dict (see config_template.yaml)
    std_df : standardized animal key from build_dataset_profile()
    profile : DatasetProfile from build_dataset_profile()

    Returns
    -------
    X_final : the extracted (and possibly selected) feature matrix with
              metadata columns, same as outputs/extracted_features.csv
    """
    extraction_cfg = config.get('extraction', {})
    fname_cfg = config.get('filename_parsing', {})

    rp = _resolve_project_paths(config)
    DATA_DIR = rp['data_dir']
    OUTPUT_DIR = rp['output_dir']
    EXTRACTION_DIR = OUTPUT_DIR / "extraction_cache"
    EXTRACTION_DIR.mkdir(exist_ok=True, parents=True)

    # Metadata columns produced by the schema-mapping section above.
    META_COLS = STANDARD_COLS

    n_jobs_cfg = extraction_cfg.get('n_jobs', 'auto')
    drop_degenerate = _resolve_drop_degenerate(
        extraction_cfg.get('drop_degenerate_series', 'auto'))
    chunk_size = extraction_cfg.get('chunk_size', 200)
    n_jobs = (os.cpu_count() or 2) if n_jobs_cfg == 'auto' else n_jobs_cfg
    fdr_level = extraction_cfg.get('fdr_level', 0.01)
    target_n_features = extraction_cfg.get('target_n_features', 500)
    top_k_per_original_feature = extraction_cfg.get('top_k_per_original_feature', 20)
    run_relevance_filtering = extraction_cfg.get('run_relevance_filtering', True)

    delimiter = fname_cfg.get('delimiter', '_')
    field_order = fname_cfg.get('field_order', ['date_code', 'animal_id', 'timepoint_label', 'run_number'])

    baseline_value = profile.baseline_value
    injury_ref_tp = profile.resolved_injury_reference_timepoint
    reference_group = profile.resolved_reference_group

    print("=" * 60)
    print("1. LOAD ALL FILES")
    print("=" * 60)
    print()

    excel_files = list(DATA_DIR.glob("*.xlsx"))
    print(f"Found {len(excel_files)} Excel files in {DATA_DIR}")
    print()

    # Build a lookup from normalized filename -> standardized key row, plus a
    # fallback lookup by (animal_id, timepoint_days), mirroring the original
    # "match by FileName, else match by Animal ID + Timepoint" fallback.
    key_by_filename = {
        _normalize_filename(fn): row
        for fn, row in zip(std_df['filename'], std_df.to_dict('records'))
    }
    key_by_id_tp = {}
    for row in std_df.to_dict('records'):
        key_by_id_tp.setdefault((str(row['animal_id']), row['timepoint_days']), row)

    print("=" * 60)
    print("2. FEATURE EXTRACTION WITH TSFRESH")
    print("=" * 60)
    print()

    extracted_features_file = EXTRACTION_DIR / "tsfresh_extracted_features.parquet"

    if extracted_features_file.exists():
        print(f"Found existing extracted features: {extracted_features_file}")
        print("  Loading extracted features (skipping extraction)...")
        X_extracted = pd.read_parquet(extracted_features_file)

        if X_extracted.index.name is None:
            X_extracted.index.name = 'id'

        # A feature cache written by an earlier version can predate the
        # injury_status column. It is only consulted when injury status is read
        # from a label column rather than inferred from timepoint, so deriving
        # it from the baseline timepoint keeps the resolved masks identical
        # while letting an older cache load.
        if 'injury_status' not in X_extracted.columns:
            baseline_value = config.get('schema_mapping', {}).get('baseline_timepoint_value', 0)
            X_extracted['injury_status'] = np.where(
                X_extracted['timepoint_days'] == baseline_value, 'baseline', 'injured')
            print("  NOTE: cached features predate the injury_status column; "
                  "derived it from timepoint_days.")

        metadata_df = X_extracted[META_COLS].copy()
        X_extracted = X_extracted.drop(columns=META_COLS)

        # The cache stores the metadata current when it was written,
        # treatment_group included, and a changed animal key does not
        # invalidate it -- so a corrected key would otherwise be silently
        # ignored in favour of stale groups. The tsfresh features themselves
        # don't depend on the key, so refresh the key-derived columns and keep
        # the expensive cache.
        refreshed = set()
        for idx, fname in metadata_df['filename'].items():
            match = key_by_filename.get(_normalize_filename(fname))
            if match is None:
                continue
            for col in ('treatment_group', 'injury_status'):
                if col in match and metadata_df.at[idx, col] != match[col]:
                    metadata_df.at[idx, col] = match[col]
                    refreshed.add(col)
            if 'treatment_group' in match:
                metadata_df.at[idx, 'condition'] = (
                    f"{match['treatment_group']}{metadata_df.at[idx, 'timepoint_days']}"
                )
        if refreshed:
            print(f"  NOTE: the animal key disagrees with the cached metadata; "
                  f"refreshed {sorted(refreshed)} from the current key.")

        print(f"  Loaded {X_extracted.shape[1]} features from {X_extracted.shape[0]} files")
        print()
    else:
        print("No saved features found, extracting now.")
        print(f"  Noise-only series (constant to float precision): "
              f"{'dropped' if drop_degenerate else 'kept'} "
              f"(drop_degenerate_series="
              f"{extraction_cfg.get('drop_degenerate_series', 'auto')}, "
              f"numpy {np.__version__})")
        n_degenerate = 0

        # Get feature names from first file
        sample_file = excel_files[0]
        sample_df = pd.read_excel(sample_file, sheet_name=1)
        sample_df.columns = (sample_df.columns.str.lower()
                            .str.replace(' ', '_')
                            .str.replace('(', '')
                            .str.replace(')', ''))

        feature_names = [col for col in sample_df.columns if col != 'time']
        print(f"Found {len(feature_names)} time series features")

        def _process_one_file(file_path):
            """Load and process a single Excel file. Returns (metadata_dict, per_feature_dfs) or None if unparseable."""
            name = file_path.stem
            parsed = _parse_filename(name, delimiter, field_order, baseline_value)
            if parsed is None:
                return None

            date_code = parsed['date_code']
            animal_id = parsed['animal_id']
            timepoint_str = parsed['timepoint_label']
            timepoint_days = parsed['timepoint_days']
            run_number = parsed['run_number']

            filename_base = _normalize_filename(file_path.stem)
            key_match = key_by_filename.get(filename_base)

            if key_match is not None:
                treatment_group = key_match['treatment_group']
                injury_status = key_match.get('injury_status')
            else:
                key_match2 = key_by_id_tp.get((animal_id, timepoint_days))
                if key_match2 is not None:
                    treatment_group = key_match2['treatment_group']
                    injury_status = key_match2.get('injury_status')
                else:
                    treatment_group = 'Unknown'
                    injury_status = None

            file_id = f"{animal_id}_{timepoint_days}_{run_number}"

            df = pd.read_excel(file_path, sheet_name=1)
            df.columns = (df.columns.str.lower()
                        .str.replace(' ', '_')
                        .str.replace('(', '')
                        .str.replace(')', ''))

            time_col = df['time'].values if 'time' in df.columns else np.arange(len(df))

            per_feature_dfs = {}
            n_degenerate_local = 0
            for feat_name in feature_names:
                if feat_name not in df.columns:
                    continue

                x = df[feat_name].values
                valid_mask = ~np.isnan(x)
                if not np.any(valid_mask):
                    continue

                x_clean = x[valid_mask]
                t_clean = time_col[valid_mask]

                x_trimmed, kept_idx = trim_flat_edges(np.round(x_clean, 15))

                if len(x_trimmed) == 0:
                    x_final = x_clean
                    t_final = t_clean
                else:
                    t_trimmed = t_clean[kept_idx]
                    if np.all(x_trimmed == 0):
                        x_final = x_clean
                        t_final = t_clean
                    else:
                        x_final = x_trimmed
                        t_final = t_trimmed

                if len(x_final) == 0 or len(np.unique(np.round(x_final, 15))) <= 1:
                    continue

                if np.isnan(x_final).any() or np.isinf(x_final).any():
                    continue

                # Skip series that are constant to within floating-point noise
                # (untracked/frozen markers). The np.round(..., 15) check above
                # is absolute, so it only catches this for values near 1.0 -- a
                # joint angle of ~125 deg wobbling by 1e-13 slips through, and
                # numpy >= 2.2 then refuses to histogram it, killing the whole
                # extraction inside tsfresh.
                scale = np.abs(x_final).max()
                if drop_degenerate and scale > 0 and np.ptp(x_final) <= scale * 1e-10:
                    n_degenerate_local += 1
                    continue

                per_feature_dfs[feat_name] = pd.DataFrame({
                    'id': file_id,
                    'time': t_final,
                    'value': x_final
                })

            metadata_entry = {
                'file_id': file_id,
                'animal_id': animal_id,
                'treatment_group': treatment_group,
                'timepoint_days': timepoint_days,
                'timepoint_label': timepoint_str,
                'run_number': run_number,
                'date_code': date_code,
                'filename': file_path.name,
                'condition': f"{treatment_group}{timepoint_days}",
                'injury_status': injury_status,
            }

            return metadata_entry, per_feature_dfs, n_degenerate_local

        # Files are read one chunk at a time (see the chunk loop below), so
        # only chunk_size trials are ever resident in memory.
        def _load_files(files, desc):
            """Read trials into tsfresh containers plus their metadata."""
            timeseries_dict = {feat_name: [] for feat_name in feature_names}
            metadata_list = []
            n_degenerate = 0

            # Process each file
            n_io_workers = extraction_cfg.get('n_io_workers', 'auto')
            if n_io_workers == 'auto':
                n_io_workers = min(32, (os.cpu_count() or 4) * 4)

            with ThreadPoolExecutor(max_workers=n_io_workers) as executor:
                futures = {executor.submit(_process_one_file, fp): fp for fp in files}
                for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
                    file_path = futures[future]
                    try:
                        result = future.result()
                    except Exception as e:
                        print(f"  ERROR processing {file_path.name}: {e}")
                        continue

                    if result is None:
                        continue

                    metadata_entry, per_feature_dfs, n_degen = result
                    n_degenerate += n_degen
                    metadata_list.append(metadata_entry)
                    for feat_name, feat_df in per_feature_dfs.items():
                        timeseries_dict[feat_name].append(feat_df)


            # Combine time series DataFrames for each feature kind to prepare for TSFresh extraction
            for feat_name in feature_names:
                if len(timeseries_dict[feat_name]) > 0:
                    combined_df = pd.concat(timeseries_dict[feat_name], ignore_index=True)
                    combined_df = combined_df.dropna()
                    if len(combined_df) > 0:
                        timeseries_dict[feat_name] = combined_df
                    else:
                        del timeseries_dict[feat_name]
                else:
                    if feat_name in timeseries_dict:
                        del timeseries_dict[feat_name]

            return timeseries_dict, metadata_list, n_degenerate

        def _extract(container):
            return extract_features(
                timeseries_container=container,
                column_id='id',
                column_sort='time',
                column_kind=None,
                column_value='value',
                default_fc_parameters=None,
                n_jobs=n_jobs,
                disable_progressbar=False
            )

        # Extraction runs in chunks, each saved as it completes, so an
        # interrupted run (a Colab disconnect) resumes from the last finished
        # chunk. Series are independent, so chunking cannot change a feature
        # value; imputation, which does look across trials, still happens once
        # over the combined matrix below. chunk_size: 0 disables chunking.
        print("Extracting TSFresh features (this will take a while)...")

        if not chunk_size or chunk_size >= len(excel_files):
            file_chunks = [excel_files]
        else:
            file_chunks = [excel_files[i:i + chunk_size]
                           for i in range(0, len(excel_files), chunk_size)]

        n_chunks = len(file_chunks)
        resumable = n_chunks > 1
        chunk_dir = EXTRACTION_DIR / "chunks"
        if resumable:
            chunk_dir.mkdir(exist_ok=True, parents=True)
            print(f"  {n_chunks} chunks of up to {chunk_size} files. Each is read,"
                  f" extracted and saved to {chunk_dir.name}/ before the next one"
                  f" starts, so an interrupted run resumes from there.")

        metadata_list = []
        n_degenerate = 0
        part_files = []
        in_memory = []

        for i, files in enumerate(file_chunks, 1):
            label = f"chunk {i}/{n_chunks}" if resumable else "all files"
            part_file = chunk_dir / f"chunk_{i:04d}.parquet" if resumable else None
            meta_file = chunk_dir / f"chunk_{i:04d}_meta.parquet" if resumable else None

            if part_file is not None and part_file.exists() and meta_file.exists():
                print(f"  {label}: already done, loading")
                metadata_list.extend(pd.read_parquet(meta_file).to_dict("records"))
                part_files.append(part_file)
                continue

            desc = f"Processing files ({label})" if resumable else "Processing files"
            timeseries_dict, chunk_meta, chunk_degenerate = _load_files(files, desc)
            metadata_list.extend(chunk_meta)
            n_degenerate += chunk_degenerate

            X_chunk = _extract(timeseries_dict)
            del timeseries_dict

            if part_file is not None:
                X_chunk.to_parquet(part_file)
                pd.DataFrame(chunk_meta).to_parquet(meta_file)
                part_files.append(part_file)
                del X_chunk
            else:
                in_memory.append(X_chunk)
            gc.collect()

        print(f"Processed {len(metadata_list)} files successfully")
        if n_degenerate:
            print(f"  Skipped {n_degenerate} series that were constant to within "
                  f"floating-point noise (untracked/frozen markers)")
        print()

        if part_files:
            X_extracted = pd.concat([pd.read_parquet(f) for f in part_files])
        else:
            X_extracted = in_memory[0]
        in_memory.clear()
        gc.collect()

        X_extracted = X_extracted.reindex(
            [m['file_id'] for m in metadata_list if m['file_id'] in X_extracted.index])

        print(f"  Extracted {X_extracted.shape[1]} features from {X_extracted.shape[0]} files")
        print()

        # Impute NaN values
        print("  Imputing NaN values...")
        X_extracted = impute(X_extracted)

        # Save extracted features with metadata
        print(f"  Saving to: {extracted_features_file}")
        metadata_df = pd.DataFrame(metadata_list)
        metadata_df.set_index('file_id', inplace=True)

        metadata_df_deduped = metadata_df[~metadata_df.index.duplicated(keep='first')]

        X_extracted_with_meta = X_extracted.copy()
        for col in META_COLS:
            X_extracted_with_meta[col] = metadata_df_deduped.reindex(X_extracted_with_meta.index)[col].values

        X_extracted_with_meta.to_parquet(extracted_features_file, index=True)


        # The full matrix is saved, so the per-chunk resume files are redundant.

        chunk_dir = EXTRACTION_DIR / "chunks"

        if chunk_dir.is_dir():

            for f in chunk_dir.glob("chunk_*.parquet"):

                f.unlink()

            chunk_dir.rmdir()
        print(f"  Saved {X_extracted_with_meta.shape[0]} files x {X_extracted_with_meta.shape[1]} features")
        print()

        metadata_df = metadata_df_deduped

    # NOTE: TSFresh extraction can take 30-90 minutes depending on how many files you have.
    # The result is cached as a .parquet file in EXTRACTION_DIR
    # On every run, the cached file will be loaded instantly

    # Relevance filtering is conditional. Stage 1 (injury) needs both
    # baseline and injured data present; Stage 2 (treatment) needs at least
    # 2 treatment groups.
    relevance_injury = None
    relevance_treatment = None

    can_run_stage1 = profile.has_baseline and profile.has_injured_data
    can_run_stage2 = len(profile.groups) >= 2 and profile.has_injured_data

    if not run_relevance_filtering:
        print("extraction.run_relevance_filtering = false; skipping relevance filtering, keeping all extracted features.")
    else:
        print("=" * 60)
        print("3. CALCULATE TWO-STAGE RELEVANCE TABLES")
        print("=" * 60)
        print()
        _injury_desc = (f"baseline vs {injury_ref_tp}dpi" if profile.resolved_injury_status_baseline_label is None
                        else f"'{profile.resolved_injury_status_baseline_label}' vs '{profile.resolved_injury_status_injured_label}' (via injury_status_col)")
        print(f"  Stage 1: Injury relevance ({_injury_desc}); {'will run' if can_run_stage1 else 'SKIPPED (no baseline/injury-reference data)'}")
        print(f"  Stage 2: Treatment relevance (reference group vs others); {'will run' if can_run_stage2 else 'SKIPPED (fewer than 2 treatment groups present)'}")
        print()

        relevance_injury_file = EXTRACTION_DIR / "relevance_injury.parquet"
        relevance_treatment_file = EXTRACTION_DIR / "relevance_treatment.parquet"

        if can_run_stage1:
            if relevance_injury_file.exists():
                print("  Found cached injury relevance table...")
                relevance_injury = pd.read_parquet(relevance_injury_file)
            else:
                print("  Stage 1: Injury relevance...")
                metadata_df = metadata_df[~metadata_df.index.duplicated(keep='first')]
                metadata_df = metadata_df.reindex(X_extracted.index)

                baseline_mask, injured_mask = _resolve_baseline_injured_masks(
                    metadata_df, baseline_value, injury_ref_tp, None,
                    profile.resolved_injury_status_baseline_label,
                    profile.resolved_injury_status_injured_label
                )
                comparison_mask = baseline_mask | injured_mask

                X_injury = X_extracted.loc[comparison_mask]
                y_injury = pd.Series(
                    baseline_mask.loc[comparison_mask].astype(int),
                    index=metadata_df.index[comparison_mask]
                )

                print(f"    Files: {len(y_injury)} ({y_injury.sum()} baseline, {len(y_injury) - y_injury.sum()} injured)")

                relevance_injury = calculate_relevance_table(
                    X_injury,
                    y_injury,
                    ml_task='classification',
                    fdr_level=fdr_level,
                    n_jobs=n_jobs
                )

                print(f"    Found {(relevance_injury['relevant']==True).sum()} significant features")
                print()

                relevance_injury.to_parquet(relevance_injury_file)

        if can_run_stage2:
            if relevance_treatment_file.exists():
                print("  Found cached treatment relevance table...")
                relevance_treatment = pd.read_parquet(relevance_treatment_file)
            else:
                print("  Stage 2: Treatment relevance...")
                metadata_df = metadata_df[~metadata_df.index.duplicated(keep='first')]
                metadata_df = metadata_df.reindex(X_extracted.index)

                _, all_injured_mask = _resolve_baseline_injured_masks(
                    metadata_df, baseline_value, injury_ref_tp, None,
                    profile.resolved_injury_status_baseline_label,
                    profile.resolved_injury_status_injured_label
                )

                if injury_ref_tp is not None:
                    strict_post_injury_mask = all_injured_mask & (metadata_df['timepoint_days'] > injury_ref_tp)
                else:
                    strict_post_injury_mask = pd.Series(False, index=metadata_df.index)

                if strict_post_injury_mask.sum() > 0:
                    post_injury_mask = strict_post_injury_mask
                else:
                    post_injury_mask = all_injured_mask
                    print("    NOTE: no timepoints exist strictly after the injury reference; "
                          "comparing treatment groups across all injured data instead of "
                          "restricting to a later window.")

                X_treatment = X_extracted.loc[post_injury_mask]
                y_treatment_raw = metadata_df.loc[post_injury_mask, 'treatment_group']

                if reference_group is not None:
                    # Binary target: 0 = reference group (e.g. Vehicle), 1 = everything else
                    y_treatment = (y_treatment_raw != reference_group).astype(int)
                    multiclass = False
                    print(f"    Files: {len(y_treatment)} at post-injury timepoints")
                    print(f"    Groups: {y_treatment.value_counts().to_dict()} (0={reference_group}, 1=Other)")
                else:
                    # No single reference group configured/available;
                    # fall back to multiclass relevance across all groups present.
                    y_treatment = y_treatment_raw.astype('category').cat.codes
                    multiclass = True
                    print(f"    Files: {len(y_treatment)} at post-injury timepoints")
                    print(f"    Groups (multiclass): {y_treatment_raw.value_counts().to_dict()}")

                relevance_treatment = calculate_relevance_table(
                    X_treatment,
                    y_treatment,
                    ml_task='classification',
                    multiclass=multiclass,
                    fdr_level=fdr_level,
                    n_jobs=n_jobs
                )

                print(f"    Found {(relevance_treatment['relevant']==True).sum()} significant features")
                print()

                relevance_treatment.to_parquet(relevance_treatment_file)

    print("=" * 60)
    print("4. SELECT FEATURES BY RELEVANCE (IF COMPUTED)")
    print("=" * 60)
    print()

    if relevance_injury is not None and relevance_treatment is not None:
        selected_features = select_features_by_relevance(
            relevance_injury,
            relevance_treatment,
            target_n_features=target_n_features,
            top_k_per_original=top_k_per_original_feature
        )
    elif relevance_injury is not None or relevance_treatment is not None:
        only_table = relevance_injury if relevance_injury is not None else relevance_treatment
        which = "injury" if relevance_injury is not None else "treatment"
        print(f"  Only {which} relevance was computable; selecting from that table alone.")
        relevant = only_table[only_table['relevant'] == True].copy()
        n_to_select = min(target_n_features, len(relevant))
        selected_features = relevant.nsmallest(n_to_select, 'p_value')['feature'].tolist()
        print(f"  Selected {len(selected_features)} features")
    else:
        print("  No relevance tables computed; keeping all extracted features.")
        selected_features = list(X_extracted.columns)

    print()

    if len(selected_features) == 0:
        raise ValueError("No features selected! Try adjusting parameters.")

    print("=" * 60)
    print("5. CREATING FINAL EXTRACTED FEATURE CSV")
    print("=" * 60)

    # Create final feature matrix
    X_final = X_extracted[selected_features].copy()

    # Add metadata columns
    for col in META_COLS:
        X_final[col] = metadata_df.loc[X_final.index, col].values

    # Reorder: metadata first, then features
    feature_cols = [c for c in X_final.columns if c not in META_COLS]
    X_final = X_final[META_COLS + feature_cols]

    # Summary statistics
    print(f"Total files processed: {X_final.shape[0]}")
    print(f"Features selected: {len(feature_cols)}")
    print(f"Treatment groups: {X_final['treatment_group'].value_counts().to_dict()}")
    print(f"Timepoints: {sorted(X_final['timepoint_days'].unique())}")
    print()
    print(f"Cached features: {extracted_features_file}")

    return X_final


def load_fixed_lambdas(config: dict):
    """
    Returns the fixed-lambda dict if reproducibility.use_fixed_lambdas is
    true in config, else None. skew_and_scale fits lambda fresh per-run when
    this returns None.
    """
    import json

    repro_cfg = config.get("reproducibility", {})
    if not repro_cfg.get("use_fixed_lambdas", False):
        return None

    rp = _resolve_project_paths(config)
    lambdas_path = rp["project_root"] / repro_cfg.get("fixed_lambdas_file", "fixed_lambdas.json")
    with open(lambdas_path) as f:
        return json.load(f)


def skew_and_scale(df: pd.DataFrame, skew_threshold: float = 1.0, meta_cols=None, fixed_lambdas: dict = None) -> pd.DataFrame:

    """
    1. For each of the features column, calculates how skewed the distribution is
    Meaning: Skewness > threshold then it will apply Yeo-Johnson transformation in order to normalize it.
    (because Yeo-Johnson works on both of positive and negative values)
     - ANOVA & linear regression assumes the roughly normal distributions
    2. Then standardizes all of the features so they will have a mean = 0 & stdev = 1
     - Standardization will prevent the features with large raw values from dominating the data & Stats

    Parameters:
    df (output from Stage 1) & skew_threshold
    fixed_lambdas: optional dict mapping column name -> frozen Yeo-Johnson lambda.
        When provided, a flagged column uses this fixed lambda instead of fitting
        one fresh, for cross-run/cross-environment reproducibility. Columns not
        present in fixed_lambdas still fit fresh.

    Returns:
    df_t  : same shape as input, but feature columns are now transformed
    """
    from scipy import stats
    from sklearn.preprocessing import StandardScaler

    if meta_cols is None:
        meta_cols = STANDARD_COLS
    feature_cols = [c for c in df.columns if c not in meta_cols]

    df_transformed = df.copy()
    skewed_count = 0

    # Step 1: Apply Yeo-Johnson if skewness exceeds threshold
    for col in feature_cols:
        skewness = df[col].skew()
        if abs(skewness) > skew_threshold:
            if fixed_lambdas is not None and col in fixed_lambdas:
                transformed = stats.yeojohnson(df[col], lmbda=fixed_lambdas[col])
            else:
                transformed, _ = stats.yeojohnson(df[col])
            df_transformed[col] = transformed
            skewed_count += 1

    # Step 2: Standardize all features
    scaler = StandardScaler()
    df_transformed[feature_cols] = scaler.fit_transform(df_transformed[feature_cols])

    print(f"  Applied skew adjustment to {skewed_count}/{len(feature_cols)} features")
    print(f"  Standardized all features globally")

    return df_transformed


def compute_pca(df: pd.DataFrame, meta_cols: list, n_components: int = None) -> tuple:
    """
    Perform PCA on feature columns.
    """
    from sklearn.decomposition import PCA

    feature_cols = [c for c in df.columns if c not in meta_cols]

    X = df[feature_cols].values
    pca_model = PCA(n_components=n_components)
    pc_scores = pca_model.fit_transform(X)

    pc_cols = [f'PC{i+1}' for i in range(pc_scores.shape[1])]
    pc_df = pd.DataFrame(pc_scores, columns=pc_cols, index=df.index)

    for col in meta_cols:
        pc_df[col] = df[col].values
    pc_df = pc_df[meta_cols + pc_cols]

    explained_var = pca_model.explained_variance_ratio_

    return pca_model, pc_df, explained_var, feature_cols


def compute_mahalanobis_distance(pc_df: pd.DataFrame, n_pcs: int, baseline_value,
                                  injury_ref_tp, reference_group,
                                  pca_loadings: pd.DataFrame = None,
                                  injury_status_baseline_label=None, injury_status_injured_label=None) -> tuple:
    """
    Compute Mahalanobis distance to baseline distribution in PC space.
    Higher scores indicate better recovery (closer to baseline).

    Returns
    -------
    (mahal_scores, feature_importance, normalized)
    normalized=False means an injured reference wasn't available to rescale
    onto 0-100, and mahal_scores is the raw distance instead (still higher =
    closer to baseline, just not on the standard scale).
    """
    from scipy.linalg import inv

    pc_cols = [f'PC{i+1}' for i in range(n_pcs)]
    data = pc_df[pc_cols].values

    baseline_mask, injured_mask = _resolve_baseline_injured_masks(
        pc_df, baseline_value, injury_ref_tp, reference_group,
        injury_status_baseline_label, injury_status_injured_label
    )
    baseline_data = data[baseline_mask.values]

    baseline_mean = baseline_data.mean(axis=0)
    baseline_cov = np.cov(baseline_data.T)
    baseline_cov += np.eye(baseline_cov.shape[0]) * 1e-6

    try:
        baseline_cov_inv = inv(baseline_cov)
    except Exception:
        baseline_cov_inv = np.linalg.pinv(baseline_cov)

    feature_importance = None
    if pca_loadings is not None and all(pc in pca_loadings.index for pc in pc_cols):
        pc_weights = np.diag(baseline_cov_inv)
        loadings_subset = pca_loadings.loc[pc_cols]
        feature_importance = (loadings_subset.T ** 2 * pc_weights).sum(axis=1)

    mahal_distances = np.zeros(len(pc_df))

    for i in range(len(pc_df)):
        point = data[i]
        diff = point - baseline_mean
        mahal_distances[i] = np.sqrt(np.dot(np.dot(diff, baseline_cov_inv), diff))

    # Distance is already "higher = further from baseline"; flip sign so
    # higher = more similar to baseline, consistent with the other metrics,
    # before attempting any rescaling.
    mahal_scores = -mahal_distances

    mahal_scores, normalized = _rescale_to_0_100(mahal_scores, baseline_mask, injured_mask)

    return pd.Series(mahal_scores, index=pc_df.index), feature_importance, normalized


def _resolve_group_colors(configured_colors: dict, groups: list) -> dict:
    """Fill in colors for any group not explicitly configured, from a default palette."""
    colors = dict(configured_colors or {})
    used = set(colors.values())
    remaining = [c for c in _DEFAULT_PALETTE if c not in used]
    palette_iter = iter(remaining)
    for g in groups:
        if g not in colors:
            colors[g] = next(palette_iter, 'gray')
    return colors


def _get_improvements(animal_tp_avg: pd.DataFrame, treatment: str, metric_name: str,
                       tp_start, tp_end) -> list:
    """Per-animal change in metric_name from tp_start to tp_end, for one treatment group."""
    improvements = []
    subset = animal_tp_avg[animal_tp_avg['treatment_group'] == treatment]

    for animal_id in subset['animal_id'].unique():
        animal_data = subset[subset['animal_id'] == animal_id]
        animal_data = animal_data[animal_data['timepoint_days'].isin([tp_start, tp_end])]

        if len(animal_data) < 2:
            continue

        val_start = animal_data[animal_data['timepoint_days'] == tp_start][metric_name].values
        val_end = animal_data[animal_data['timepoint_days'] == tp_end][metric_name].values

        if len(val_start) > 0 and len(val_end) > 0:
            improvements.append(val_end[0] - val_start[0])

    return improvements


def select_features_by_relevance(relevance_injury, relevance_treatment,
                                 target_n_features=500,
                                 top_k_per_original=20):
    """
    Helper function to select features using TSFresh's combine_relevance_tables.
    Combines features relevant to differentiating both injury and treatment group, then selects top features.

    Parameters:
    -----------
    relevance_injury : Relevance table for injury (baseline vs injury reference timepoint)
    relevance_treatment : Relevance table for treatment (reference group vs other groups)
    target_n_features : Total number of features to select
    top_k_per_original : Maximum features to keep per original feature
    """
    # Normalize index for 'feature' column
    for df in [relevance_injury, relevance_treatment]:
        if df.index.name == 'feature':
            if 'feature' in df.columns:
                df.reset_index(drop=True, inplace=True)
            else:
                df.reset_index(inplace=True)

    print("  Combining relevance tables using TSFresh...")

    # Combine both relevance tables
    combined_relevance = combine_relevance_tables(
        [relevance_injury, relevance_treatment]
    )

    # Filter to significant features (passed FDR correction)
    combined_relevant = combined_relevance[combined_relevance['relevant'] == True].copy()

    print(f"  Combined relevance: {len(combined_relevant)} significant features")

    if len(combined_relevant) == 0:
        raise ValueError("No significant features found after filtering!")

    # Select top-N by smallest p-value
    n_to_select = min(target_n_features, len(combined_relevant))
    selected_combined = combined_relevant.nsmallest(n_to_select, 'p_value')
    intersection = selected_combined['feature'].tolist()

    print(f"    Selected top-{n_to_select} significant features")

    # Balance for diversity across original features
    if top_k_per_original is not None and len(intersection) > 0:
        print(f"  Balancing: limiting to top-{top_k_per_original} per original feature...")

        intersection_df = pd.DataFrame({'feature': intersection})
        intersection_df = intersection_df.merge(
            selected_combined[['feature', 'p_value']],
            on='feature',
            how='left'
        )

        # Extract original feature name (before __)
        intersection_df['original_feature'] = intersection_df['feature'].str.split('__').str[0]

        # Keep top-K per original feature
        # Rank within each original feature and take the top K. Equivalent to
        # nsmallest-per-group, but without groupby().apply(): as of pandas 3.0
        # that drops the grouping column, so the 'original_feature' lookup
        # below raised KeyError.
        rank_in_group = (intersection_df
                         .groupby('original_feature')['p_value']
                         .rank(method='first'))
        balanced = (intersection_df[rank_in_group <= top_k_per_original]
                    .sort_values(['original_feature', 'p_value'], kind='stable')
                    .reset_index(drop=True))
        selected = balanced['feature'].tolist()

        selected_original_features = set(balanced['original_feature'].unique())
        print(f"    After balancing: {len(selected)} features spanning {len(selected_original_features)} original features")
    else:
        selected = intersection

    # Print summary of original features
    if len(selected) > 0:
        all_original_features = set()
        all_original_features.update(relevance_injury['feature'].str.split('__').str[0].unique())
        all_original_features.update(relevance_treatment['feature'].str.split('__').str[0].unique())

        selected_original_features = set([f.split('__')[0] for f in selected])
        not_selected_original_features = all_original_features - selected_original_features

        print(f"\n  Original feature selection summary:")
        print(f"    Selected: {len(selected_original_features)} original features")
        print(f"      {sorted(selected_original_features)}")
        print(f"    Not selected: {len(not_selected_original_features)} original features")
        if len(not_selected_original_features) > 0:
            print(f"      {sorted(not_selected_original_features)}")

    return selected


def select_features_by_anova_slope(df: pd.DataFrame, p_value_threshold: float = 0.1,
                                    post_injury_tps=None, min_timepoints_per_animal: int = 3,
                                    meta_cols=None) -> pd.DataFrame:
    """
    Helper function to perform feature selection using recovery slope differences (ANOVA).

    Computes recovery slopes (injury reference timepoint -> last timepoint) for each animal and tests
    for differences between treatment groups using one-way ANOVA.
    """
    from scipy import stats
    from sklearn.linear_model import LinearRegression

    print(f"\nANOVA Slope Method (p < {p_value_threshold})")

    if meta_cols is None:
        meta_cols = STANDARD_COLS
    feature_cols = [col for col in df.columns if col not in meta_cols]

    # Step 1: Aggregate across runs (mean per animal x timepoint) so each animal only has one value per timepoint
    print("  Step 1: Aggregating across runs...")
    df_agg = df.groupby(['animal_id', 'treatment_group', 'timepoint_days'])[feature_cols].mean().reset_index()

    # Step 2: Compute slopes per animal per feature
    print("  Step 2: Computing recovery slopes per animal...")

    slope_results = []

    for feat in feature_cols:
        # Get data for this feature
        feat_data = df_agg[['animal_id', 'treatment_group', 'timepoint_days', feat]].copy()
        feat_data = feat_data[feat_data['timepoint_days'].isin(post_injury_tps)]
        feat_data = feat_data.dropna(subset=[feat])

        # Compute slope for each animal
        animal_slopes = []

        for animal_id in feat_data['animal_id'].unique():
            animal_data = feat_data[feat_data['animal_id'] == animal_id].sort_values('timepoint_days')

            if len(animal_data) < min_timepoints_per_animal:
                continue

            # Fit linear regression: feature_value ~ timepoint_days
            X = animal_data['timepoint_days'].values.reshape(-1, 1)
            y = animal_data[feat].values

            try:
                reg = LinearRegression()
                reg.fit(X, y)
                slope = reg.coef_[0]

                animal_slopes.append({
                    'animal_id': animal_id,
                    'treatment_group': animal_data['treatment_group'].iloc[0],
                    'slope': slope,
                    'feature': feat
                })
            except Exception:
                continue

        if len(animal_slopes) == 0:
            continue

        # Step 3: Test for slope differences between treatment groups (ANOVA)
        slopes_df = pd.DataFrame(animal_slopes)
        treatment_groups = slopes_df['treatment_group'].unique()

        if len(treatment_groups) < 2:
            continue

        # Prepare data for ANOVA
        groups = [slopes_df[slopes_df['treatment_group'] == tg]['slope'].values
                 for tg in treatment_groups]

        try:
            f_stat, p_value = stats.f_oneway(*groups)

            # Compute mean slopes per treatment
            mean_slopes = slopes_df.groupby('treatment_group')['slope'].mean()

            result_row = {
                'feature': feat,
                'f_statistic': f_stat,
                'p_value': p_value,
                'n_animals': len(slopes_df)
            }
            # Mean slope per group, built dynamically for however many
            # groups are present.
            for tg in treatment_groups:
                result_row[f'mean_slope_{tg}'] = mean_slopes.get(tg, np.nan)

            slope_results.append(result_row)
        except Exception:
            continue

    # Create results dataframe
    slope_stats_df = pd.DataFrame(slope_results)

    if len(slope_stats_df) == 0:
        raise ValueError("No features with valid slopes computed!")

    print(f"  Computed slopes for {len(slope_stats_df)} features")
    print(f"  Mean F-statistic: {slope_stats_df['f_statistic'].mean():.3f}")
    print(f"  Mean p-value: {slope_stats_df['p_value'].mean():.4f}")

    # Select features by p-value threshold
    selected = slope_stats_df[slope_stats_df['p_value'] < p_value_threshold].copy()
    selected = selected.sort_values('f_statistic', ascending=False)

    print(f"\n  Selected {len(selected)} features with p < {p_value_threshold}")
    print(f"  Selection rate: {100 * len(selected) / len(slope_stats_df):.1f}%")

    if len(selected) > 0:
        print(f"\n  Top 5 features by F-statistic:")
        for i, row in selected.head(5).iterrows():
            print(f"    {row['feature']}: F={row['f_statistic']:.2f}, p={row['p_value']:.4f}")

    return selected


