#CKS: Mahalanobis recovery score, with no treatment-based feature selection.

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import cks_core as core
import feature_profile
import figures

META = core.STANDARD_COLS
warnings.simplefilter("ignore")


# ---------------------------------------------------------------- selection

def injury_relevant_features(X, meta, profile, cfg):
    """Step 2. Features that differ between baseline and the injury reference,
    pooling every treatment group so no treatment label is consulted."""
    from tsfresh.feature_selection.relevance import calculate_relevance_table

    ex = cfg.get("extraction", {})
    n_jobs = ex.get("n_jobs", 1)
    if n_jobs == "auto":                       # same resolution run_extraction uses
        import os as _os
        n_jobs = _os.cpu_count() or 2
    baseline_mask, injured_mask = core._resolve_baseline_injured_masks(
        meta, profile.baseline_value, profile.resolved_injury_reference_timepoint,
        None,                                    # <- no reference group: all arms pooled
        profile.resolved_injury_status_baseline_label,
        profile.resolved_injury_status_injured_label)
    comparison = baseline_mask | injured_mask
    y = pd.Series(baseline_mask[comparison].astype(int), index=meta.index[comparison])
    print(f"  injury relevance: {int(y.sum())} baseline vs {int((~y.astype(bool)).sum())} injured "
          f"trials, all groups pooled")

    table = calculate_relevance_table(X.loc[comparison], y, ml_task="classification",
                                      fdr_level=ex.get("fdr_level", 0.01),
                                      n_jobs=n_jobs)
    selected = core.select_features_by_relevance(
        table.copy(), table.copy(),
        target_n_features=ex.get("target_n_features", 500),
        top_k_per_original=ex.get("top_k_per_original_feature", 20))
    print(f"  kept {len(selected)} features")
    return selected


def key_trials(extracted, std):
    """Keep only the trials the animal key lists, with group and timepoint taken
    from the key, so features cached from another dataset are not used."""
    key = std.assign(f=std.filename.map(core._normalize_filename)).set_index("f")
    f = extracted.filename.map(core._normalize_filename)
    missing = key.index.difference(f)
    if len(missing):
        raise core.ConfigError(
            f"{len(missing)} trials in the animal key are not in the feature cache "
            f"(e.g. {missing[0]}). The cache in outputs/extraction_cache/ belongs to "
            "another dataset: move it aside so this one is extracted.")
    keep = f.isin(key.index).values
    out = extracted[keep].copy()
    for c in ("treatment_group", "timepoint_days"):
        out[c] = key.loc[f[keep].values, c].values
    return out


def scale(X, meta, cols, cfg):
    frame = X[cols].copy()
    for c in META:
        frame[c] = meta.loc[frame.index, c].values
    return core.skew_and_scale(
        frame[META + cols],
        skew_threshold=cfg.get("transform_select_advanced", {}).get("skew_threshold", 1.0),
        meta_cols=META, fixed_lambdas=core.load_fixed_lambdas(cfg))


# ------------------------------------------------------------------ scoring

SCORE_NAMES = {"mahalanobis": "CKS", "axis_l1": "CKS_C"}


def score_name(cfg):
    return SCORE_NAMES[cfg.get("recovery_scores", {}).get("metric", "mahalanobis")]


def axis_l1_scores(pc_df, n_pcs, profile):
    """CKS_C: |a| + b in the baseline-whitened PC space, where a is the signed
    distance along the baseline -> injury-reference axis and b the distance off
    it. Whitening uses the same baseline covariance and 1e-6 ridge as
    compute_mahalanobis_distance, so plain distance in this space IS CKS."""
    x = pc_df[[f"PC{i + 1}" for i in range(n_pcs)]].to_numpy()
    base, inj = core._resolve_baseline_injured_masks(
        pc_df, profile.baseline_value, profile.resolved_injury_reference_timepoint,
        profile.resolved_reference_group, profile.resolved_injury_status_baseline_label,
        profile.resolved_injury_status_injured_label)
    mu = x[base.values].mean(axis=0)
    L = np.linalg.cholesky(np.cov(x[base.values].T) + np.eye(n_pcs) * 1e-6)
    z = np.linalg.solve(L, (x - mu).T).T
    u = z[inj.values].mean(axis=0)
    u = u / np.linalg.norm(u)
    a = z @ u
    b = np.linalg.norm(z - np.outer(a, u), axis=1)
    # higher = more like baseline, as the rescale expects
    return core._rescale_to_0_100(-(np.abs(a) + b), base, inj)


def score_mode(std, profile):
    """cks when the data have both a baseline and an injury reference; otherwise
    only a Mahalanobis distance, from baseline if there is one, else from the
    reference group."""
    base, inj = core._resolve_baseline_injured_masks(
        std, profile.baseline_value, profile.resolved_injury_reference_timepoint, None,
        profile.resolved_injury_status_baseline_label,
        profile.resolved_injury_status_injured_label)
    if base.any() and inj.any():
        return "cks"
    if base.any():
        return "baseline_distance"
    if profile.resolved_reference_group in profile.groups and len(profile.groups) >= 2:
        return "reference_distance"
    raise core.ConfigError(
        "No baseline and no reference group alongside other groups, so there is nothing "
        "to measure a Mahalanobis distance from. Set reference.reference_group.")


def reference_distance(pc_df, n_pcs, reference):
    """Mahalanobis distance from the reference group's trials at the same timepoint."""
    x = pc_df[[f"PC{i + 1}" for i in range(n_pcs)]].to_numpy()
    out = np.full(len(pc_df), np.nan)
    for t in sorted(pc_df.timepoint_days.unique()):
        at = (pc_df.timepoint_days == t).values
        ref = x[at & (pc_df.treatment_group == reference).values]
        if len(ref) <= n_pcs:
            print(f"  day {t}: {len(ref)} {reference} trials is too few for {n_pcs} PCs; "
                  "distance left blank")
            continue
        inv = np.linalg.pinv(np.cov(ref.T) + np.eye(n_pcs) * 1e-6)
        d = x[at] - ref.mean(axis=0)
        out[at] = np.sqrt(np.einsum("ij,jk,ik->i", d, inv, d))
    return out


def distance_only(X, meta, profile, cfg, out_dir, mode):
    """No baseline or no injury reference: a Mahalanobis distance on every usable
    feature (the injury filter needs both), with no rescaling and no tests."""
    usable = X.columns[np.isfinite(X).all().values & (X.std() > 0).values].tolist()
    n_pcs = min(cfg.get("recovery_scores", {}).get("n_pcs", 10), len(usable))
    print(f"  {len(usable)} usable features, {n_pcs} PCs")
    _, pc_df, _, _ = core.compute_pca(scale(X, meta, usable, cfg), META, n_components=n_pcs)
    if mode == "baseline_distance":
        s, _, _ = core.compute_mahalanobis_distance(
            pc_df, n_pcs, profile.baseline_value, None, None, None,
            profile.resolved_injury_status_baseline_label, None)
        dist, frm = -s.values, f"baseline (day {profile.baseline_value})"
    else:
        ref = profile.resolved_reference_group
        dist, frm = reference_distance(pc_df, n_pcs, ref), f"{ref} at the same timepoint"
    out = meta.copy()
    out["mahalanobis_distance"] = dist
    out.to_csv(out_dir / "mahalanobis_distance_trials.csv", index=False)
    (out.groupby(["animal_id", "treatment_group", "timepoint_days"])["mahalanobis_distance"]
        .mean().reset_index()
        .to_csv(out_dir / "mahalanobis_distance_by_animal.csv", index=False))
    json.dump({"mode": mode, "distance_from": frm, "n_features": len(usable), "n_pcs": n_pcs},
              open(out_dir / "mahalanobis_distance.json", "w"), indent=1)
    print(f"\nCKS needs both a baseline and an injury reference; computed the Mahalanobis "
          f"distance from {frm} instead (higher = further away). wrote {out_dir}")


def cks(frame, profile, cfg):
    """Step 4. Distance to baseline in PC space, on the 0-100 scale: Mahalanobis
    (CKS) by default, or CKS_C when recovery_scores.metric is axis_l1. The
    column stays "CKS" internally whichever metric filled it."""
    rs = cfg.get("recovery_scores", {})
    n_pcs = rs.get("n_pcs", 10)
    _, pc_df, _, _ = core.compute_pca(frame, META, n_components=None)
    if rs.get("metric", "mahalanobis") == "axis_l1":
        scores, normalized = axis_l1_scores(pc_df, n_pcs, profile)
    else:
        scores, _, normalized = core.compute_mahalanobis_distance(
            pc_df, n_pcs, profile.baseline_value,
            profile.resolved_injury_reference_timepoint, profile.resolved_reference_group,
            None, profile.resolved_injury_status_baseline_label,
            profile.resolved_injury_status_injured_label)
        scores = scores.values
    out = frame[META].copy()
    out["CKS"] = np.asarray(scores)
    return out, normalized


# --------------------------------------------------------------- statistics

def per_animal_improvement(scores, injury_ref_tp, last_tp):
    """One number per animal: mean CKS at the final timepoint minus at the
    injury reference. Trials are averaged first so each animal counts once."""
    avg = (scores.groupby(["animal_id", "treatment_group", "timepoint_days"])["CKS"]
                 .mean().reset_index())
    w = avg[avg.timepoint_days.isin([injury_ref_tp, last_tp])]
    p = (w.pivot_table(index=["animal_id", "treatment_group"], columns="timepoint_days",
                       values="CKS").dropna().reset_index())
    p.columns = ["animal_id", "treatment_group", "injured", "final"]
    p["improvement"] = p.final - p.injured
    return avg, p


def per_animal_slope(avg, injury_ref_tp, min_timepoints=3):
    """One number per animal: the OLS slope of CKS against day, fitted over
    every post-injury timepoint the animal has.

    An alternative to `improvement` that uses all timepoints instead of two, so
    it tolerates a noisy endpoint and keeps animals that are missing one. Used
    as the robustness check because it assumes recovery is linear, which holds
    only approximately once the curve plateaus."""
    rec = avg[avg.timepoint_days >= injury_ref_tp]
    rows = []
    for (animal, group), sub_ in rec.groupby(["animal_id", "treatment_group"]):
        if sub_.timepoint_days.nunique() < min_timepoints:
            continue
        r = stats.linregress(sub_.timepoint_days, sub_.CKS)
        rows.append({"animal_id": animal, "treatment_group": group,
                     "n_timepoints": int(sub_.timepoint_days.nunique()),
                     "slope": float(r.slope), "r_squared": float(r.rvalue ** 2)})
    return pd.DataFrame(rows)


def trend_statistic(imp, dose_order, col="improvement"):
    """Spearman correlation between dose level and improvement.

    The primary test: whether more drug gives more recovery, as one test over
    every animal, so there is no multiplicity to correct and no pairwise
    contrast to choose. It is rank-based, so it makes no distributional
    assumptions."""
    x = imp.treatment_group.map(dose_order)
    ok = x.notna()
    rho, p = stats.spearmanr(x[ok].values, imp[col][ok].values)
    return float(rho), float(p)


def pairwise(imp, reference, other, col="improvement"):
    a = imp.loc[imp.treatment_group == reference, col].values
    b = imp.loc[imp.treatment_group == other, col].values
    if len(a) < 2 or len(b) < 2:
        return None
    pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return {"n_reference": len(a), "n_other": len(b),
            "mean_difference": float(b.mean() - a.mean()),
            "cohens_d": float((b.mean() - a.mean()) / pooled) if pooled > 0 else np.nan,
            "p_anova_nominal": float(stats.f_oneway(a, b)[1])}


def group_slopes(avg, injury_ref_tp, reference):
    """Recovery slope per group in CKS units per day, from a mixed-effects
    model with a random intercept per animal. Reported as a slope, not as the
    correlation-like transform earlier versions printed."""
    import statsmodels.formula.api as smf
    d = avg[avg.timepoint_days >= injury_ref_tp]
    groups = sorted(d.treatment_group.unique())
    ref = reference if reference in groups else groups[0]
    if len(groups) < 2:
        return pd.DataFrame()
    m = smf.mixedlm(f"CKS ~ timepoint_days * C(treatment_group, Treatment('{ref}'))",
                    data=d, groups=d.animal_id).fit(reml=False)
    cov, base = m.cov_params(), m.params["timepoint_days"]
    var_b = cov.loc["timepoint_days", "timepoint_days"]
    rows = []
    for g in groups:
        if g == ref:
            slope, se, p = base, np.sqrt(var_b), m.pvalues["timepoint_days"]
        else:
            t = f"timepoint_days:C(treatment_group, Treatment('{ref}'))[T.{g}]"
            if t not in m.params.index:
                continue
            slope = base + m.params[t]
            se = np.sqrt(var_b + cov.loc[t, t] + 2 * cov.loc["timepoint_days", t])
            p = 2 * (1 - stats.t.cdf(abs(slope / se), m.df_resid))
        rows.append({"group": g, "slope_per_day": float(slope), "slope_se": float(se),
                     "slope_p": float(p)})
    return pd.DataFrame(rows)


# -------------------------------------------------------------- calibration

def observed_statistics(scores, cfg, profile, dose_order, reference, injury_ref_tp,
                        last_tp, min_tps):
    """Both summary statistics and their tests, from one set of scores."""
    avg, imp = per_animal_improvement(scores, injury_ref_tp, last_tp)
    slp = per_animal_slope(avg, injury_ref_tp, min_tps)
    out = {}
    for key, d, col in (("improvement", imp, "improvement"), ("slope", slp, "slope")):
        if d.empty:
            continue
        rho, p = trend_statistic(d, dose_order, col) if dose_order else (np.nan, np.nan)
        pw = {g: pairwise(d, reference, g, col)
              for g in sorted(d.treatment_group.unique()) if g != reference}
        out[key] = {"n_animals": int(len(d)),
                    "trend": {"spearman_rho": rho, "p_nominal": p},
                    "pairwise": {k: v for k, v in pw.items() if v}}
    return avg, imp, slp, out


def calibrate(scaled, profile, cfg, dose_order, reference, injury_ref_tp, last_tp,
              min_tps, observed, n_shuffles):
    """Shuffle treatment labels across animals, re-score and re-test each time.

    Scaling and feature selection use no treatment labels, so they are
    computed once and reused; only the metric and the statistics are re-run.
    Both summary statistics are computed from the same shuffle, so their nulls
    are paired and the two results are comparable draw for draw.

    The null rate is the share of shuffles called significant at p < 0.05. Near
    5% means the nominal p-values are calibrated; well above 5% means the
    pipeline produces false positives."""
    feat = [c for c in scaled.columns if c not in META]
    animals = scaled.groupby("animal_id")["treatment_group"].first().sort_index()
    keys = list(observed)
    null = {k: {"rho": [], "p_trend": [],
                "diff": {g: [] for g in observed[k]["pairwise"]}} for k in keys}
    completed = 0

    for i in range(1, n_shuffles + 1):
        rng = np.random.default_rng(2025_0000 + i)
        shuffled = animals.values.copy()
        rng.shuffle(shuffled)
        lab = pd.Series(shuffled, index=animals.index)

        f = scaled.copy()
        f["treatment_group"] = f["animal_id"].map(lab).values
        f["condition"] = f.treatment_group.astype(str) + f.timepoint_days.astype(str)
        try:
            s, _ = cks(f[META + feat], profile, cfg)
            _, _, _, obs = observed_statistics(s, cfg, profile, dose_order, reference,
                                               injury_ref_tp, last_tp, min_tps)
        except Exception as e:
            print(f"    shuffle {i} skipped: {type(e).__name__}: {e}", flush=True)
            continue
        if not all(k in obs for k in keys):
            print(f"    shuffle {i} skipped: a statistic was not computable", flush=True)
            continue
        completed += 1
        for k in keys:
            null[k]["rho"].append(obs[k]["trend"]["spearman_rho"])
            null[k]["p_trend"].append(obs[k]["trend"]["p_nominal"])
            for g in null[k]["diff"]:
                r = obs[k]["pairwise"].get(g)
                null[k]["diff"][g].append(np.nan if r is None else r["mean_difference"])
        if i % 100 == 0:
            print(f"    {i}/{n_shuffles} shuffles", flush=True)

    def p_of(nullvals, obs, two_tailed=True):
        v = np.asarray([x for x in nullvals if not np.isnan(x)])
        if not len(v):
            return float("nan")
        hits = (np.abs(v) >= abs(obs)).sum() if two_tailed else (v >= obs).sum()
        return float((1 + hits) / (1 + len(v)))

    out = {"n_shuffles_requested": n_shuffles, "n_shuffles_completed": completed}
    for k in keys:
        pt = np.asarray(null[k]["p_trend"], dtype=float)
        entry = {"trend": {
            "calibrated_p": p_of(null[k]["rho"], observed[k]["trend"]["spearman_rho"]),
            "null_rate_at_p05": float(np.mean(pt < 0.05)) if pt.size else float("nan")},
            "pairwise": {}}
        for g, vals in null[k]["diff"].items():
            obs_d = observed[k]["pairwise"][g]["mean_difference"]
            entry["pairwise"][g] = {
                "calibrated_p_two_tailed": p_of(vals, obs_d, True),
                "calibrated_p_one_tailed": p_of(vals, obs_d, False),
                "null_mean_difference": float(np.nanmean(vals)),
                "null_sd": float(np.nanstd(vals, ddof=1))}
        out[k] = entry
    return out


def dunnett(d, col, reference, dose_order):
    """One-way ANOVA across all groups, then Dunnett's test of each group against
    the reference. Parametric and exploratory: the calibrated contrasts above are
    the reported result. Seeded because scipy integrates the p-value numerically."""
    groups = {g: x[col].to_numpy() for g, x in d.groupby("treatment_group")}
    others = sorted((g for g in groups if g != reference), key=lambda g: dose_order.get(g, 99))
    f, p = stats.f_oneway(*groups.values())
    res = stats.dunnett(*[groups[g] for g in others], control=groups[reference],
                        rng=0)
    return dict(zip(others, map(float, res.pvalue))), float(f), float(p)


# --------------------------------------------------------------------- main

SPECS = {
    "improvement": dict(col="improvement", short="improvement",
                        label="Improvement, day {irt} \u2192 day {last}  ({name} units)",
                        role="primary / secondary"),
    "slope": dict(col="slope", short="per-animal slope",
                  label="Recovery slope, days {irt}\u2013{last}  ({name} units / day)",
                  role="robustness"),
}


def analyse(X, meta, cols, profile, cfg, label, confirmatory, n_shuffles, out_dir, colors):
    scaled = scale(X, meta, cols, cfg)
    scores, normalized = cks(scaled, profile, cfg)
    irt = profile.resolved_injury_reference_timepoint
    last = int(max(profile.timepoints))
    ref = profile.resolved_reference_group
    dose = cfg.get("analysis", {}).get("dose_order") or {}
    min_tps = cfg.get("transform_select_advanced", {}).get(
        "min_timepoints_per_animal_for_slope", 3)

    avg, imp, slp, observed = observed_statistics(
        scores, cfg, profile, dose, ref, irt, last, min_tps)

    result = {"version": label, "confirmatory": confirmatory, "n_features": len(cols),
              "normalized": bool(normalized), "observed": observed}
    if confirmatory and n_shuffles > 0:
        print(f"  calibrating both statistics against {n_shuffles} label shuffles...")
        result["calibration"] = calibrate(scaled, profile, cfg, dose, ref, irt, last,
                                          min_tps, observed, n_shuffles)

    name = score_name(cfg)
    scores.rename(columns={"CKS": name}).to_csv(
        out_dir / f"{name}_scores_{label}.csv", index=False)
    imp.to_csv(out_dir / f"{name}_improvement_{label}.csv", index=False)
    slp.to_csv(out_dir / f"{name}_slopes_per_animal_{label}.csv", index=False)
    group_slope_tbl = group_slopes(avg, irt, ref)

    if confirmatory:
        cal = result.get("calibration", {})
        shuf = cal.get("n_shuffles_completed", 0)
        rows = []
        for key, spec in SPECS.items():
            d = imp if key == "improvement" else slp
            if d.empty or key not in observed:
                continue
            c = cal.get(key, {})
            pairwise = c.get("pairwise", {})
            fig_spec = {**spec,
                        "key": key,
                        "label": spec["label"].format(irt=irt, last=last, name=name),
                        "rho": observed[key]["trend"]["spearman_rho"],
                        "cal_trend": c.get("trend", {}).get("calibrated_p"),
                        "cal_pairwise": {g: v.get("calibrated_p_two_tailed")
                                         for g, v in pairwise.items()}}
            note = (f"{observed[key]['n_animals']} animals; p values calibrated against "
                    f"{shuf:,} treatment-label permutations "
                    f"with the feature set held fixed ({spec['role']}).")
            figures.effect_figure(d, fig_spec, out_dir, ref, dose, colors, note, name)

            p_dunnett, f, p_anova = dunnett(d, spec["col"], ref, dose)
            note = (f"EXPLORATORY. {len(d)} animals. Panel A: Dunnett's test vs {ref} after "
                    f"one-way ANOVA (F = {f:.2f}, p = {p_anova:.4f}); parametric, not "
                    f"permutation-calibrated. Panel B: unchanged, calibrated against "
                    f"{shuf:,} permutations.")
            figures.effect_figure(d, {**fig_spec, "cal_pairwise": p_dunnett}, out_dir, ref,
                                  dose, colors, note, name,
                                  contrast=", Dunnett", suffix="_dunnett")
            for g, p in p_dunnett.items():
                pw = observed[key]["pairwise"][g]
                rows.append({"statistic": key, "comparison": f"{ref} vs {g}",
                             "mean_difference": pw["mean_difference"], "p_dunnett": p,
                             "p_two_group_anova": pw["p_anova_nominal"],
                             "p_calibrated": pairwise.get(g, {}).get("calibrated_p_two_tailed"),
                             "omnibus_F": f, "omnibus_p": p_anova})
        pd.DataFrame(rows).to_csv(out_dir / f"{name}_dunnett.csv", index=False)

        tc = cal.get("improvement", {}).get("trend", {})
        figures.trajectory_figure(
            avg, group_slope_tbl, out_dir / f"{name}_trajectory.png", colors, irt,
            observed["improvement"]["trend"]["spearman_rho"], tc.get("calibrated_p"),
            shuf, len(cols), ref, name)

    return result, group_slope_tbl, imp, slp


def main(config_path="config.yaml"):
    cfg = yaml.safe_load(open(config_path))
    root = Path(cfg["paths"].get("project_root") or Path(__file__).parent)
    cfg["paths"]["project_root"] = str(root)
    out_dir = root / cfg["paths"].get("output_subdir", "outputs")
    name = score_name(cfg)
    # the extraction cache stays under output_subdir; only a non-default
    # metric's results move to their own folder
    if name != "CKS":
        out_dir = out_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70, "\nSTEP 0  dataset profile\n", "=" * 70, sep="")
    key = pd.read_excel(root / cfg["paths"].get("animal_key", "animal_data_key.xlsx"),
                        dtype={"Animal ID": str, "Trial": str})
    std, profile = core.build_dataset_profile(key, cfg)
    core.print_profile_summary(profile)

    mode = score_mode(std, profile)
    print(f"  mode: {mode}")

    print("=" * 70, "\nSTEP 1  feature extraction\n", "=" * 70, sep="")
    cfg["extraction"]["run_relevance_filtering"] = False     # done explicitly in step 2
    extracted = key_trials(core.run_extraction(cfg, std, profile), std)
    meta = extracted[META].copy()
    X = extracted.drop(columns=META)

    # Older caches can carry extra metadata columns (e.g. timepoint_label) that
    # are not in STANDARD_COLS and would otherwise be treated as features. A
    # tsfresh feature is always numeric, so anything else is metadata.
    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        print(f"  ignoring {len(non_numeric)} non-numeric column(s) that are metadata, "
              f"not features: {non_numeric[:5]}")
        X = X.drop(columns=non_numeric)
    print(f"  {X.shape[1]} features x {X.shape[0]} trials")

    if mode != "cks":
        print("=" * 70, f"\nSTEP 2  Mahalanobis distance ({mode})\n", "=" * 70, sep="")
        distance_only(X, meta, profile, cfg, out_dir, mode)
        return

    print("=" * 70, "\nSTEP 2  injury-relevant features (no treatment labels)\n", "=" * 70, sep="")
    cols_a = injury_relevant_features(X, meta, profile, cfg)

    an = cfg.get("analysis", {})
    dose = an.get("dose_order") or {}
    # dose is ordered, so groups take a light->dark ordinal ramp unless the
    # config names explicit colours
    explicit = cfg.get("visualize_scores", {}).get("group_colors", {}) or {}
    groups = sorted(meta.treatment_group.unique())
    colors = figures.ordinal_colors(groups, dose)
    colors.update(explicit)
    n_shuffles = int(an.get("n_shuffles", 2000))

    irt = profile.resolved_injury_reference_timepoint
    ref = profile.resolved_reference_group
    last = max(profile.timepoints)
    why = ("fewer than two groups" if len(groups) < 2 else
           f"reference group {ref!r} not in the data" if ref not in groups else
           f"no timepoint after day {irt}" if last <= irt else None)
    if why:
        scores, normalized = cks(scale(X, meta, cols_a, cfg), profile, cfg)
        scores.rename(columns={"CKS": name}).to_csv(out_dir / f"{name}_scores.csv", index=False)
        (scores.groupby(["animal_id", "treatment_group", "timepoint_days"])["CKS"].mean()
               .rename(name).reset_index()
               .to_csv(out_dir / f"{name}_by_animal.csv", index=False))
        print(f"\n{name} computed on {len(cols_a)} features; group tests skipped: {why}. "
              f"wrote {out_dir}")
        return

    print("=" * 70, f"\nSTEP 3-5  {name}, confirmatory\n", "=" * 70, sep="")
    res_a, slopes_a, imp_a, peranimal_a = analyse(
        X, meta, cols_a, profile, cfg, "confirmatory", True, n_shuffles, out_dir, colors)

    results = [res_a]
    sheets = {"confirmatory_group_slopes": slopes_a,
              "confirmatory_improvement": imp_a,
              "confirmatory_animal_slopes": peranimal_a}

    json.dump(results, open(out_dir / f"{name}_results.json", "w"), indent=1, default=float)
    rows = []
    for r in results:
        for stat, obs in r["observed"].items():
            cal = r.get("calibration", {}).get(stat, {})
            base = {"version": r["version"], "n_features": r["n_features"],
                    "statistic": stat, "n_animals": obs["n_animals"]}
            rows.append({**base, "comparison": "dose-ordered trend",
                         **obs["trend"], **cal.get("trend", {}),
                         "inference_valid": r["confirmatory"]})
            for comp, v in obs["pairwise"].items():
                rows.append({**base,
                             "comparison": f"{profile.resolved_reference_group} vs {comp}",
                             **v, **cal.get("pairwise", {}).get(comp, {}),
                             "inference_valid": r["confirmatory"]})
    summary = pd.DataFrame(rows)
    sheets["summary"] = summary
    with pd.ExcelWriter(out_dir / f"{name}_results.xlsx", engine="openpyxl") as xl:
        for sheet, df in sheets.items():
            df.to_excel(xl, sheet_name=sheet[:31], index=False)

    print("\n" + "=" * 70)
    print(summary.to_string(index=False))
    print(f"\nwrote {out_dir}")

    print("=" * 70, "\nSTEP 6  feature-level treatment profile (descriptive, separate "
          "from CKS)\n", "=" * 70, sep="")
    fp_dir = out_dir / "feature_profile"
    fp_dir.mkdir(exist_ok=True)
    table, by_param, others, n = feature_profile.treatment_profile(
        scale(X, meta, cols_a, cfg), profile, dose)
    table.to_csv(fp_dir / "feature_profile.csv", index=False)
    by_param.to_csv(fp_dir / "feature_profile_by_parameter.csv", index=False)
    figures.feature_profile_figure(
        table, others, ref, colors, n, fp_dir / "feature_profile.png",
        cfg.get("feature_profile", {}).get("top_n", 20), irt, last)
    print(f"  {len(table)} injury-affected features; wrote {fp_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
