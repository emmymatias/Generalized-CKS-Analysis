# Feature-level treatment profile, run as its own step after CKS. Uses treatment
# labels, so it is descriptive and never feeds the CKS score or its tests.
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import cks_core as core

META = core.STANDARD_COLS


def treatment_profile(scaled, profile, dose_order):
    """For each injury-affected feature, how much of the injury change each group
    reversed between the injury reference and the last timepoint, compared with
    the reference group. Positive = moved back toward baseline more than the
    reference group; negative = less, or further away."""
    feat = [c for c in scaled.columns if c not in META]
    base, irt = profile.baseline_value, profile.resolved_injury_reference_timepoint
    last, ref = max(profile.timepoints), profile.resolved_reference_group

    avg = scaled.groupby(["animal_id", "treatment_group", "timepoint_days"])[feat].mean()
    at = lambda t: avg.xs(t, level="timepoint_days")
    injured = at(irt)

    # injury change with all groups pooled, so no treatment label affects it
    change = (injured - at(base)).dropna()
    shift = change.mean()
    injury_d = shift / change.std(ddof=1)

    # share of the pooled injury change each animal reversed; 1 = back at baseline
    reversed_ = ((at(last) - injured) / -shift).dropna()
    group = reversed_.index.get_level_values("treatment_group")

    table = pd.DataFrame({
        "feature": feat,
        "gait_parameter": [f.split("__")[0] for f in feat],
        "injury_direction": np.where(shift.values > 0, "increased", "decreased"),
        "injury_effect_d": injury_d.abs().values,
        f"{ref}_fraction_reversed": reversed_[group == ref].mean().values,
    })
    others = sorted((g for g in set(group) if g != ref), key=lambda g: dose_order.get(g, 99))
    a = reversed_[group == ref]
    for g in others:
        b = reversed_[group == g]
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        p = stats.ttest_ind(b, a, equal_var=False).pvalue
        table[f"{g}_fraction_reversed"] = b.mean().values
        table[f"{g}_vs_{ref}"] = (b.mean() - a.mean()).values
        table[f"{g}_d"] = ((b.mean() - a.mean()) / sd).values
        table[f"{g}_p"] = p
        table[f"{g}_q"] = stats.false_discovery_control(p)

    table = table.sort_values("injury_effect_d", ascending=False).reset_index(drop=True)
    table.insert(0, "injury_rank", np.arange(1, len(table) + 1))

    by_param = (table.groupby("gait_parameter")
                     .agg(n_features=("feature", "size"),
                          mean_injury_effect_d=("injury_effect_d", "mean"),
                          **{f"mean_{g}_d": (f"{g}_d", "mean") for g in others})
                     .sort_values("mean_injury_effect_d", ascending=False)
                     .reset_index())
    n = {g: int((group == g).sum()) for g in [ref] + others}
    return table, by_param, others, n
