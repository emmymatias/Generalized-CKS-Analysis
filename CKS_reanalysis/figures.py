"""Every figure the CKS analysis produces.

The effects figure pairs two panels on one per-animal statistic:

  A  pairwise  values by group with the reference contrasts bracketed
  B  trend     the same values as ranks against dose -- what Spearman computes

The pipeline draws it twice for each statistic: once with permutation-calibrated
contrasts, and once with Dunnett's test in panel A.

The trajectory figure shows the time course in two panels, because the absolute
curve and the tested quantity can look contradictory: a group hit harder at the
injury reference can recover more and still sit lowest on the curve. Panel A is
the absolute score; panel B is change from each animal's own injury-reference
value, which is what every test uses.

Dose is an ordered factor, so groups take a single-hue light->dark ordinal ramp
rather than categorical hues, so colour shows the dose order. A lightness
ramp also stays separable under colour-vision deficiency -- matplotlib's default
blue/orange/green does not (orange vs green differ by dE 0.7 under protanopia,
so a protanope cannot tell them apart).
"""
from __future__ import annotations

import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# chart chrome
SURFACE, INK, INK2, MUTED, GRID, AXIS = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")
# ordinal ramp: light = lowest dose. Validated monotone in lightness.
ORDINAL_RAMP = ["#86b6ef", "#3987e5", "#184f95"]


def ordinal_colors(groups, dose_order):
    """Assign the ramp in dose order; fall back to evenly spaced steps if the
    study has more levels than the three-step ramp covers."""
    ordered = sorted(groups, key=lambda g: dose_order.get(g, 99))
    n = len(ordered)
    if n <= len(ORDINAL_RAMP):
        picks = ORDINAL_RAMP[:n] if n > 1 else ORDINAL_RAMP[-1:]
    else:
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", ORDINAL_RAMP)
        picks = [matplotlib.colors.to_hex(cmap(i / (n - 1))) for i in range(n)]
    return dict(zip(ordered, picks))


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


def _jitter(n, width, seed):
    return np.random.default_rng(seed).uniform(-width, width, n)


def _save(fig, path, note):
    if note:
        fig.text(0.5, 0.005, note, ha="center", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=[0, 0.04 if note else 0, 1, 1])
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"    wrote {path.name}")


def cohens_d(a, b):
    """Unweighted average of the two variances -- the convention the rest of
    the pipeline reports, so the figures agree with the tables."""
    sp = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return float((b.mean() - a.mean()) / sp) if sp > 0 else np.nan


# ------------------------------------------------------------------- panels

def panel_pairwise(ax, d, col, label, reference, dose_order, cal, colors, title=""):
    order = sorted(d.treatment_group.unique(), key=lambda g: dose_order.get(g, 99))
    vals = d[col]
    fmt = "{:.2f}" if vals.abs().max() < 10 else "{:.1f}"

    for i, grp in enumerate(order):
        v = d.loc[d.treatment_group == grp, col].to_numpy()
        ax.scatter(i + _jitter(len(v), 0.11, 7 + i), v, s=46, color=colors[grp],
                   edgecolor=SURFACE, linewidth=1.4, zorder=3, alpha=0.95)
        m = v.mean()
        ci = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        ax.errorbar(i, m, yerr=ci, color=INK, lw=2, capsize=7, capthick=2, zorder=4)
        ax.plot([i - 0.2, i + 0.2], [m, m], color=INK, lw=2.4, zorder=5)
        ax.annotate(fmt.format(m), (i + 0.25, m), color=INK2, fontsize=9,
                    va="center", fontweight="bold")

    ax.axhline(0, color=AXIS, lw=1, ls=":", zorder=1)
    lo, hi = min(0, vals.min()), vals.max()
    span = hi - lo or 1.0
    others = [g for g in order if g != reference]
    for k, grp in enumerate(others):
        j, y = order.index(grp), hi + span * (0.14 + 0.16 * k)
        a = d.loc[d.treatment_group == reference, col].to_numpy()
        b = d.loc[d.treatment_group == grp, col].to_numpy()
        i0 = order.index(reference)
        ax.plot([i0, i0, j, j], [y - span * 0.03, y, y, y - span * 0.03],
                color=MUTED, lw=1.1, zorder=2)
        p = cal.get(grp)
        ptxt = (f"p = {p:.4f} {'*' if p < 0.05 else 'n.s.'}" if p is not None
                else "p not calibrated")
        ax.annotate(f"{ptxt}   d = {cohens_d(a, b):.2f}",
                    ((i0 + j) / 2, y + span * 0.015), ha="center",
                    color=INK2, fontsize=9)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{g}\n(n = {(d.treatment_group == g).sum()})" for g in order])
    ax.set_ylabel(label, color=INK2, fontsize=10)
    ax.set_title(title or f"{reference} contrasts", color=INK, fontsize=11,
                 fontweight="bold", loc="left", pad=12)
    ax.set_ylim(lo - span * 0.1, hi + span * (0.32 + 0.16 * len(others)))


def panel_trend(ax, d, col, short, dose_order, rho, cal_p, colors, title=""):
    order = sorted(d.treatment_group.unique(), key=lambda g: dose_order.get(g, 99))
    d = d.copy()
    d["_rank"] = stats.rankdata(d[col])
    n = len(d)

    for i, grp in enumerate(order):
        v = d.loc[d.treatment_group == grp, "_rank"].to_numpy()
        ax.scatter(i + _jitter(len(v), 0.11, 21 + i), v, s=46, color=colors[grp],
                   edgecolor=SURFACE, linewidth=1.4, zorder=3, alpha=0.95)

    means = [d.loc[d.treatment_group == g, "_rank"].mean() for g in order]
    ax.plot(range(len(order)), means, color=INK, lw=2, marker="o", ms=9,
            markerfacecolor=SURFACE, markeredgewidth=2, zorder=5)
    # the first label drops below the rising line; a surface plate keeps each
    # readable where it crosses the scatter
    for i, m in enumerate(means):
        ha, dx, dy = ("left", 14, -22) if i == 0 else (
            ("right", -14, 16) if i == len(means) - 1 else ("center", 0, 16))
        ax.annotate(f"mean rank {m:.1f}", (i, m), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, color=INK2, fontsize=9,
                    fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=SURFACE,
                              edgecolor="none", alpha=0.92))

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{g}\ndose {dose_order.get(g, '?')}" for g in order])
    ax.set_ylabel(f"Rank of {short}  (1 = worst, {n} = best)", color=INK2, fontsize=10)
    ax.set_title(title or "Dose-ordered trend", color=INK, fontsize=11,
                 fontweight="bold", loc="left", pad=12)
    ax.set_ylim(0, n * 1.22)
    ptxt = f"calibrated p = {cal_p:.4f}" if cal_p is not None else "p not calibrated"
    ax.annotate(f"Spearman ρ = {rho:.3f}    {ptxt}", (0.5, 0.965),
                xycoords="axes fraction", ha="center", color=INK,
                fontsize=10, fontweight="bold")


def _summarise(d, col):
    return (d.groupby(["treatment_group", "timepoint_days"])[col]
             .agg(["mean", "sem", "count"]).reset_index())


def trajectory_figure(avg, slopes, path, colors, irt, rho, cal_p, n_shuffles, n_features,
                      reference, name="CKS"):
    """Panel A: group mean +- SEM of the score over time. Panel B: each animal's
    change from its own day-`irt` value, with the mixed-model group rates dashed.
    `avg` is one row per animal x timepoint; `slopes` is group_slopes() output."""
    order = list(colors)
    last = float(avg.timepoint_days.max())
    slopes = slopes.set_index("group") if not slopes.empty else slopes
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.0, 5.6), facecolor=SURFACE)

    g = _summarise(avg, "CKS")
    for y in (0, 100):
        a.axhline(y, color=AXIS, lw=1, ls=":", zorder=1)
    a.axvline(irt, color=AXIS, lw=1, ls=":", zorder=1)
    a.annotate("baseline mean = 100", (last, 100), color=MUTED, fontsize=8.5,
               ha="right", va="bottom", xytext=(0, 4), textcoords="offset points")
    lo = float((g["mean"] - g["sem"]).min())
    a.set_ylim(bottom=lo - 16)
    a.annotate(f"{reference} day-{irt} mean = 0", (irt + 0.8, lo - 12), color=MUTED,
               fontsize=8.5, ha="left", va="center")
    for grp in order:
        s = g[g.treatment_group == grp].sort_values("timepoint_days")
        a.errorbar(s.timepoint_days, s["mean"], yerr=s["sem"], color=colors[grp],
                   lw=2.2, marker="o", ms=6, capsize=4, capthick=1.6,
                   markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3,
                   label=f"{grp} (n = {int(s['count'].max())})")
    a.set_xticks(sorted(avg.timepoint_days.unique()))
    a.set_ylabel(f"{name}  ({reference} day {irt} = 0, baseline = 100)", color=INK2,
                 fontsize=10)
    a.set_title(f"A   Recovery trajectory \u2014 absolute {name}", color=INK, fontsize=11,
                fontweight="bold", loc="left", pad=12)
    a.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")

    # change from each animal's own reference value; animals without one drop out
    ref = avg[avg.timepoint_days == irt].set_index("animal_id")["CKS"].rename("anchor")
    chg = avg[avg.timepoint_days >= irt].join(ref, on="animal_id").dropna(subset=["anchor"])
    chg = chg.assign(change=chg.CKS - chg.anchor)
    g = _summarise(chg, "change")
    days = np.array(sorted(chg.timepoint_days.unique()), dtype=float)
    b.axhline(0, color=AXIS, lw=1, ls=":", zorder=1)
    for grp in order:
        s = g[g.treatment_group == grp].sort_values("timepoint_days")
        b.errorbar(s.timepoint_days, s["mean"], yerr=s["sem"], color=colors[grp],
                   lw=2.2, marker="o", ms=6, capsize=4, capthick=1.6,
                   markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
        rate = ""
        if grp in slopes.index:
            # a linear summary of a curve that jumps then plateaus: drawn through
            # the group's mean change at its mean day, where least squares puts it
            r = float(slopes.loc[grp, "slope_per_day"])
            x = chg.loc[chg.treatment_group == grp]
            b.plot(days, x.change.mean() + r * (days - x.timepoint_days.mean()),
                   color=colors[grp], lw=1.2, ls="--", alpha=0.75, zorder=2)
            rate = f"   ({r:.2f}/day)"
        end = s.iloc[-1]
        b.annotate(f"{grp}   {end['mean']:.1f}{rate}   n = {int(end['count'])}",
                   (end.timepoint_days + 0.8, end["mean"]), color=colors[grp],
                   fontsize=9, fontweight="bold", va="center", zorder=6,
                   bbox=dict(boxstyle="round,pad=0.2", facecolor=SURFACE,
                             edgecolor="none", alpha=0.9))
    b.set_xticks(days)
    b.set_xlim(irt - 1.5, days.max() + 17)
    b.set_ylabel(f"Change in {name} from day {irt}", color=INK2, fontsize=10)
    b.set_title(f"B   Change from day {irt} \u2014 what the tests use", color=INK,
                fontsize=11, fontweight="bold", loc="left", pad=12)
    ptxt = f"calibrated p = {cal_p:.4f}" if cal_p is not None else "p not calibrated"
    # lower right stays clear of the rising curves
    b.annotate(f"dose-ordered trend  \u03c1 = {rho:.3f}\n{ptxt}", (0.97, 0.05),
               xycoords="axes fraction", ha="right", va="bottom", color=INK, fontsize=10,
               fontweight="bold")

    for ax in (a, b):
        _style(ax)
        ax.set_xlabel("Days post-injury", color=INK2, fontsize=10)
    note = (f"{n_features} injury-relevant features, no treatment-based selection. Error "
            f"bars are SEM. B keeps animals with a day-{irt} score; dashed lines are "
            f"mixed-model group rates over days {irt}\u2013{last:g}. Trend p calibrated "
            f"against {n_shuffles:,} treatment-label permutations with the feature set "
            f"held fixed.")
    _save(fig, path, note)


# -------------------------------------------------------------- orchestrator

def effect_figure(d, spec, out_dir, reference, dose_order, colors, note, name="CKS",
                  contrast="", suffix=""):
    """Panels A and B for one statistic. `contrast` names the panel A test in
    its title and `suffix` keeps that version's file apart."""
    col, short, label, key = spec["col"], spec["short"], spec["label"], spec["key"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), facecolor=SURFACE)
    panel_pairwise(axes[0], d, col, label, reference, dose_order, spec["cal_pairwise"], colors,
                   f"A   {reference} contrasts{contrast} \u2014 {short}")
    panel_trend(axes[1], d, col, short, dose_order, spec["rho"], spec["cal_trend"], colors,
                f"B   Dose-ordered trend \u2014 {short}")
    for ax in axes:
        _style(ax)
    _save(fig, out_dir / f"{name}_effects_{key}{suffix}.png", note)


def feature_profile_figure(table, others, reference, colors, n, path, top_n, irt, last):
    """Top features by injury effect: how strongly the injury changed each one,
    and how each dose's recovery compared with the reference group."""
    t = table.head(top_n).iloc[::-1].reset_index(drop=True)
    y = np.arange(len(t))
    calc = t.feature.str.split("__").str[1:].str.join(" ")
    ell, up, down = "…", "↑", "↓"
    labels = [f"{p}  ·  {c[:34]}{ell if len(c) > 34 else ''}  "
              f"{up if d == 'increased' else down}"
              for p, c, d in zip(t.gait_parameter, calc, t.injury_direction)]

    fig, (a, b) = plt.subplots(1, 2, figsize=(13.0, 0.34 * len(t) + 2.2), sharey=True,
                               gridspec_kw={"width_ratios": [1, 2.2]}, facecolor=SURFACE)
    a.barh(y, t.injury_effect_d, height=0.6, color=MUTED, zorder=3)
    a.set_yticks(y)
    a.set_yticklabels(labels, fontsize=8.5, color=INK2)
    a.set_xlabel(f"Injury effect |d|, day 0 → {irt:g}", color=INK2, fontsize=10)
    a.set_title("A   Injury effect", color=INK, fontsize=11,
                fontweight="bold", loc="left", pad=30)

    b.axvline(0, color=AXIS, lw=1.2, zorder=1)
    k = len(others)
    for j, g in enumerate(others):
        off = (j - (k - 1) / 2) * 0.22
        sig = t[f"{g}_q"] < 0.05
        b.scatter(t[f"{g}_d"], y + off, s=46, color=colors[g], edgecolor=SURFACE,
                  linewidth=1.2, zorder=3, label=f"{g} (n = {n[g]})")
        b.scatter(t.loc[~sig, f"{g}_d"], (y + off)[~sig.values], s=46, color=SURFACE,
                  edgecolor=colors[g], linewidth=1.6, zorder=4)
    lim = max(1.0, float(np.nanmax(np.abs(t[[f"{g}_d" for g in others]].values))) * 1.1)
    b.set_xlim(-lim, lim)
    b.set_xlabel(f"Recovery vs {reference} (n = {n[reference]}), Cohen's d   "
                 f"← worse  |  reversed more →", color=INK2, fontsize=10)
    b.set_title(f"B   Recovery vs {reference}, day {irt:g} → {last:g}",
                color=INK, fontsize=11, fontweight="bold", loc="left", pad=30)
    b.scatter([], [], s=46, color=SURFACE, edgecolor=MUTED, linewidth=1.6,
              label="hollow: FDR q ≥ 0.05")
    b.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower left",
             bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2, handletextpad=0.3)

    for ax in (a, b):
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    a.set_ylim(-0.7, len(t) - 0.3)
    note = (f"Descriptive; uses treatment labels and is not part of CKS. Top {len(t)} of "
            f"{len(table)} injury-relevant features by injury effect (↑/↓ = direction "
            f"of the injury change). Positive d = the dose moved the feature back toward "
            f"baseline more than {reference}. q = Benjamini-Hochberg FDR across all "
            f"{len(table)} features, per dose.")
    _save(fig, path, textwrap.fill(note, 190))
