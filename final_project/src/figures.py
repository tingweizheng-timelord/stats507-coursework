"""

Step 6: figures for the report (vector PDF for the paper, PNG previews in results/).

  python -m src.figures

Both figures share one style: a Times-like serif font (STIX) at the size of the IEEE caption text,
one colour and marker per label source that stays the same across figures (colour-blind-safe
Okabe-Ito hues), panel titles in the same position and weight, faint rules between aspects, light
vertical grid lines, and a horizontal line for every 95% interval.

"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ASPECTS, FIG, OUT, PARKS

RULE, BART, CORR, CONF, REF = "#D55E00", "#0072B2", "#009E73", "#CC79A7", "#333333"
INK, AXIS, GRID, SEP = "#222222", "#555555", "#E6E6E6", "#F0F0F0"
LABEL = {"wait": "Waiting", "price": "Prices", "food": "Food", "staff": "Staff", "crowd": "Crowding",
         "closure": "Closures"}
TITLE = dict(fontsize=8.5, weight="bold", color=INK)

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
    "legend.fontsize": 7.5, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": AXIS,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "errorbar.capsize": 0, "lines.linewidth": 1.0, "legend.frameon": False, "legend.handletextpad": 0.3,
    "legend.columnspacing": 1.2, "legend.borderaxespad": 0.0, "legend.handlelength": 1.5,
    "axes.unicode_minus": True,
})
MARKER = dict(ms=4.6, mec="white", mew=0.5, elinewidth=1.0, zorder=3)


def _style(ax, rows=None):
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=3)
    if rows:
        for k in range(1, rows):
            ax.axhline(k - 0.5, color=SEP, lw=0.6, zorder=0)
        ax.set_ylim(rows - 0.5, -0.5)


def _point(ax, x, y, lo, hi, color, marker, label=None, hollow=False):
    xerr = None if lo is None else [np.asarray(x) - np.asarray(lo), np.asarray(hi) - np.asarray(x)]
    style = dict(MARKER, color=color, fmt=marker)
    if hollow:
        style.update(mfc="white", mec=color, mew=1.0)
    return ax.errorbar(x, y, xerr=xerr, label=label, **style)


def _zero(ax, x=0.0, **kw):
    ax.axvline(x, color=kw.pop("color", AXIS), lw=kw.pop("lw", 0.6), zorder=1, **kw)


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_parks():
    prev = pd.read_csv(OUT / "prevalence.csv")
    sens = pd.read_csv(OUT / "sensitivity.csv")
    rule_scn = [s for s in sens.scenario.unique() if s.startswith("rules_") and not s.startswith("rules_strict")][0]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 2.9), sharey=True, gridspec_kw={"hspace": 0.62, "wspace": 0.09})
    fig.subplots_adjust(left=0.085, right=0.99, top=0.85, bottom=0.115)
    y = np.arange(len(ASPECTS))
    bot = sens[sens.scenario.isin([rule_scn, "bart_main"])]
    lo_b = np.floor((bot.ci_low.min() - 0.05) * 4) / 4
    hi_b = max(0.4, bot.ci_high.max() + 0.08)
    handles = {}
    for j, park in enumerate(PARKS):
        g = prev[prev.park.eq(park)].set_index("aspect").reindex(ASPECTS)
        ax = axes[0, j]
        handles["rule"] = _point(ax, g.rules_naive * 100, y - 0.24, None, None, RULE, "s")
        handles["bart"] = _point(ax, g.bart_naive * 100, y, None, None, BART, "o")
        handles["corr"] = _point(ax, g.ppi * 100, y + 0.24, g.ppi_low.clip(lower=0) * 100, g.ppi_high * 100,
                                 CORR, "^")
        ax.set_xlim(-2, 70)
        ax.set_xticks(range(0, 71, 10))
        ax.set_title(park, pad=3)
        if j == 1:
            ax.set_xlabel("Reviews with the complaint (%)", labelpad=2)
        _style(ax, len(ASPECTS))
        s = sens[sens.park.eq(park)]
        ax = axes[1, j]
        for scen, color, marker, off in [(rule_scn, RULE, "s", -0.17), ("bart_main", BART, "o", 0.17)]:
            h = s[s.scenario.eq(scen)].set_index("aspect").reindex(ASPECTS)
            _point(ax, h.estimate, y + off, h.ci_low, h.ci_high, color, marker)
        _zero(ax)
        ax.set_xlim(lo_b, hi_b)
        ax.set_xticks(np.arange(np.ceil(lo_b * 2) / 2, hi_b, 0.5))
        if j == 1:
            ax.set_xlabel("Rating difference in stars", labelpad=2)
        _style(ax, len(ASPECTS))
    for row in axes:
        row[0].set_yticks(y, [LABEL[a] for a in ASPECTS])
    top, mid = axes[0, 0].get_position().y1, axes[1, 0].get_position().y1
    fig.text(0.0, top + 0.075, "(a) Share of reviews with each complaint", va="bottom", **TITLE)
    fig.text(0.0, mid + 0.025, "(b) Within-park rating difference", va="bottom", **TITLE)
    fig.legend([handles["rule"], handles["bart"], handles["corr"]], ["Keyword rule", "BART, sample", "BART, corrected"],
               ncol=3, loc="lower right", bbox_to_anchor=(0.99, top + 0.071))
    _save(fig, "fig_parks")


def fig_propagation():
    p = pd.read_csv(OUT / "propagation.csv")
    spec = [("reference", "labels_test", REF, "X", False, "Reference labels, test set"),
            ("bart", "predicted_test", BART, "o", True, "BART, test set"),
            ("bart", "naive_corpus", BART, "o", False, "BART, sample"),
            ("bart", "confident_0.2", CONF, "D", False, "BART, high confidence"),
            ("bart", "ppi_corrected", CORR, "^", False, "BART, corrected")]
    y = np.arange(len(ASPECTS))
    fig, (ax, sx) = plt.subplots(2, 1, figsize=(3.5, 3.15), gridspec_kw={"height_ratios": [4.0, 1.0],
                                                                         "hspace": 0.8})
    fig.subplots_adjust(left=0.19, right=0.985, top=0.80, bottom=0.095)
    handles, labels = [], []
    for (clf, est, color, marker, hollow, label), off in zip(spec, np.linspace(-0.32, 0.32, len(spec))):
        g = p[p.classifier.eq(clf) & p.estimator.eq(est)].set_index("aspect").reindex(ASPECTS)
        handles.append(_point(ax, g.estimate, y + off, g.ci_low, g.ci_high, color, marker, None, hollow))
        labels.append(label)
    _zero(ax)
    ax.set_yticks(y, [LABEL[a] for a in ASPECTS])
    ax.set_xlim(-1.85, 0.75)
    ax.set_xlabel("Pooled rating difference in stars", labelpad=2)
    _style(ax, len(ASPECTS))
    fig.text(0.0, 0.995, "(a) Pooled coefficients by label source", va="top", **TITLE)
    fig.legend(handles, labels, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 0.952), columnspacing=0.9)

    sim = json.loads((OUT / "diagnostics" / "ppi_simulation.json").read_text())
    reps = pd.read_csv(OUT / "diagnostics" / "ppi_simulation_reps.csv")
    rng = np.random.default_rng(1)
    for k, (col, color, marker, key) in enumerate([("uncorrected", BART, "o", "naive"),
                                                   ("corrected", CORR, "^", "ppi")]):
        vals = reps[col].to_numpy()
        sx.scatter(vals, k + rng.uniform(-0.2, 0.2, len(vals)), s=2.2, color=color, alpha=0.28, lw=0, zorder=2)
        lo, hi = sim[f"{key}_central95"]
        _point(sx, [sim[f"{key}_mean"]], [k], [lo], [hi], color, marker)
    _zero(sx, sim["true_slope"], color=REF, ls=(0, (3, 2)), lw=0.8)
    sx.set_yticks([0, 1], ["Uncorrected", "Corrected"])
    lo_x = np.floor((reps[["uncorrected", "corrected"]].min().min() - 0.03) * 10) / 10
    hi_x = np.ceil((reps[["uncorrected", "corrected"]].max().max() + 0.03) * 10) / 10
    sx.set_xlim(lo_x, hi_x)
    sx.set_xticks(np.arange(np.ceil(lo_x * 5) / 5, hi_x + 1e-9, 0.2))
    sx.set_xlabel("Estimated slope, true value $-1$", labelpad=2)
    _style(sx, 2)
    fig.text(0.0, sx.get_position().y1 + 0.03, "(b) Simulation with a known slope", va="bottom", **TITLE)
    _save(fig, "fig_propagation")


def main():
    for old in ["fig_test_f1.pdf"]:
        (FIG / old).unlink(missing_ok=True)
    (OUT / "fig_test_f1.png").unlink(missing_ok=True)
    fig_parks()
    fig_propagation()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
