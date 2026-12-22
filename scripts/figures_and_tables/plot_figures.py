"""Render the nine revised figures from the P0–P1 result tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SUP, FIG, AUD = (ROOT / d for d in ("Supplementary", "Figures", "QA"))
WORK = AUD / "_work"
WORK.mkdir(exist_ok=True)

D = ["100", "250", "500", "1000", "3000", "5000", "10000", "Full"]
DL = ["100", "250", "500", "1k", "3k", "5k", "10k", "Full"]
COL = {
    "R1": "#1F6F9F",
    "R2": "#B84F2C",
    "R2_tieR1": "#288776",
    "R1_light": "#DCEBF3",
    "R2_light": "#F7E3DA",
    "main": "#1F6F9F",
    "south": "#B84F2C",
    "c50": "#243447",
    "c30": "#2A9D8F",
    "ink": "#1F2933",
    "muted": "#52606D",
    "grid": "#ECEFF2",
    "zero": "#7B8794",
}
P = [("R1", 50, "o", "-"), ("R2", 50, "s", "-"), ("R1", 30, "o", "--"), ("R2", 30, "s", "--")]
PRIMARY = ("R1", "R2")
MARKER = {"R1": "o", "R2": "s", "R2_tieR1": "^"}
LOW = D[:5]
S3 = "FigureS3_South_China_density_curves"
S4 = "FigureS4_MAF_panel_and_tiebreak_sensitivity"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8.3,
    "axes.labelcolor": COL["ink"],
    "axes.edgecolor": "#3E4C59",
    "axes.linewidth": 0.72,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "xtick.color": COL["ink"],
    "ytick.color": COL["ink"],
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.68,
    "ytick.major.width": 0.68,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "legend.handlelength": 2.8,
})


def read(prefix):
    return pd.read_csv(
        next(SUP.glob(f"{prefix}_*.tsv*")),
        sep="\t",
        dtype={"density": str, "band": str, "fold": str},
        low_memory=False,
    )


def style_ax(ax, letter, ylabel=None, grid=True):
    """Set the panel letter, units and subtle reference grid."""
    ax.set_title(letter, loc="left", pad=6, fontsize=11, fontweight="bold", color=COL["ink"])
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis="y", color=COL["grid"], lw=0.65)
    else:
        ax.grid(False)


def grid(rows=2, cols=2, height=6.15, width=7.15):
    return plt.subplots(rows, cols, figsize=(width, height), layout="constrained")


def finish(fig, folder, name, tables):
    pdf = folder / f"{name}.pdf"
    fig.savefig(pdf, metadata={"Creator": "plot_figures.py", "CreationDate": None})
    tmp = WORK / f"{name}_raw.tiff"
    fig.savefig(tmp, dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    with Image.open(tmp) as obj:
        rgb = obj.convert("RGB")
        rgb.save(folder / f"{name}.tiff", dpi=(600, 600), compression="tiff_lzw")
        rgb.save(folder / f"{name}.png", dpi=(600, 600), optimize=True)
    tmp.unlink()
    plt.close(fig)

    rows = [table.assign(source_panel=key) for key, table in tables.items()]
    spread = pd.concat(rows, ignore_index=True, sort=False)
    spread = spread[["source_panel"] + [c for c in spread if c != "source_panel"]]
    spread.to_csv(folder / f"{name}_source.tsv", sep="\t", index=False, na_rep="NA", float_format="%.12g")
    print(f"{name}  {len(spread)} source rows", flush=True)


def strategy_handles(styles=P):
    return [
        Line2D(
            [0], [0], color=COL[s], marker=m, linestyle=ls, lw=1.4, ms=4.5,
            markerfacecolor=COL[s] if p == 50 else "white",
            markeredgecolor="white" if p == 50 else COL[s],
            markeredgewidth=0.75 if p == 50 else 1.0,
            label=f"{s} ({p}%)",
        )
        for s, p, m, ls in styles
    ]


def line_styles(strategies):
    return [(strategy, p, MARKER[strategy], ls) for p, ls in [(50, "-"), (30, "--")] for strategy in strategies]


def styled_line(ax, x, y, strategy, retention, marker, ls):
    color = COL[strategy]
    return ax.plot(x, y, marker=marker, ms=3.5, color=color, ls=ls, lw=1.35,
                   markerfacecolor=color if retention == 50 else "white",
                   markeredgecolor="white" if retention == 50 else color,
                   markeredgewidth=0.6 if retention == 50 else 0.9)[0]


def curve(ax, data, metric, scale=1, zero=None):
    x = np.arange(len(D))
    for s, p, mark, ls in P:
        t = data.query("metric == @metric and strategy == @s and retention_pct == @p").set_index("density").reindex(D)
        ax.fill_between(x, scale * t.ci_low, scale * t.ci_high, color=COL[s], alpha=0.11, lw=0)
        ax.plot(
            x, scale * t.estimate, marker=mark, ms=4.0, ls=ls, color=COL[s], lw=1.45,
            markerfacecolor=COL[s] if p == 50 else "white",
            markeredgecolor="white" if p == 50 else COL[s],
            markeredgewidth=0.6 if p == 50 else 0.9,
            zorder=3,
        )
    if zero is not None:
        ax.axhline(zero, color=COL["zero"], lw=0.75, linestyle=":", zorder=1)
    ax.set_xticks(x, DL)
    ax.set_xlabel("Design SNPs")


def distribution_panel(ax, pop, summary, metric, scale, rng, zero=None):
    for i, (s, p, m, _) in enumerate(P):
        row = summary.query("metric == @metric and strategy == @s and retention_pct == @p").iloc[0]
        y = scale * pop.query("strategy == @s and retention_pct == @p")[metric].to_numpy()

        # Subtle narrow boxplot on left half
        ax.boxplot(
            [y], positions=[i - 0.14], widths=0.22, patch_artist=True,
            showfliers=False, manage_ticks=False, zorder=1,
            boxprops=dict(facecolor=COL[f"{s}_light"], edgecolor=COL[s], linewidth=0.7, alpha=0.75),
            whiskerprops=dict(color=COL[s], linewidth=0.7, alpha=0.75),
            capprops=dict(color=COL[s], linewidth=0.7, alpha=0.75),
            medianprops=dict(color=COL[s], linewidth=1.1),
        )

        # Jittered population points over boxplot
        xj = (i - 0.14) + rng.uniform(-0.075, 0.075, size=len(y))
        ax.scatter(
            xj, y, s=13, color=COL[s], alpha=0.45, marker=m,
            edgecolors="none", zorder=2,
        )

        # Crisp offset mean + 95% bootstrap CI on right half
        ax.errorbar(
            i + 0.15, scale * row.estimate,
            yerr=[[scale * (row.estimate - row.ci_low)], [scale * (row.ci_high - row.estimate)]],
            fmt=m, ms=5.5, color=COL[s],
            markerfacecolor=COL[s] if p == 50 else "white",
            markeredgecolor="white" if p == 50 else COL[s],
            markeredgewidth=0.9 if p == 50 else 1.2,
            ecolor=COL[s], elinewidth=1.35, capsize=2.8, capthick=1.1, zorder=4,
        )

    if zero is not None:
        ax.axhline(zero, color=COL["zero"], lw=0.75, linestyle=":", zorder=0)
    ax.set_xlim(-0.55, 3.55)
    ax.set_xticks(range(4), ["R1\n50%", "R2\n50%", "R1\n30%", "R2\n30%"])


def figure1(qc, core):
    """Three-tier full-width asymmetric layout (A: horizontal workflow, B: 32 pops, C: 3x18 folds)."""
    counts = qc.query("row_type != 'evaluation'").copy()
    populations = (
        core.query("scenario == 'primary' and density == 'Full' and retention_pct == 50 and strategy == 'R1'")
        [["cohort", "population", "eligible_animals"]]
        .sort_values(["cohort", "eligible_animals", "population"])
    )
    full = pd.read_csv(AUD / "Frozen_Full_design_blocks.tsv", sep="\t")
    main_folds = full.query("cohort == '30tk6'").sort_values("fold")

    fig = plt.figure(figsize=(7.15, 6.60), layout="constrained")
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.52, 1.14, 0.68], hspace=0.12)

    # --- Panel A: Horizontal Left-to-Right Study Workflow ---
    axA = fig.add_subplot(gs[0])
    style_ax(axA, "A", grid=False)
    axA.axis("off")
    axA.set_xlim(0, 1)
    axA.set_ylim(0, 1)

    c_main = counts.query("cohort == '30tk6' and row_type == 'cohort'").set_index("metric").n
    c_south = counts.query("cohort == 'South' and row_type == 'cohort'").set_index("metric").n
    g_main = populations.query("cohort == '30tk6'")
    g_south = populations.query("cohort == 'South'")

    def card(x, y, w, h, title, body, fc, ec, title_col):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025",
            facecolor=fc, edgecolor=ec, linewidth=0.85, transform=axA.transAxes,
        )
        axA.add_patch(patch)
        axA.text(x + 0.016, y + h - 0.043, title, transform=axA.transAxes,
                 fontsize=8.0, fontweight="bold", color=title_col, va="top", ha="left")
        axA.text(x + 0.016, y + h - 0.126, body, transform=axA.transAxes,
                 fontsize=7.05, color=COL["ink"], va="top", ha="left", linespacing=1.35)

    # Column 1: Two stacked archive QC cards
    card(
        0.016, 0.55, 0.326, 0.42,
        "Dryad 30tk6",
        f"Input  {c_main.input_samples:,.0f} pigs, {c_main.input_markers:,.0f} SNPs\n"
        "Site and animal QC (≥95%)\n"
        f"Freeze  {c_main.final_markers:,.0f} SNPs in {c_main.final_samples:,.0f} pigs\n"
        f"Eligible  {g_main.eligible_animals.sum():,.0f} pigs in {len(g_main)} populations",
        "#F2F7FA", COL["main"], COL["main"],
    )
    card(
        0.016, 0.04, 0.326, 0.42,
        "South China",
        f"Input  {c_south.input_samples:,.0f} pigs, {c_south.input_markers:,.0f} SNPs\n"
        "Site and animal QC (≥95%)\n"
        f"Freeze  {c_south.final_markers:,.0f} SNPs in {c_south.final_samples:,.0f} pigs\n"
        f"Eligible  {g_south.eligible_animals.sum():,.0f} pigs in {len(g_south)} populations",
        "#FBF4F0", COL["south"], COL["south"],
    )

    # Column 2: Design panel & fixed-size selection
    card(
        0.387, 0.14, 0.284, 0.72,
        "Fixed-size selection",
        "Retain 50% or 30% of animals\n"
        "100 SNPs to Full\n"
        "30 draws per sparse density\n"
        "and fold\n"
        "\n"
        "R0  Random sampling\n"
        "R1  Minimize coancestry\n"
        "R2  Maximize allele coverage",
        "#F6F8FA", "#9FB3C8", COL["ink"],
    )

    # Column 3: Held-out evaluation
    card(
        0.718, 0.14, 0.267, 0.72,
        "Held-out evaluation",
        "Observed calls only\n"
        "Fixed polymorphic target loci\n"
        "\n"
        "Both-allele retention\n"
        "Retention by carrier count\n"
        "Nei-corrected heterozygosity",
        "#FDF8F5", "#D9A48C", "#8C3B19",
    )

    # Connecting arrows
    arrow_kw = dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", lw=1.0, color=COL["muted"])
    axA.annotate("", xy=(0.377, 0.66), xytext=(0.352, 0.74), xycoords="axes fraction", arrowprops=arrow_kw)
    axA.annotate("", xy=(0.377, 0.34), xytext=(0.352, 0.26), xycoords="axes fraction", arrowprops=arrow_kw)
    axA.annotate("", xy=(0.708, 0.50), xytext=(0.682, 0.50), xycoords="axes fraction", arrowprops=arrow_kw)

    # --- Panel B: Full-width 32-population bar chart ---
    axB = fig.add_subplot(gs[1])
    style_ax(axB, "B", ylabel="Eligible animals (n)")

    n_main = len(g_main)
    x_pos = np.concatenate([np.arange(n_main), np.arange(n_main, len(populations)) + 0.8])
    colors_b = [COL["main"]] * n_main + [COL["south"]] * len(g_south)

    axB.bar(x_pos, populations.eligible_animals, color=colors_b, width=0.74, edgecolor="none", zorder=2)
    axB.axhline(15, color=COL["zero"], linestyle="--", lw=0.85, zorder=3)
    axB.set_xlim(-0.7, x_pos[-1] + 0.7)
    axB.set_ylim(0, 38)
    axB.set_xticks(x_pos, populations.population, rotation=56, ha="right", fontsize=7)
    axB.tick_params(axis="x", pad=1.5)
    axB.legend(
        handles=[
            Patch(facecolor=COL["main"], label=f"Dryad 30tk6 ({n_main} populations)"),
            Patch(facecolor=COL["south"], label=f"South China ({len(g_south)} populations)"),
            Line2D([0], [0], color=COL["zero"], linestyle="--", lw=0.85, label="Minimum 15 animals"),
        ],
        frameon=False, loc="upper left", ncol=3, fontsize=7.1,
    )

    # --- Panel C: Full-width crisp 3 x 18 chromosome partition heatmap ---
    axC = fig.add_subplot(gs[2])
    style_ax(axC, "C", grid=False)
    matrix = np.zeros((3, 18))
    for r in main_folds.itertuples():
        matrix[int(r.fold) - 1, [int(i) - 1 for i in str(r.held_chromosomes).split(",")]] = 1

    axC.pcolormesh(
        np.arange(19) - 0.5, np.arange(4) - 0.5, matrix,
        cmap=ListedColormap(["#D2E4EE", COL["south"]]),
        vmin=0, vmax=1, edgecolors="white", linewidth=1.6, shading="flat",
    )
    axC.set_ylim(2.5, -0.5)
    axC.set_xlim(-0.5, 17.5)
    axC.set_xticks(range(18), range(1, 19), fontsize=7.2)
    axC.set_yticks(range(3), ["Fold 1", "Fold 2", "Fold 3"], fontsize=7.5)
    axC.set_xlabel("Pig autosome")
    for spine in ("left", "bottom"):
        axC.spines[spine].set_visible(False)
    axC.tick_params(length=0)

    if "size" in main_folds.columns:
        axC_r = axC.twinx()
        axC_r.set_ylim(2.5, -0.5)
        axC_r.set_yticks(range(3), [f"{int(s):,}" for s in main_folds["size"]], fontsize=7.2, color=COL["muted"])
        for spine in axC_r.spines.values():
            spine.set_visible(False)
        axC_r.tick_params(length=0, pad=4)
        axC_r.text(1.012, 1.07, "Main cohort\nDesign SNPs", transform=axC_r.transAxes,
                   va="bottom", fontsize=6.5, color=COL["muted"], linespacing=1.0)

    axC.legend(
        handles=[
            Patch(facecolor="#D2E4EE", edgecolor="white", label="Design chromosomes"),
            Patch(facecolor=COL["south"], edgecolor="white", label="Held-out chromosomes"),
        ],
        frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=7.3,
    )

    finish(fig, FIG, "Figure1", {"A": counts, "B": populations, "C": full})


def figure2(core, density):
    scope = "cohort == '30tk6' and scenario == 'primary' and density == 'Full' and strategy in @PRIMARY"
    base = core.query(scope)
    avg = density.query(scope)
    rng = np.random.default_rng(20261202)

    fig, a = grid(height=5.85)
    panels = [
        ("both_gain_pp", 1, "Both-allele retention gain (pp)"),
        ("allele_losses_avoided", 1, "Avoided site–allele losses per population"),
        ("relative_loss_reduction", 100, "Relative reduction in unretained sites (%)"),
        ("he_nei_gain", 100, "Gain in Nei-corrected He (pp)"),
    ]
    for j, (m, scale, ylab) in enumerate(panels):
        ax = a.flat[j]
        style_ax(ax, "ABCD"[j], ylabel=ylab)
        distribution_panel(ax, base, avg, m, scale, rng, zero=0)
    a[0, 1].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    n = base.population.nunique()
    neutral = COL["muted"]
    mean_handle = a[0, 0].errorbar([], [], yerr=[], fmt="o", color=neutral, ms=4.5, capsize=2.5,
                                 label="Mean and 95% bootstrap CI")
    fig.legend(handles=[Line2D([0], [0], marker="o", ls="none", ms=4, alpha=.55,
                                     color=neutral, label=f"Populations (n = {n})"),
                        Patch(facecolor="#EDF1F4", edgecolor=neutral, label="Median and IQR"),
                        mean_handle],
               loc="outside upper center", ncol=3, fontsize=7.5, frameon=False)

    keys = ["cohort", "population", "retention_pct", "strategy", "density"]
    finish(fig, FIG, "Figure2", {"population": base[keys + [p[0] for p in panels]],
                                  "summary": avg.loc[avg.metric.isin([p[0] for p in panels])]})


def figure3(core, density):
    scope = "cohort == '30tk6' and scenario == 'primary' and strategy in @PRIMARY"
    main = density.query(scope)
    fig, a = grid(height=6.15)

    specs = [
        ("both_rate", 100, "Held-out both-allele retention (%)", None),
        ("loss_vs_full_pp", 1, "Retention loss relative to Full (pp)", 0),
        ("gain_retained_pct", 1, "Fraction of Full gain retained (%)", 100),
    ]
    for j, (m, sc, ylab, z) in enumerate(specs):
        ax = a.flat[j]
        style_ax(ax, "ABC"[j], ylabel=ylab)
        ax.axvspan(3.72, 4.28, color="#F0F2F5", zorder=0, lw=0)
        curve(ax, main, m, sc, z)

    baseline = main.query("metric == 'random_both_rate' and density == 'Full' and strategy == 'R1'")
    for r in baseline.itertuples():
        a[0, 0].axhline(100 * r.estimate, ls=(0, (4, 3)) if r.retention_pct == 30 else ":", lw=0.9, color="#616E7C")
        a[0, 0].annotate(
            f"Random {r.retention_pct}%", xy=(0, 100 * r.estimate), xytext=(2, 3.5),
            textcoords="offset points", va="bottom", fontsize=7.0, color="#52606D",
        )

    # Panel D: Population-level loss distribution (min-max, 10th-90th, median)
    axD = a[1, 1]
    style_ax(axD, "D", ylabel="Population retention loss vs. Full (pp)")
    axD.axvspan(3.64, 4.36, color="#F0F2F5", zorder=0, lw=0)
    axD.axhline(0, color=COL["zero"], lw=0.75, ls=":", zorder=1)
    for i, (s, p, mk, _) in enumerate(P):
        vals = main.query("metric == 'loss_vs_full_pp' and strategy == @s and retention_pct == @p").set_index("density").reindex(D)
        x = np.arange(len(D)) + (i - 1.5) * 0.165
        col = COL[s]
        axD.vlines(x, vals.minimum, vals.maximum, color=col, alpha=0.50, lw=0.85, zorder=2)
        axD.vlines(x, vals.q10, vals.q90, color=col, alpha=0.88, lw=2.4, zorder=3)
        axD.scatter(
            x, vals["median"], s=18, marker=mk,
            facecolors=col if p == 50 else "white",
            edgecolors="white" if p == 50 else col,
            linewidths=0.6 if p == 50 else 0.85, zorder=4,
        )
    axD.set_xticks(range(len(D)), DL)
    axD.set_xlabel("Design SNPs")
    axD.text(
        0.97, 0.96, "Point   Median\nThick   10th–90th percentiles\nThin    Minimum to maximum",
        transform=axD.transAxes, ha="right", va="top", fontsize=6.7, color=COL["muted"],
        linespacing=1.35, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#D9E2EC", lw=0.6),
    )

    fig.legend(handles=strategy_handles(), loc="outside upper center", ncol=4, frameon=False, fontsize=7.6)
    finish(
        fig, FIG, "Figure3",
        {"summary": main.loc[main.metric.isin([p[0] for p in specs])], "population": core.query(scope),
         "random_exact_baselines": baseline},
    )


def figure4(carrier, contrast):
    r = carrier.query("cohort == '30tk6' and density == 'Full' and stratum == 'carriers' and strategy in @PRIMARY")
    c = contrast.query("cohort == '30tk6' and contrast == 'R2 minus R1 (pp)' and metric in ['both_rate', 'he_nei']")
    fig, a = grid(height=6.05)

    bands = ["1", "2", "3–5", "≥6"]
    raw = list(r.band.unique())
    band_order = sorted(raw, key=lambda b: int(b[0]) if b[0].isdigit() else 6)

    for j, (m, ylab) in enumerate([
        ("minor_gain_pp", "Minor-allele retention gain (pp)"),
        ("contribution_pct", "Share of net avoided losses (%)"),
    ]):
        ax = a[0, j]
        style_ax(ax, "AB"[j], ylabel=ylab)
        if j == 1:
            ax.axvspan(-0.42, 1.42, color="#EDF3F7", zorder=0, lw=0)
            s50 = (
                r.query("retention_pct == 50 and metric == 'contribution_pct'")
                .loc[lambda df: df.band.isin(band_order[:2])]
                .groupby("strategy").estimate.sum()
            )
            if len(s50):
                ax.text(
                    .97, .96, f"1–2 carriers\n{s50.min():.1f}–{s50.max():.1f}% at 50% retained",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.1, color=COL["ink"], fontweight="bold", linespacing=1.25,
                )
        for i, (s, p, mk, _) in enumerate(P):
            t = r.query("strategy == @s and retention_pct == @p and metric == @m").set_index("band").reindex(band_order)
            x = np.arange(4) + (i - 1.5) * 0.16
            if m == "minor_gain_pp":
                ax.vlines(x, t.ci_low, t.ci_high, color=COL[s], lw=1.0, zorder=2)
            ax.scatter(
                x, t.estimate, s=28, marker=mk,
                facecolors=COL[s] if p == 50 else "white",
                edgecolors="white" if p == 50 else COL[s],
                linewidths=0.65 if p == 50 else 1.0, zorder=3,
            )
        ax.axhline(0, color=COL["zero"], lw=0.7, ls=":")
        ax.set_xticks(range(4), bands)
        ax.set_xlabel("Observed minor-allele carriers")

    a[0, 0].legend(
        handles=[
            Line2D(
                [0], [0], color=COL[s], marker=m, ls="none", ms=5.0,
                markerfacecolor=COL[s] if p == 50 else "white",
                markeredgecolor=COL[s], markeredgewidth=0.9, label=f"{s} ({p}%)",
            )
            for s, p, m, _ in P
        ],
        frameon=False, ncol=2, loc="upper right", fontsize=7.2,
    )

    for j, (m, ylab, leg_loc) in enumerate([
        ("both_rate", "R2 − R1 both-allele retention (pp)", "upper left"),
        ("he_nei", "R2 − R1 Nei-corrected He (pp)", "lower left"),
    ]):
        ax = a[1, j]
        style_ax(ax, "CD"[j], ylabel=ylab)
        for p, ls, mk, color in [(50, "-", "o", COL["c50"]), (30, "--", "s", COL["c30"])]:
            t = c.query("metric == @m and retention_pct == @p").set_index("density").reindex(D)
            ax.fill_between(range(len(D)), t.ci_low, t.ci_high, color=color, alpha=0.14, lw=0)
            ax.plot(
                range(len(D)), t.estimate, ls=ls, marker=mk, ms=4.0, lw=1.45, color=color,
                markerfacecolor=color if p == 50 else "white",
                markeredgecolor="white" if p == 50 else color,
                markeredgewidth=0.6 if p == 50 else 0.9,
                label=f"{p}% retained", zorder=3,
            )
        ax.axhline(0, color=COL["zero"], lw=0.75, ls=":")
        ax.set_xticks(range(len(D)), DL)
        ax.set_xlabel("Design SNPs")
        ax.legend(frameon=False, loc=leg_loc, fontsize=7.3)

    finish(fig, FIG, "Figure4", {"carriers": r.query("metric in ['minor_gain_pp', 'contribution_pct']"),
                                  "paired_contrasts": c})


def figure5(core, predictors, associations):
    core = core.query("strategy in @PRIMARY")
    fig, a = grid(height=6.25)

    # Panel A: Coancestry dispersion vs Full gain (with paired vertical connectors)
    main = predictors.query("cohort == '30tk6' and retention_pct == 50 and strategy in @PRIMARY")
    axA = a[0, 0]
    style_ax(axA, "A", ylabel="Full gain over random (pp)")
    if "population" in main.columns:
        piv = main.pivot(index="population", columns="strategy", values=["f_offdiag_sd", "both_gain_pp"])
        if ("both_gain_pp", "R1") in piv.columns and ("both_gain_pp", "R2") in piv.columns:
            axA.vlines(
                piv[("f_offdiag_sd", "R1")], piv[("both_gain_pp", "R1")], piv[("both_gain_pp", "R2")],
                color="#CBD2D9", lw=0.8, zorder=1,
            )
    rho = associations.query("cohort == '30tk6' and retention_pct == 50 and predictor == 'f_offdiag_sd' "
                             "and outcome == 'Full both_gain_pp' and strategy in @PRIMARY")
    stats = rho.set_index("strategy")
    assert stats.index.is_unique and set(stats.index) == set(PRIMARY)
    for s, m in [("R1", "o"), ("R2", "s")]:
        t = main.query("strategy == @s")
        r = stats.loc[s]
        lbl = f"{s}   ρ = {r.spearman_rho:.2f}, p = {r.p_value:.3g}"
        axA.scatter(
            t.f_offdiag_sd, t.both_gain_pp, marker=m, color=COL[s], s=26, alpha=0.82,
            edgecolors="white", linewidths=0.5, label=lbl, zorder=3,
        )
    axA.set_xlabel("Off-diagonal molecular coancestry SD")
    axA.legend(frameon=False, loc="upper left", fontsize=7.2)

    # Panel B: Outlier-exclusion sensitivity
    axB = a[0, 1]
    style_ax(axB, "B", ylabel="Full gain over random (pp)")
    excluded = core.query("density == 'Full' and retention_pct == 50 and scenario != 'primary'")
    keys = excluded[["cohort", "population"]].drop_duplicates()
    sen = core.query("density == 'Full' and retention_pct == 50").merge(keys, on=["cohort", "population"], validate="m:1")
    ordered = ["primary", "exclude_fixed", "exclude_redefined"]

    for i, s in enumerate(("R1", "R2")):
        for (cohort, _), b in sen.query("strategy == @s").groupby(["cohort", "population"]):
            axB.plot(
                np.arange(3) + (i - 0.5) * 0.14,
                b.set_index("scenario").reindex(ordered).both_gain_pp,
                color=COL[s], alpha=0.88 if cohort == "South" else 0.22,
                ls="--" if cohort == "South" else "-",
                marker="D" if cohort == "South" else ("o" if s == "R1" else "s"),
                ms=3.6 if cohort == "South" else 2.2,
                lw=1.35 if cohort == "South" else 0.8,
                zorder=3 if cohort == "South" else 2,
            )
    means = sen.query("cohort == '30tk6'").groupby(["strategy", "scenario"], as_index=False).both_gain_pp.agg(["mean", "size"])
    for i, s in enumerate(("R1", "R2")):
        t = means.query("strategy == @s").set_index("scenario").reindex(ordered)
        axB.plot(
            np.arange(3) + (i - 0.5) * 0.14, t["mean"], color=COL[s], lw=2.0,
            marker="o" if s == "R1" else "s", ms=4.8,
            markeredgecolor="white", markeredgewidth=0.65, zorder=5,
        )
    axB.legend(
        handles=[
            Line2D([0], [0], color=COL["R1"], lw=1.9, marker="o", ms=4, label="R1 mean (9 main groups)"),
            Line2D([0], [0], color=COL["R2"], lw=1.9, marker="s", ms=4, label="R2 mean (9 main groups)"),
            Line2D([0], [0], color="#616E7C", lw=0.85, alpha=0.45, label="Individual main population"),
            Line2D([0], [0], color="#616E7C", lw=1.3, ls="--", marker="D", ms=3.5, label="South China SB"),
        ],
        frameon=False, loc="upper right", fontsize=6.6,
    )
    axB.set_ylim(-0.35, 10.2)
    axB.set_xticks(range(3), ["All eligible", "Exclude,\nfixed sites", "Exclude,\nredefined sites"])
    axB.axhline(0, color=COL["zero"], lw=0.75, ls=":")

    # Panels C & D: South China lollipop replication plots
    south = core.query("cohort == 'South' and scenario == 'primary' and density == 'Full'")
    pops = sorted(south.population.unique())
    for j, (m, sc, ylab) in enumerate([
        ("both_gain_pp", 1, "Full gain over random (pp)"),
        ("relative_loss_reduction", 100, "Relative reduction in unretained sites (%)"),
    ]):
        ax = a[1, j]
        style_ax(ax, "CD"[j], ylabel=ylab)
        for i, (s, p, mk, ls) in enumerate(P):
            vals = sc * south.query("strategy == @s and retention_pct == @p").set_index("population").loc[pops, m].to_numpy()
            x = np.arange(len(pops)) + (i - 1.5) * 0.165
            ax.vlines(x, 0, vals, color=COL[s], lw=1.15, alpha=0.55 if p == 50 else 0.40, ls=ls, zorder=2)
            ax.scatter(
                x, vals, marker=mk, s=34, zorder=3,
                facecolors=COL[s] if p == 50 else "white",
                edgecolors="white" if p == 50 else COL[s],
                linewidths=0.65 if p == 50 else 1.05,
                label=f"{s} ({p}%)",
            )
        ax.axhline(0, color=COL["zero"], lw=0.75, ls=":", zorder=1)
        ax.set_xticks(range(len(pops)), pops)
        ax.set_xlabel("South China population")
    a[1, 1].set_ylim(-2.5, 64)
    a[1, 1].legend(frameon=False, ncol=2, loc="upper right", fontsize=7.2)

    over = core.merge(keys, on=["cohort", "population"])
    finish(
        fig, FIG, "Figure5",
        {"heterogeneity": main, "heterogeneity_correlations": rho, "sensitivity": sen,
         "main_sensitivity_equal_weight_mean": means, "external": south, "all_exclusion_densities": over},
    )


def supplementary(density):
    # --- Figure S1 ---
    dg = read("S02")
    for v in ("ho", "he_nei"):
        for ref in ("full", "held"):
            dg[f"{v}_abs_{ref}"] = 100 * abs(dg[v] - dg[f"{ref}_{v}"])
    columns = ["ho_abs_full", "ho_abs_held", "he_nei_abs_full", "he_nei_abs_held", "rho_vs_design_full", "rho_vs_held"]
    means = dg.groupby(["cohort", "population", "density"], as_index=False)[columns].mean()

    fig, a = grid(height=5.95)
    s1_specs = [
        (("ho_abs_full", "ho_abs_held"), "Observed heterozygosity |Δ| (pp)"),
        (("he_nei_abs_full", "he_nei_abs_held"), "Nei expected heterozygosity |Δ| (pp)"),
        (("rho_vs_design_full", "rho_vs_held"), "Coancestry rank correlation (Spearman ρ)"),
    ]
    for j, (pair, ylab) in enumerate(s1_specs):
        ax = a.flat[j]
        style_ax(ax, "ABC"[j], ylabel=ylab)
        for i, v in enumerate(pair):
            for cohort, color, cname in [("30tk6", COL["main"], "Dryad 30tk6"), ("South", COL["south"], "South China")]:
                t = means.query("cohort == @cohort").groupby("density")[v].mean().reindex(D)
                ax.plot(
                    range(len(D)), t, ls="-" if i == 0 else "--", color=color, lw=1.4,
                    marker="o", ms=3.8,
                    markerfacecolor=color if i == 0 else "white",
                    markeredgecolor="white" if i == 0 else color,
                    markeredgewidth=0.6 if i == 0 else 0.9,
                    label=f"{cname}, " + ("vs. design Full" if i == 0 else "vs. held-out"),
                )
        ax.set_xticks(range(len(D)), DL)
        ax.set_xlabel("Design SNPs")

    ax_leg = a.flat[3]
    ax_leg.axis("off")
    h, l = a[0, 0].get_legend_handles_labels()
    ax_leg.legend(h, l, loc="center", frameon=False, fontsize=8.0)
    finish(fig, SUP, "FigureS1", {"population_diagnostics": means})

    # --- Figure S2 ---
    st = read("S16")
    sl = read("S03").query("cohort == '30tk6' and strategy in @PRIMARY")
    flags = sl.groupby(["cohort", "population", "density", "strategy", "retention_pct", "flagged"], as_index=False).inclusion_frequency.mean()

    fig, a = grid(rows=3, height=8.1)
    for j, (v, ylab) in enumerate([
        ("mean_Jaccard_vs_Full", "Jaccard similarity vs. Full"),
        ("mean_Jaccard_between_panels", "Jaccard similarity between panels"),
    ]):
        ax = a[0, j]
        style_ax(ax, "AB"[j], ylabel=ylab)
        for s, p, m, ls in P:
            t = st.query("cohort == '30tk6' and strategy == @s and retention_pct == @p").groupby("density")[v].mean().reindex(D)
            ax.plot(
                range(len(D)), t, marker=m, ms=3.8, color=COL[s], ls=ls, lw=1.4,
                markerfacecolor=COL[s] if p == 50 else "white",
                markeredgecolor="white" if p == 50 else COL[s],
                markeredgewidth=0.6 if p == 50 else 0.9,
            )
        ax.set_xticks(range(len(D)), DL)
        ax.set_xlabel("Design SNPs")
    a[0, 0].legend(handles=strategy_handles(), loc="lower right", frameon=False, ncol=2, fontsize=7.0)
    a[0, 1].text(.97, .05, "Full: no between-panel comparison", transform=a[0, 1].transAxes,
                 fontsize=6.8, color=COL["muted"], ha="right", va="bottom")
    a[0, 1].set_title("R2 uses random ties", loc="right", color=COL["muted"], fontsize=7.2)

    for j, s in enumerate(("R1", "R2")):
        ax = a[1, j]
        style_ax(ax, "CD"[j], ylabel=f"{s} selection frequency")
        t = flags.query("cohort == '30tk6' and strategy == @s")
        matched = t.query("flagged == 1").population.unique()
        for f, color in [(1, COL["south"]), (0, COL["main"])]:
            for p, ls in [(50, "-"), (30, "--")]:
                v = (
                    t.loc[t.population.isin(matched) & t.flagged.eq(f) & t.retention_pct.eq(p)]
                    .groupby("density").inclusion_frequency.mean().reindex(D)
                )
                ax.plot(
                    range(len(D)), v, color=color, ls=ls, lw=1.4, marker="o", ms=3.8,
                    markerfacecolor=color if p == 50 else "white",
                    markeredgecolor="white" if p == 50 else color,
                    markeredgewidth=0.6 if p == 50 else 0.9,
                    label=f"{'Flagged' if f else 'Unflagged'} ({p}%)",
                )
        ax.set_xticks(range(len(D)), DL)
        ax.set_xlabel("Design SNPs")
        ax.set_ylim(0.18, 1.02)
    a[1, 1].legend(frameon=False, ncol=2, loc="center", bbox_to_anchor=(0.5, 0.53), fontsize=7.0)

    saturation = density.query("scenario == 'primary' and metric == 'r2_saturation_rate' and density in @LOW")
    styles = line_styles(("R2", "R2_tieR1"))
    for j, (cohort, label) in enumerate([("30tk6", "Dryad 30tk6"), ("South", "South China")]):
        ax = a[2, j]
        style_ax(ax, "EF"[j], "Coverage saturation (%)")
        ax.set_title(label, loc="right", color=COL["muted"], fontsize=7.8)
        for s, p, m, ls in styles:
            v = saturation.query("cohort == @cohort and strategy == @s and retention_pct == @p").set_index("density")
            styled_line(ax, range(len(LOW)), 100 * v.estimate.reindex(LOW), s, p, m, ls)
        ax.set_xticks(range(len(LOW)), DL[:len(LOW)])
        ax.set_xlabel("Design SNPs")
        ax.set_ylim(-4, 104)
    fig.legend(handles=strategy_handles(styles), loc="outside lower center", ncol=4, frameon=False, fontsize=7.1)

    finish(fig, SUP, "FigureS2", {
        "set_stability": st.query("cohort == '30tk6' and strategy in @PRIMARY"),
        "flags": flags, "coverage_saturation_low_density": saturation,
    })
    return st


def south_density(core):
    south = core.query("cohort == 'South' and scenario == 'primary'").copy()
    pops = ["BS", "DA", "SB", "TC"]
    assert len(south) == 4 * 8 * 2 * 3 and set(south.population) == set(pops)
    fig, axes = plt.subplots(4, 2, sharex=True, sharey="col", figsize=(7.15, 8.8), layout="constrained")
    styles = line_styles(tuple(MARKER))
    for i, pop in enumerate(pops):
        for j, (metric, scale, label) in enumerate([
            ("both_rate", 100, "Both-allele retention (%)"),
            ("loss_vs_full_pp", 1, "Loss vs. Full (pp)"),
        ]):
            ax = axes[i, j]
            style_ax(ax, "ABCDEFGH"[2 * i + j], label)
            ax.set_title(pop, loc="right", color=COL["ink"], fontsize=8.3, fontweight="bold", pad=6)
            for s, p, m, ls in styles:
                subset = south.query("population == @pop and strategy == @s and retention_pct == @p")
                v = subset.set_index("density").reindex(D)[metric].to_numpy()
                assert np.isfinite(v).all()
                styled_line(ax, range(len(D)), scale * v, s, p, m, ls)
            if j == 1:
                ax.axhline(0, color=COL["zero"], ls=":", lw=0.75, zorder=1)
            ax.set_xticks(range(len(D)), DL)
            if i == len(pops) - 1:
                ax.set_xlabel("Design SNPs")
    fig.legend(handles=strategy_handles(styles), loc="outside upper center", frameon=False, ncol=3, fontsize=7.4)
    fields = ["cohort", "population", "retention_pct", "density", "strategy", "both_rate", "loss_vs_full_pp"]
    finish(fig, SUP, S3, {"south_population_curves": south[fields]})


def maf_and_tiebreak(core, stability):
    maf_metrics = (
        ("both_gain_pp", "Overall retention Δ (pp)"),
        ("carrier_1_minor_rate_pp", "1 carrier Δ (pp)"),
        ("carrier_2_minor_rate_pp", "2 carriers Δ (pp)"),
    )
    endpoints = [m for m, _ in maf_metrics]
    maf = read("S18").query("metric in @endpoints")
    maf_density = LOW[1:]
    variants = ("R2", "R2_tieR1")
    scope = "retention_pct == 50 and density in @LOW and strategy in @variants"
    retention = core.query(f"scenario == 'primary' and {scope}")
    st = stability.query(scope)
    keys = ["cohort", "population", "density", "strategy", "retention_pct"]
    metrics = ["both_rate", "mean_Jaccard_vs_Full", "mean_Jaccard_between_panels"]
    population = retention[keys + ["both_rate"]].merge(st[keys + metrics[1:]], on=keys, validate="1:1")
    assert len(population) == 32 * len(LOW) * len(variants)
    average = population.groupby(["cohort", "density", "strategy", "retention_pct"], as_index=False)[metrics].mean()

    fig = plt.figure(figsize=(7.38, 7.12), layout="constrained")
    left, right = fig.subfigures(1, 2, wspace=0.035)
    left.suptitle("A  High MAF minus uniform", x=.08, ha="left", fontsize=10, fontweight="bold")
    right.suptitle("B  R2 tie-breaking, 50% retained", x=.08, ha="left", fontsize=10, fontweight="bold")
    la = left.subplots(3, 2, sharex=True, sharey="row")
    ra = right.subplots(3, 2, sharex=True, sharey="row")
    cohorts = [("30tk6", "Dryad 30tk6"), ("South", "South China")]
    for col, (cohort, name) in enumerate(cohorts):
        left_key = maf.query("cohort == @cohort")
        right_key = average.query("cohort == @cohort")
        for row, (metric, label) in enumerate(maf_metrics):
            ax = la[row, col]
            style_ax(ax, "", label if col == 0 else None)
            ax.axhline(0, color=COL["zero"], ls=":", lw=0.8, zorder=1)
            for j, (s, marker) in enumerate(MARKER.items()):
                vals = left_key.query("strategy == @s and metric == @metric").set_index("density").loc[maf_density]
                x = np.arange(len(maf_density)) + (j - 1) * 0.19
                ax.vlines(x, vals.ci_low, vals.ci_high, color=COL[s], lw=1, zorder=2)
                for dx, b, u in zip(x, vals.ci_low, vals.ci_high):
                    ax.hlines([b, u], dx - .045, dx + .045, color=COL[s], lw=.75, zorder=2)
                ax.scatter(x, vals.delta, marker=marker, color=COL[s], s=18, edgecolors="white", linewidths=.55, zorder=3)
            ax.set_xticks(range(len(maf_density)), DL[1:5])
        for row, (metric, label, scale) in enumerate([
            ("both_rate", "Both-allele retention (%)", 100),
            ("mean_Jaccard_vs_Full", "Jaccard vs. Full", 1),
            ("mean_Jaccard_between_panels", "Jaccard between panels", 1),
        ]):
            ax = ra[row, col]
            style_ax(ax, "", label if col == 0 else None)
            for s in variants:
                vals = right_key.query("strategy == @s").set_index("density")[metric].reindex(LOW)
                assert np.isfinite(vals).all()
                styled_line(ax, range(len(LOW)), scale * vals, s, 50, MARKER[s], "-" if s == "R2" else "--")
            ax.set_xticks(range(len(LOW)), DL[:len(LOW)])
        for axes in (la, ra):
            axes[0, col].set_title(name, fontsize=8, color=COL["ink"], fontweight="bold")
            axes[2, col].set_xlabel("Design SNPs")
            for ax in axes[:, col]:
                ax.tick_params(axis="both", labelsize=7.0)
    left.legend(
        handles=[Line2D([], [], ls="none", color=COL[s], marker=m, ms=4.2, label=s) for s, m in MARKER.items()],
        loc="outside lower center", ncol=3, frameon=False, fontsize=7.3,
    )
    right.legend(handles=[Line2D([], [], color=COL[s], marker=MARKER[s], ms=4.2,
                                 ls="-" if s == "R2" else "--",
                                 label="R2 (random ties)" if s == "R2" else s) for s in variants],
                 loc="outside lower center", ncol=2, frameon=False, fontsize=7.3)
    finish(fig, SUP, S4, {"paired_maf_contrasts": maf, "tiebreak_means": average, "tiebreak_population": population})


def main():
    core, density, carrier, contrast, qc, predictors, assoc = [
        read(s) for s in ["S01", "S10", "S12", "S11", "S06", "S13a", "S13b"]
    ]
    figure1(qc, core)
    figure2(core, density)
    figure3(core, density)
    figure4(carrier, contrast)
    figure5(core, predictors, assoc)
    stability = supplementary(density)
    south_density(core)
    maf_and_tiebreak(core, stability)


if __name__ == "__main__":
    main()
