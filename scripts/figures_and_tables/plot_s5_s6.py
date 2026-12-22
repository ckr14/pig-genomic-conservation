"""Render Figure S5 and Figure S6 in the unified visual style of Figures 1-5 and S1-S4.

Outputs vector PDF (fonttype 42), editable-text SVG, 600 dpi RGB PNG,
600 dpi RGB LZW TIFF, QA preview PNGs, and verified source TSVs.
"""
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"
SUP = ROOT / "Supplementary"
QA = ROOT / "QA"
SUP.mkdir(parents=True, exist_ok=True)
QA.mkdir(parents=True, exist_ok=True)

# Exact palette and typography shared with plot_figures.py and figure4_v4.py
COL = {
    "R1": "#1F6F9F",
    "R2": "#B84F2C",
    "R1_light": "#DCEBF3",
    "R2_light": "#F7E3DA",
    "ink": "#1F2933",
    "muted": "#52606D",
    "slate": "#616E7C",
    "grid": "#ECEFF2",
    "zero": "#7B8794",
    "shade": "#F0F2F5",
    "spine": "#3E4C59",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8.3,
    "axes.labelcolor": COL["ink"],
    "axes.edgecolor": COL["spine"],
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
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
    "legend.handlelength": 2.4,
})

# Readable breed names aligned with manuscript prose + PopCode for cross-referencing
BREED_LABELS = {
    "CNBM": "Bamei (CNBM)",
    "CNBX": "Bamaxiang (CNBX)",
    "CNCJ": "Congjiangxiang (CNCJ)",
    "CNDH": "Guangdong Dahuabai (CNDH)",
    "CNDQ": "Diqing Zang (CNDQ)",
    "CNDS": "Dongshan (CNDS)",
    "CNEH": "Erhualian (CNEH)",
    "CNGS": "Gansu Zang (CNGS)",
    "CNGU": "Guanling (CNGU)",
    "CNHT": "Hetao Daer (CNHT)",
    "CNJH": "Jinhua (CNJH)",
    "CNLA": "Leanhua (CNLA)",
    "CNLH": "Laiwuhei (CNLH)",
    "CNLP": "Leping Spotted (CNLP)",
    "CNLT": "Lantang (CNLT)",
    "CNLU": "Luchuan (CNLU)",
    "CNLZ": "Litang Zang (CNLZ)",
    "CNMG": "Mingguangxiaoer (CNMG)",
    "CNML": "Milin Zang (CNML)",
    "CNMS": "Meishan (CNMS)",
    "CNMZ": "Minzhu (CNMZ)",
    "CNNJ": "Neijiang (CNNJ)",
    "CNRC": "Rongchang (CNRC)",
    "CNTC": "Tongcheng (CNTC)",
    "CNWN": "Wannan Spotted (CNWN)",
    "CNWZ": "Wuzhishan (CNWZ)",
    "CNXZ": "Gongbujiangda Zang (CNXZ)",
    "CNZA": "Zang (CNZA)",
}


def style_ax(ax, letter, ylabel=None, grid=True):
    """Apply the unified panel header and subtle horizontal grid."""
    ax.set_title(letter, loc="left", pad=6, fontsize=11, fontweight="bold", color=COL["ink"])
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis="y", color=COL["grid"], lw=0.65)
    else:
        ax.grid(False)


def export(fig, stem):
    """Export PDF, editable-text SVG, 600 dpi RGB PNG/TIFF, and QA preview PNG."""
    pdf_path = SUP / f"{stem}.pdf"
    svg_path = SUP / f"{stem}.svg"
    png_path = SUP / f"{stem}.png"
    tiff_path = SUP / f"{stem}.tiff"
    prev_path = QA / f"{stem}_preview.png"

    fig.savefig(pdf_path, metadata={"Creator": "plot_s5_s6.py", "CreationDate": None})
    fig.savefig(svg_path)
    with BytesIO() as buff:
        fig.savefig(buff, format="png", dpi=600)
        buff.seek(0)
        im = Image.open(buff).convert("RGB")
        im.save(png_path, dpi=(600, 600), optimize=True)
        im.save(tiff_path, dpi=(600, 600), compression="tiff_lzw")
        size = im.size
    fig.savefig(prev_path, dpi=165)
    plt.close(fig)

    # Verification assertions matching verify_v4.py standards
    assert pdf_path.read_bytes().startswith(b"%PDF")
    assert b"<text" in svg_path.read_bytes()
    with Image.open(png_path) as im1, Image.open(tiff_path) as im2:
        assert im1.mode == im2.mode == "RGB"
        assert im1.size == im2.size == size
        assert im1.tobytes() == im2.tobytes()
        for pic in (im1, im2):
            assert all(abs(n - 600) < 0.05 for n in pic.info["dpi"])
    print(f"{stem}: exported {size[0]}x{size[1]} px RGB @ 600 dpi + PDF + SVG")


def make_figure_s5():
    raw = pd.read_csv(DATA / "FigureS5_source.tsv", sep="\t")
    overview = pd.read_csv(DATA / "Table_Breed_Overview.tsv", sep="\t")
    main_codes = set(overview.loc[overview.Cohort == "30tk6", "PopCode"])
    assert len(raw) == 392 and set(raw.population) == main_codes == set(BREED_LABELS)

    # Sort breeds alphabetically by clean display name
    order = sorted(main_codes, key=lambda code: BREED_LABELS[code].lower())
    densities = [100, 250, 500, 1000, 3000, 5000, 10000]
    d_labels = ["100", "250", "500", "1k", "3k", "5k", "10k"]

    # Perceptually matched diverging colormap anchored to COL["R1"] and COL["R2"]
    # Range [-0.75, 3.00] => 0.0 sits at 0.75 / 3.75 = 0.20.
    # Negative side reaches medium steel blue (#5E9BC0) at -0.75 so |-0.75| matches |+0.75| visually.
    vmin, vmax = -0.75, 3.00
    assert raw.loss_vs_full_pp.min() > vmin and raw.loss_vs_full_pp.max() < vmax
    pos = lambda v: (v - vmin) / (vmax - vmin)
    cmap = LinearSegmentedColormap.from_list(
        "paper_deficit",
        [
            (pos(-0.75), "#5E9BC0"),
            (pos(-0.35), "#B5D5E8"),
            (pos(0.00), "#FAFBFD"),
            (pos(0.50), "#F6E5DC"),
            (pos(1.00), "#ECC0AA"),
            (pos(1.60), "#D7835C"),
            (pos(2.25), "#B84F2C"),
            (pos(3.00), "#782022"),
        ],
        N=512,
    )
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig, axes = plt.subplots(1, 2, figsize=(7.45, 8.85))
    fig.subplots_adjust(left=0.218, right=0.976, top=0.910, bottom=0.092, wspace=0.052)

    subtitles = [
        ("A", "R1: Minimum coancestry"),
        ("B", "R2: Maximum allele coverage"),
    ]
    source_rows = []
    for j, (st, (letter, sub)) in enumerate(zip(["R1", "R2"], subtitles)):
        ax = axes[j]
        table = (
            raw.loc[raw.strategy == st]
            .pivot(index="population", columns="density", values="loss_vs_full_pp")
            .loc[order, densities]
        )
        assert table.shape == (28, 7) and not table.isna().any().any()
        vals = table.to_numpy()

        image = ax.imshow(vals, cmap=cmap, norm=norm, aspect="auto", interpolation="none")

        # Unified left-aligned panel letter + bold subtitle (matching Fig S4 hierarchy)
        ax.text(0.0, 1.072, letter, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=11, fontweight="bold", color=COL["ink"])
        ax.text(0.088, 1.074, sub, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8.2, fontweight="bold", color=COL["muted"])

        # Put Design SNPs label and ticks together at the top of each heatmap
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel("Design SNPs", fontsize=8.0, color=COL["ink"], labelpad=5)
        ax.set_xticks(range(7), d_labels, fontsize=7.3)
        ax.set_yticks(
            range(28),
            [BREED_LABELS[c] for c in order] if j == 0 else [""] * 28,
            fontsize=7.2,
        )
        ax.set_xticks(np.arange(0.5, 6.5, 1.0), minor=True)
        ax.set_yticks(np.arange(0.5, 27.5, 1.0), minor=True)
        ax.grid(which="minor", color="white", lw=0.75)
        ax.tick_params(which="both", length=0, pad=3.5)

        # Clean crisp frame around the heatmap + unclipped 3k reference column frame (col=4)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#D2DAE2")
            spine.set_linewidth(0.7)
            spine.set_zorder(2)
        ax.add_patch(
            Rectangle(
                (4 - 0.492, -0.492), 0.984, 27.984,
                fill=False, edgecolor=COL["spine"], lw=1.05, zorder=10, clip_on=False,
            )
        )

        # Cell annotations using WCAG relative luminance for crisp text contrast
        for (r, c), v in np.ndenumerate(vals):
            rgba = cmap(norm(v))
            lin = [ch / 12.92 if ch <= 0.03928 else ((ch + 0.055) / 1.055) ** 2.4 for ch in rgba[:3]]
            lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
            txt = f"{v:.2f}".replace("-0.00", "0.00").replace("-", "\u2212")
            ax.text(
                c, r, txt, ha="center", va="center", fontsize=6.45,
                color="white" if lum < 0.223 else COL["ink"],
                fontweight="normal",
                zorder=5,
            )
            source_rows.append((order[r], BREED_LABELS[order[r]], st, densities[c], v))

    # Colorbar centered cleanly beneath the two heatmap panels
    left_x = axes[0].get_position().x0
    right_x = axes[1].get_position().x1
    cb_w = (right_x - left_x) * 0.84
    cb_x0 = left_x + (right_x - left_x - cb_w) / 2
    cax = fig.add_axes([cb_x0, 0.052, cb_w, 0.0145])
    ticks = [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    cbar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=ticks)
    cbar.outline.set_edgecolor("#CBD2D9")
    cbar.outline.set_linewidth(0.65)
    cbar.ax.set_xticklabels([f"{t:.1f}".replace("-", "\u2212") for t in ticks], fontsize=7.2, color=COL["ink"])
    cbar.ax.tick_params(length=2.6, width=0.65, pad=2.5, color=COL["spine"])
    cbar.set_label("Both-allele retention deficit, Full minus sparse panel (pp)", fontsize=8.0, color=COL["ink"], labelpad=4)

    # Save verified source TSV (exact 392 rows matching original values)
    out_df = pd.DataFrame(source_rows, columns=["population", "breed_label", "strategy", "density", "loss_vs_full_pp"])
    assert len(out_df) == 392
    # Cross-check exact equality against input raw values
    chk = out_df.merge(raw, on=["population", "strategy", "density"], validate="1:1")
    np.testing.assert_allclose(chk.loss_vs_full_pp_x, chk.loss_vs_full_pp_y, rtol=0, atol=1e-12)
    raw.to_csv(SUP / "FigureS5_source.tsv", sep="\t", index=False, float_format="%.12g")

    export(fig, "FigureS5")


def make_figure_s6():
    t = pd.read_csv(DATA / "S21_fixed15.tsv", sep="\t", dtype={"density": str})
    assert len(t) == 16

    dens = ["500", "1000", "3000", "Full"]
    dlabs = ["500", "1k", "3k", "Full"]
    markers = {"R1": "o", "R2": "s"}
    x_base = np.arange(len(dens), dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.95), sharex=True, sharey="row", layout="constrained")
    fig.get_layout_engine().set(h_pad=0.14, w_pad=0.10, hspace=0.14, wspace=0.06)
    specs = [
        (0, 0, "A", "R1", 50, (2.25, 5.80), [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]),
        (0, 1, "B", "R2", 50, (2.25, 5.80), [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]),
        (1, 0, "C", "R1", 30, (3.70, 8.15), [4.0, 5.0, 6.0, 7.0, 8.0]),
        (1, 1, "D", "R2", 30, (3.70, 8.15), [4.0, 5.0, 6.0, 7.0, 8.0]),
    ]

    plot_rows = []
    for r, c, letter, st, pct, ylim, yticks in specs:
        ax = axes[r, c]
        b = t.loc[(t.strategy == st) & (t.retention_pct == pct)].set_index("density").loc[dens]
        assert len(b) == 4
        k_val = int(b["k"].iloc[0])

        style_ax(ax, letter, ylabel="Both-allele retention gain (pp)" if c == 0 else None, grid=True)
        ax.set_title(letter, loc="left", pad=8.5, fontsize=11, fontweight="bold", color=COL["ink"])
        ax.set_title(f"{st}, {pct}% target ({k_val} of 15)", loc="right", pad=8.5, fontsize=8.0, fontweight="bold", color=COL["muted"])

        # Subtle 3k vertical reference band echoing Figure 3
        ax.axvspan(2 - 0.30, 2 + 0.30, color=COL["shade"], zorder=0, lw=0)

        mk = markers[st]
        scol = COL[st]

        # Original pools (left offset, open slate marker matching strategy shape + dashed connector)
        x_orig = x_base - 0.105
        y_o = b["original_gain_pp"].to_numpy()
        lo_o = b["original_gain_pp_lo"].to_numpy()
        hi_o = b["original_gain_pp_hi"].to_numpy()
        ax.plot(x_orig, y_o, ls="--", lw=1.1, color=COL["slate"], alpha=0.80, zorder=2)
        ax.vlines(x_orig, lo_o, hi_o, color=COL["slate"], lw=1.05, zorder=2)
        for dx, lo, hi in zip(x_orig, lo_o, hi_o):
            ax.hlines([lo, hi], dx - 0.048, dx + 0.048, color=COL["slate"], lw=0.85, zorder=2)
        ax.scatter(
            x_orig, y_o, s=30, marker=mk, facecolors="white", edgecolors=COL["slate"],
            linewidths=1.1, zorder=4,
        )

        # Fixed-15 pools (right offset, filled strategy-colored marker with white halo + solid connector)
        x_fix = x_base + 0.105
        y_f = b["gain_pp"].to_numpy()
        lo_f = b["gain_pp_lo"].to_numpy()
        hi_f = b["gain_pp_hi"].to_numpy()
        ax.plot(x_fix, y_f, ls="-", lw=1.35, color=scol, zorder=3)
        ax.vlines(x_fix, lo_f, hi_f, color=scol, lw=1.15, zorder=3)
        for dx, lo, hi in zip(x_fix, lo_f, hi_f):
            ax.hlines([lo, hi], dx - 0.048, dx + 0.048, color=scol, lw=0.90, zorder=3)
        ax.scatter(
            x_fix, y_f, s=34, marker=mk, facecolors=scol, edgecolors="white",
            linewidths=0.70, zorder=5,
        )

        # Verify all error bars fall comfortably within ylim
        assert min(lo_o.min(), lo_f.min()) > ylim[0] and max(hi_o.max(), hi_f.max()) < ylim[1]

        ax.set_xticks(x_base, dlabs)
        ax.set_xlim(-0.48, 3.48)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        if r == 1:
            ax.set_xlabel("Design SNPs")

        for idx, d in enumerate(dens):
            plot_rows.append((letter, pct, k_val, st, d, y_o[idx], lo_o[idx], hi_o[idx], y_f[idx], lo_f[idx], hi_f[idx]))

    # Unified frameless top legend matching Figure 2, Figure 3, and Figure S3
    handles = [
        Line2D([0], [0], color=COL["slate"], ls="--", lw=1.1, marker="o", ms=4.8,
               markerfacecolor="white", markeredgecolor=COL["slate"], markeredgewidth=1.05,
               label="Original pools (R1)"),
        Line2D([0], [0], color=COL["R1"], ls="-", lw=1.35, marker="o", ms=5.0,
               markerfacecolor=COL["R1"], markeredgecolor="white", markeredgewidth=0.65,
               label="Fixed 15 (R1)"),
        Line2D([0], [0], color=COL["slate"], ls="--", lw=1.1, marker="s", ms=4.6,
               markerfacecolor="white", markeredgecolor=COL["slate"], markeredgewidth=1.05,
               label="Original pools (R2)"),
        Line2D([0], [0], color=COL["R2"], ls="-", lw=1.35, marker="s", ms=4.8,
               markerfacecolor=COL["R2"], markeredgecolor="white", markeredgewidth=0.65,
               label="Fixed 15 (R2)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=7.4, columnspacing=1.8, handletextpad=0.55)

    out_df = pd.DataFrame(
        plot_rows,
        columns=[
            "panel", "retention_pct", "k_fixed15", "strategy", "density",
            "original_gain_pp", "original_gain_pp_lo", "original_gain_pp_hi",
            "fixed15_gain_pp", "fixed15_gain_pp_lo", "fixed15_gain_pp_hi",
        ],
    )
    assert len(out_df) == 16
    out_df.to_csv(SUP / "FigureS6_source.tsv", sep="\t", index=False, float_format="%.12g")

    export(fig, "FigureS6")


if __name__ == "__main__":
    make_figure_s5()
    make_figure_s6()
