"""Plots built only from complete study results."""

from io import BytesIO

import numpy as np


def forest(tables):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    matplotlib.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    names = ["Feature-wise gate", "Attention", "DropEdge", "GraphMAE", "Focal loss"]
    fig, ax = plt.subplots(figsize=(7.1, 3.35))
    fig.subplots_adjust(left=0.21, right=0.805, top=0.83, bottom=0.21)
    ax.axvline(0, color="#576674", lw=0.85, ls="--")
    for i, row in enumerate(tables["contrasts"]):
        y = 4 - i
        color = "#006864" if i == 0 else "#213b55"
        for rep, marker, c in [(1, "o", "#6d92b5"), (2, "^", "#b46b2a")]:
            xs = [
                r["ap"]
                for r in tables["fold_differences"]
                if r["reference"] == "baseline"
                and r["repeat"] == rep
                and r["method"] == row["method"]
            ]
            ax.scatter(
                xs,
                y + (1 if rep == 1 else -1) * np.linspace(0.12, 0.33, 5),
                marker=marker,
                color=c,
                s=10,
                zorder=2,
                label=f"Repeat {rep}" if not i else None,
            )
        if row["ci_low"] is not None:
            ax.plot([row["ci_low"], row["ci_high"]], [y, y], color=color, lw=1.4)
        ax.scatter(
            [row["delta"]],
            [y],
            color=color,
            marker="D",
            s=20,
            zorder=3,
            label="Mean and 95% CI" if not i else None,
        )
        ax.text(
            1.11,
            y,
            f"{row['p_holm']:.3g}" if not row["note"] else "n/a",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="center",
        )
    ax.set_yticks(range(4, -1, -1), names)
    ax.tick_params(axis="y", length=0)
    ax.text(1.11, 1.05, "Holm p", transform=ax.transAxes, ha="center", weight="bold")
    ax.set_xlabel("Difference in average precision vs. reconstructed baseline")
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8)
    files = {}
    for fmt in ("pdf", "eps"):
        buf = BytesIO()
        fig.savefig(buf, format=fmt, dpi=300, bbox_inches="tight")
        files["paired_ap." + fmt] = buf.getvalue()
    plt.close(fig)
    return files
