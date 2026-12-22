"""Draw the two RQ3 panels together at the final ACL column width."""

from plot import (
    AXIS,
    INK,
    PHASES,
    PINK_TEXT,
    WIDTH,
    get_data,
    pareto,
    save,
    style,
)
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, StrMethodFormatter
from matplotlib.text import Text


BOTTOM = 35
LEFT = 12.5
GAP = 8.5
SIDE = (WIDTH - LEFT - GAP - 1.75) / 2
HEIGHT = BOTTOM + SIDE + 15
LABEL_SIZE = 6.4
SKY = "#E1EFFF"
PALE_YELLOW = "#FFF6CF"
HIGHLIGHT = "#E94892"


def panel(fig, left):
    ax = fig.add_axes([left / WIDTH, BOTTOM / HEIGHT, SIDE / WIDTH, SIDE / HEIGHT])
    ax.set_box_aspect(1)
    ax.tick_params(labelsize=LABEL_SIZE, pad=1.8, length=2)
    return ax


def frontier_panel(ax, data):
    ax.set_xscale("log")
    ax.set_xlim(0.30, 9.6)
    ax.set_ylim(0, 80)
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid()
    # For each token budget, the step is the highest FSR of any affordable baseline.
    frontier = pareto([r for r in data if r["method"] != "DreamSkill"])
    x = [ax.get_xlim()[0], *(r["cost"] for r in frontier), ax.get_xlim()[1]]
    y = [0, *(r["score"] for r in frontier), frontier[-1]["score"]]
    ax.fill_between(
        x, y, ax.get_ylim()[1], step="post", facecolor=SKY, edgecolor="none", zorder=0
    )
    ax.step(x, y, where="post", color="#A7CBF0", lw=0.4, zorder=1.7)
    ax.text(
        0.045,
        0.95,
        "Best performance/cost",
        transform=ax.transAxes,
        va="top",
        fontsize=7,
        weight="bold",
        color=AXIS,
    )

    # Only the labels move. Coordinates are in points relative to the data.
    labels = {
        "Current Session": (4.25, -10, "left"),
        "SkillOpt-Sleep": (8, -6.6, "left"),
        "Agentic RAG": (-13, 12, "center"),
        "Mem0": (13, -3, "left"),
        "DreamSkill": (7.5, 0, "left"),
        "Naive RAG": (13.5, -4.5, "left"),
        "AutoSkill": (9, -3.8, "left"),
        "SkillNet-DSH": (-3, 11, "center"),
        "Full History": (3, -6.1, "center"),
        "A-MEM": (-4, 10, "center"),
    }
    annotations = []
    for r in data:
        name = r["method"]
        ours = name == "DreamSkill"
        point = (r["cost"], r["score"])
        ax.plot(
            *point,
            marker="*" if ours else "o",
            ms=11.4 if ours else 4.9,
            mfc=HIGHLIGHT if ours else PALE_YELLOW,
            mec="white" if ours else "black",
            mew=0.6 if ours else 0.3,
            zorder=4,
        )
        dx, dy, align = labels[name]
        leader = None
        if not ours and max(abs(dx), abs(dy)) > 7:
            leader = dict(
                arrowstyle="-",
                color="#718FAE",
                lw=0.48,
                shrinkA=0.8,
                shrinkB=2.9,
            )
        text = "Agentic\nRAG" if name == "Agentic RAG" else name
        annotations.append(
            ax.annotate(
                text,
                point,
                (dx, dy),
                textcoords="offset points",
                ha=align,
                va="center",
                color="#AF155C" if ours else INK,
                weight="bold" if ours else "normal",
                fontsize=7 if ours else LABEL_SIZE,
                linespacing=1.06,
                arrowprops=leader,
                zorder=3,
            )
        )
    return annotations


def phase_panel(ax, data):
    ax.set_xlim(0, 6.75)
    ax.set_ylim(len(data) - 0.5, -0.5)
    ax.set_xticks([0, 2, 4, 6])
    ax.set_yticks([])
    ax.grid(axis="x")
    for i, r in enumerate(data):
        ours = r["method"] == "DreamSkill"
        if ours:
            ax.axhspan(
                i - 0.5, i + 0.5, facecolor=PALE_YELLOW, edgecolor="none", zorder=0
            )
        # Use the clear space beside short bars and the pale first segment of long bars.
        name_inside = r["cost"] > 2
        left = 0
        for key, _, fill, edge, _ in PHASES:
            if r[key]:
                ax.barh(
                    i,
                    r[key],
                    height=0.74,
                    left=left,
                    fc=fill,
                    ec=edge,
                    linewidth=0.42,
                    zorder=2,
                )
                left += r[key]
        ax.text(
            0.12 if name_inside else 2.12,
            i,
            r["method"],
            ha="left",
            va="center",
            color=AXIS,
            fontsize=LABEL_SIZE,
            weight="bold" if ours else "normal",
        )
        inside = left > 6.45
        ax.text(
            6.45,
            i,
            f"{left:.2f}",
            ha="right",
            va="center",
            color="white" if inside else PINK_TEXT if ours else INK,
            fontsize=LABEL_SIZE,
            weight="bold" if ours or inside else "normal",
        )


def paired_figure():
    style()
    data = get_data()
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=288)
    a, b = panel(fig, LEFT), panel(fig, LEFT + SIDE + GAP)
    annotations = frontier_panel(a, data)
    phase_panel(b, data)
    for ax, title, xlabel in [
        (a, "(a) First-turn satisfaction (%)", "PA tokens (M, log scale)"),
        (b, "(b) Token use by stage", "PA tokens (M)"),
    ]:
        mid = ax.get_position().x0 + ax.get_position().width / 2
        fig.text(
            mid,
            5.75 / HEIGHT,
            title,
            ha="center",
            va="center",
            weight="bold",
            color=AXIS,
            fontsize=7.5,
        )
        fig.text(
            mid,
            18 / HEIGHT,
            xlabel,
            ha="center",
            va="center",
            color=AXIS,
            fontsize=7,
        )
    legend = fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                mfc=PALE_YELLOW,
                mec="black",
                mew=0.3,
                ms=4.4,
                ls="none",
                label="Baselines",
            ),
            *[
                Patch(facecolor=fill, edgecolor=edge, lw=0.5, label=label)
                for _, label, fill, edge, _ in PHASES
            ],
        ],
        loc="center",
        bbox_to_anchor=(0.5, 1 - 5.5 / HEIGHT),
        ncols=4,
        handlelength=1.28,
        handletextpad=0.32,
        columnspacing=0.75,
        fontsize=LABEL_SIZE,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [Text.get_window_extent(label, renderer) for label in annotations]
    for i, box in enumerate(boxes):
        for j, other in enumerate(boxes[:i]):
            if box.overlaps(other):
                raise ValueError(
                    f"Overlapping labels: {data[i]['method']} and {data[j]['method']}"
                )
    if not fig.bbox.fully_contains(*legend.get_window_extent(renderer).get_points()[0]):
        raise ValueError("Legend exceeds column width")
    save(
        fig,
        "cost_performance_pair",
        "Cost and performance on 30 users with DeepSeek-V4.1-Flash",
    )


if __name__ == "__main__":
    paired_figure()
