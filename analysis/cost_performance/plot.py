"""Export the main and appendix figures separately at the native ACL column width."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, StrMethodFormatter

HERE = Path(__file__).resolve().parent
# The manuscript's intro.drawio supplies the two workflow colors and ink.
INK, AXIS, RULE = "#12244D", "#000000", "#A9BAD6"
BLUE, FIELD = "#2B82CF", "#EAF2FF"
PINK, PINK_TEXT, PINK_FILL = "#BB7090", "#82294F", "#FCF3F8"
STAR, STAR_EDGE = "#FFD332", "#965F0B"
PHASES = [
    ("learning_answer", "Learning responses", "#CEDFF6", "#718FAE", None),
    ("learning_update", "Updates", "#F3CFDF", PINK, "////"),
    ("terminal", "Test", BLUE, "#29568F", None),
]
WIDTH = (16 - 0.6) / 2 / 2.54 * 72  # PDF points, 7.7 cm wide.


def get_data():
    with (HERE / "metrics.csv").open(encoding="utf-8") as fp:
        rows = [
            r
            for r in csv.DictReader(fp)
            if r["backbone"] == "deepseek" and r["level"] == "All"
        ]
    if len(rows) != 10 or len({r["method"] for r in rows}) != len(rows):
        raise ValueError("The ten complete method rows are required.")
    data = []
    for r in rows:
        if any(int(r[k]) for k in ("unknown_outcomes", "missing_usage")):
            raise ValueError("Missing token usage for " + r["method"])
        if (
            int(r["users"]),
            int(r["learning_sessions"]),
            int(r["terminal_sessions"]),
        ) != (30, 882, 213):
            raise ValueError("The figure expects the paired 30-person schedule.")
        total = int(r["recorded_tokens"])
        if (
            sum(int(r[k]) for k, *_ in PHASES) != total
            or int(r["pa_input"]) + int(r["pa_output"]) != total
        ):
            raise ValueError("Inconsistent phase totals.")
        unit = int(r["users"]) * 1e6
        data.append(
            dict(
                method=r["method"],
                cost=total / unit,
                score=100 * int(r["first_met"]) / int(r["first_applicable"]),
                **{k: int(r[k]) / unit for k, *_ in PHASES},
            )
        )
    return sorted(data, key=lambda x: (x["cost"], -x["score"]))


def style():
    for family in ["Times New Roman", "Liberation Serif", "STIXGeneral"]:
        try:
            font_manager.findfont(family, fallback_to_default=False)
            break
        except ValueError:
            pass
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 8.0,
            "font.weight": "normal",
            "text.color": INK,
            "axes.labelcolor": AXIS,
            "axes.titlecolor": AXIS,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.45,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.spines.bottom": True,
            "axes.spines.left": True,
            "axes.axisbelow": True,
            "axes.labelsize": 8.8,
            "axes.labelweight": "normal",
            "axes.labelpad": 4,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.major.pad": 2.8,
            "ytick.major.pad": 2.8,
            "xtick.major.width": 0.45,
            "ytick.major.width": 0.45,
            "grid.color": RULE,
            "grid.linewidth": 0.36,
            "grid.linestyle": (0, (5.5, 4.5)),
            "grid.alpha": 0.27,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "dreamskill-6.4",
            "pdf.use14corefonts": False,
            "hatch.linewidth": 0.35,
            "legend.frameon": False,
            "legend.borderaxespad": 0,
            "legend.borderpad": 0,
            "legend.labelspacing": 0.25,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def pareto(data):
    return [
        r
        for r in data
        if not any(
            s["cost"] <= r["cost"]
            and s["score"] >= r["score"]
            and (s["cost"] < r["cost"] or s["score"] > r["score"])
            for s in data
        )
    ]


def scatter(ax, data):
    ax.set_xscale("log")
    ax.set_xlim(0.38, 8.5)
    ax.set_ylim(0, 72)
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_yticks(range(0, 71, 10))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="both")
    ax.set_xlabel("PA tokens per user (millions, log scale)")
    ax.set_ylabel("First-turn satisfaction rate (%)")
    frontier = pareto(data)
    costs = [r["cost"] for r in frontier]
    scores = [r["score"] for r in frontier]
    ax.fill_between(
        costs + [ax.get_xlim()[1]],
        scores + [scores[-1]],
        facecolor=FIELD,
        edgecolor="none",
        zorder=0,
    )
    ax.plot(
        costs,
        scores,
        linewidth=1.35,
        color=PINK,
        linestyle=(0, (3, 1.6)),
        zorder=1.7,
    )
    # Point offsets adjust the lettering only. All positions come from the CSV.
    placement = {
        "Current Session": (1.5, -13, "left"),
        "SkillOpt-Sleep": (15, -9, "left"),
        "Agentic RAG": (-47.5, 17, "left"),
        "Mem0": (15, 3, "left"),
        "DreamSkill": (9, 5, "left"),
        "Naive RAG": (7, 4, "left"),
        "AutoSkill": (7, -0.1, "left"),
        "SkillNet-DSH": (0, 10, "center"),
        "Full History": (3, -12, "center"),
        "A-MEM": (-1.5, 12, "center"),
    }
    annotations = []
    for r in data:
        name = r["method"]
        ours = name == "DreamSkill"
        at = r["cost"], r["score"]
        if ours:
            ax.plot(
                *at,
                marker="*",
                markersize=12.3,
                color=STAR,
                markeredgecolor=STAR_EDGE,
                markeredgewidth=0.72,
                zorder=4,
            )
        elif r in frontier:
            ax.plot(
                *at,
                marker="o",
                markersize=5.7,
                markerfacecolor=PINK_FILL,
                markeredgecolor=PINK,
                markeredgewidth=1.35,
                zorder=4,
            )
        else:
            ax.plot(
                *at,
                marker="o",
                markersize=5.7,
                markerfacecolor=BLUE,
                markeredgecolor="white",
                markeredgewidth=0.58,
                zorder=4,
            )
        dx, dy, ha = placement[name]
        leader = None
        if max(abs(dx), abs(dy)) >= 10:
            leader = dict(
                arrowstyle="-",
                color=PINK if r in frontier else "#718FAE",
                lw=0.55,
                shrinkA=1,
                shrinkB=3.3,
            )
        label = name + (f"  {r['score']:.2f}%" if ours else "")
        annotations.append(
            ax.annotate(
                label,
                at,
                (dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                color=PINK_TEXT if r in frontier else INK,
                fontsize=8.65 if ours else 7.85,
                weight="bold" if r in frontier else "normal",
                arrowprops=leader,
                bbox=dict(
                    facecolor="white"
                    if name in {"Agentic RAG", "DreamSkill"}
                    else FIELD,
                    edgecolor="none",
                    pad=0.6,
                ),
                zorder=3,
            )
        )
    return annotations


def breakdown(ax, data):
    ax.set_xlim(0, 7.65)
    ax.set_ylim(len(data) - 0.5, -0.5)
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax.set_yticks(range(len(data)), [r["method"] for r in data])
    ax.tick_params(axis="y", length=0, pad=3.5)
    ax.grid(axis="x")
    ax.set_xlabel("PA tokens per user (millions)")
    for i, (r, tick) in enumerate(zip(data, ax.get_yticklabels(), strict=True)):
        ours = r["method"] == "DreamSkill"
        tick.set_fontsize(8.0)
        if ours:
            tick.set_fontweight("bold")
        left = 0
        for key, _, fill, edge, hatch in PHASES:
            if r[key]:
                ax.barh(
                    i,
                    r[key],
                    height=0.62,
                    left=left,
                    fc=fill,
                    ec=edge,
                    hatch=hatch,
                    linewidth=0.55,
                    zorder=2,
                )
                left += r[key]
        ax.annotate(
            f"{r['cost']:.2f}",
            (left, i),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.0,
            color=PINK_TEXT if ours else INK,
            weight="bold" if ours else "normal",
        )


def save(fig, name, title):
    file = HERE / name
    fig.savefig(
        file.with_suffix(".pdf"), metadata={"CreationDate": None, "Title": title}
    )
    fig.savefig(file.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(file.with_suffix(".png"), dpi=420)
    plt.close(fig)


def main_figure(data):
    height = 158
    fig = plt.figure(figsize=(WIDTH / 72, height / 72), dpi=160)
    ax = fig.add_axes([29 / WIDTH, 29 / height, (WIDTH - 33) / WIDTH, 125 / height])
    labels = scatter(ax, data)
    legend = ax.legend(
        handles=[
            Line2D(
                [],
                [],
                ls=(0, (3, 1.7)),
                color=PINK,
                marker="o",
                markerfacecolor=PINK_FILL,
                markersize=4,
                lw=1,
                label="Pareto frontier",
            ),
            Line2D(
                [],
                [],
                ls="none",
                color=BLUE,
                marker="o",
                markersize=4.3,
                label="Other methods",
            ),
        ],
        loc="lower right",
        bbox_to_anchor=(0.985, 0.022),
        ncols=1,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="#BDCCDF",
        framealpha=1,
        borderpad=0.38,
        handlelength=1.55,
        handletextpad=0.4,
        columnspacing=1.15,
        prop={"weight": "bold", "size": 7.55},
    )
    legend.get_frame().set_linewidth(0.6)
    legend.get_texts()[0].set_color(PINK_TEXT)
    fig.canvas.draw()
    boxes = [
        mpl.text.Text.get_window_extent(t, fig.canvas.get_renderer()) for t in labels
    ]
    if any(box.overlaps(prev) for i, box in enumerate(boxes) for prev in boxes[:i]):
        raise ValueError("Overlapping scatter labels")
    save(fig, "cost_performance", "DeepSeek cost and performance")


def appendix_figure(data):
    height = 157
    fig = plt.figure(figsize=(WIDTH / 72, height / 72), dpi=160)
    ax = fig.add_axes([57 / WIDTH, 29 / height, (WIDTH - 60) / WIDTH, 110 / height])
    breakdown(ax, data)
    fig.legend(
        handles=[
            Patch(facecolor=f, edgecolor=e, lw=0.6, hatch=h, label=title)
            for _, title, f, e, h in PHASES
        ],
        loc="center",
        bbox_to_anchor=(0.5, 150 / height),
        ncols=3,
        handlelength=1.25,
        handletextpad=0.38,
        columnspacing=1.0,
        prop={"weight": "bold", "size": 7.85},
    )
    save(fig, "token_breakdown", "DeepSeek token use by stage")


if __name__ == "__main__":
    style()
    data = get_data()
    main_figure(data)
    appendix_figure(data)
    print("Frontier:", [r["method"] for r in pareto(data)])
