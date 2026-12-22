"""Plot pooled FSR and penalized turns for completed evaluations during Epoch 1."""

import argparse
import base64
import csv
import hashlib
import io
import json
from itertools import product
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parents[1]
POINTS = ("p000", "p020", "p040", "p060", "p080", "p100")
METHODS = {
    "dreamskill": "DreamSkill",
    "full_history": "Full History",
    "skillnet_dsh": "SkillNet-DSH",
    "autoskill": "AutoSkill",
}
NUM = "turn1_personalization_passed_items"
DEN = "turn1_personalization_applicable_items"
NAMES = (
    "method",
    "alias",
    "level",
    "point",
    "status",
    "planned",
    "scored",
    "turn1_scored",
    "first_judge",
    "turns_judge",
    "penalized_turns",
    NUM,
    DEN,
)
WIDTH = 7.7 / 2.54 * 72
# Keep the cost-performance panel size. Shift 3.25 pt of the left margin
# into the gap for the Turns labels without moving the right panel.
SIDE = (WIDTH - 12.5 - 8.5 - 1.75) / 2
LEFT, GAP = 12.5 - 3.25, 8.5 + 3.25
BOTTOM = 35
HEIGHT = BOTTOM + SIDE + 15
INK = "#12244D"


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(source):
    raw = source.read_bytes()
    data = {}
    users = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        u, m, p = row["alias"], row["method"], row["point"]
        if p not in POINTS:
            continue
        key = (u, m, p)
        if key in data:
            raise ValueError(f"Duplicate measurement {key}")
        info = (row["level"], int(row["planned"]))
        if users.setdefault(u, info) != info:
            raise ValueError(f"Different evaluation sets for {u}")
        if row["status"] == "completed":
            if int(row["scored"]) != info[1] or int(row["turn1_scored"]) != info[1]:
                raise ValueError(f"Missing first-response scores for {key}")
            judge = "DeepSeek High" if p in ("p000", "p100") else "Qwen4 High"
            if row["turns_judge"] != judge or int(row["penalized_turns"]) < info[1]:
                raise ValueError(f"Inconsistent turns for {key}")
            if row["first_judge"] != "Qwen4 High" or not 0 <= int(row[NUM]) <= int(
                row[DEN]
            ):
                raise ValueError(f"Inconsistent scoring for {key}")
        data[key] = {k: row[k] for k in NAMES}
    if len(users) != 9 or set(data) != set(product(users, METHODS, POINTS)):
        raise ValueError(
            "Expected all first-epoch checkpoints, including unfinished rows"
        )
    for u in users:
        baseline = {
            tuple(data[u, m, "p000"][k] for k in (NUM, DEN, "penalized_turns"))
            for m in METHODS
        }
        if len(baseline) != 1:
            raise ValueError(f"Current Session differs across methods for {u}")
    return data, users, hashlib.sha256(raw).hexdigest()


def aggregate(data, users):
    results = []
    cohorts = {m: {} for m in METHODS}
    for method in METHODS:
        for p in POINTS:
            selected = sorted(
                u for u in users if data[u, method, p]["status"] == "completed"
            )
            cohorts[method][p] = selected
            rows = [data[u, method, p] for u in selected]
            passed = sum(int(r[NUM]) for r in rows)
            total = sum(int(r[DEN]) for r in rows)
            if total == 0:
                raise ValueError(f"No applicable personalization items at {method} {p}")
            sessions = sum(int(r["scored"]) for r in rows)
            penalized = sum(int(r["penalized_turns"]) for r in rows)
            results.append(
                dict(
                    panel="A",
                    method=METHODS[method],
                    point=p,
                    x=int(p[1:]),
                    n_users=len(selected),
                    sessions=sessions,
                    passed=passed,
                    applicable=total,
                    fsr_pct=100 * passed / total,
                    penalized_turns=penalized,
                    turns=penalized / sessions,
                    first_judge=rows[0]["first_judge"],
                    turns_judge=rows[0]["turns_judge"],
                )
            )
    return results, cohorts


STYLES = {
    "dreamskill": dict(
        color="#F07FB3", marker="*", ms=6.5, mew=0.39, mec="white", lw=1.32, zorder=6
    ),
    "full_history": dict(
        color="#2B76C2",
        marker="o",
        ms=3.6,
        mfc="white",
        mew=0.72,
        lw=1.02,
        ls=(0, (4.5, 1.9)),
        zorder=4,
    ),
    "skillnet_dsh": dict(
        color="#148478",
        marker="^",
        ms=4.0,
        mfc="#BFE8DE",
        mew=0.62,
        lw=1.05,
        ls=(0, (2.1, 1.4)),
        zorder=3,
    ),
    "autoskill": dict(
        color="#A36B09",
        marker="s",
        ms=3.25,
        mfc="#FFF6CF",
        mew=0.65,
        lw=1.02,
        ls=(0, (1, 1.35)),
        zorder=2,
    ),
}


def style():
    for family in ("Times New Roman", "Liberation Serif", "STIXGeneral"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
            break
        except ValueError:
            continue
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 7,
            "text.color": INK,
            "axes.labelcolor": "black",
            "axes.edgecolor": "black",
            "axes.linewidth": 0.45,
            "axes.axisbelow": True,
            "xtick.major.width": 0.45,
            "ytick.major.width": 0.45,
            "grid.color": "#A9BAD6",
            "grid.linewidth": 0.36,
            "grid.linestyle": (0, (5.5, 4.5)),
            "grid.alpha": 0.35,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "evo9-fsr",
            "legend.frameon": False,
            "legend.borderpad": 0,
            "legend.borderaxespad": 0,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def draw_metric(ax, rows, metric):
    fsr = metric == "fsr_pct"
    ax.tick_params(labelsize=6.4, pad=1.8, length=2)
    ax.tick_params(axis="y", direction="in", pad=1.75)
    ax.set_ylim((0, 65) if fsr else (2.42, 5.08))
    ax.set_yticks(range(0, 61, 10) if fsr else [2.5, 3, 3.5, 4, 4.5, 5])
    ax.set_xlim(-6.8, 106.8)
    ax.set_xticks(range(0, 101, 20))
    ax.grid()

    starts = {r[metric] for r in rows if r["x"] == 0}
    if len(starts) != 1:
        raise ValueError(f"Expected a shared Current Session score for {metric}")
    (baseline,) = starts
    ax.axhline(
        baseline,
        color="#87898E",
        lw=0.85,
        ls=(0, (3.6, 2.3)),
        zorder=1.8,
        gid=f"current-session-{metric}",
    )
    displayed = f"{baseline:.1f}%" if fsr else f"{baseline:.2f}"
    ax.annotate(
        f"Current Session ({displayed})",
        (100, baseline),
        xytext=(1.6, -3.8 if fsr else 3.1),
        textcoords="offset points",
        ha="right",
        va="top" if fsr else "bottom",
        color="#575A61",
        fontsize=6.2,
    )
    ax.plot(
        [0], [baseline], marker="o", ms=4.4, mec="white", mew=0.5, color=INK, zorder=7
    )
    low, high = ax.get_ylim()
    for method, label in METHODS.items():
        curve = [r for r in rows if r["method"] == label]
        xs, ys = zip(*((r["x"], r[metric]) for r in curve))
        if max(ys) >= high or min(ys) <= low:
            raise ValueError(f"Check {metric} limits before exporting")
        ax.plot(xs, ys, markevery=(1, 1), **STYLES[method])
        if method == "dreamskill":
            ax.annotate(
                f"{ys[-1]:.1f}" if fsr else f"{ys[-1]:.2f}",
                (xs[-1], ys[-1]),
                xytext=(1.8, 4.1 if fsr else -4.1),
                textcoords="offset points",
                ha="right",
                va="bottom" if fsr else "top",
                fontsize=6.7,
                weight="bold",
                color="#af155c",
            )


def plot(rows, out):
    style()
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=288)
    panels = (("fsr_pct", "(a) First-turn satisfaction (%)"), ("turns", "(b) Turns"))
    for i, (metric, title) in enumerate(panels):
        left = LEFT + i * (SIDE + GAP)
        ax = fig.add_axes([left / WIDTH, BOTTOM / HEIGHT, SIDE / WIDTH, SIDE / HEIGHT])
        ax.set_box_aspect(1)
        draw_metric(ax, rows, metric)
        mid = (left + SIDE / 2) / WIDTH
        fig.text(
            mid,
            18 / HEIGHT,
            "Learning Progress (%)",
            ha="center",
            va="center",
            fontsize=7,
            color="black",
        )
        fig.text(
            mid,
            5.75 / HEIGHT,
            title,
            ha="center",
            va="center",
            fontsize=7.5,
            weight="bold",
            color="black",
        )
    handles = [Line2D([], [], label=label, **STYLES[m]) for m, label in METHODS.items()]
    leg = fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 1 - 5.5 / HEIGHT),
        ncols=4,
        handlelength=1.7,
        handletextpad=0.32,
        columnspacing=0.83,
        fontsize=6.4,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    artists = [leg, *fig.texts]
    for axis in fig.axes:
        box = axis.get_window_extent(renderer)
        if abs(box.width - box.height) > 1e-6:
            raise ValueError("Expected square plotting areas")
        artists.extend([*axis.get_xticklabels(), *axis.get_yticklabels(), *axis.texts])
    for obj in artists:
        if not fig.bbox.contains(
            *obj.get_window_extent(renderer).p0
        ) or not fig.bbox.contains(*obj.get_window_extent(renderer).p1):
            raise ValueError(f"Outside page: {obj}")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(
            out / f"evolving_dynamics.{ext}",
            dpi=480,
            metadata={"Title": "First-turn satisfaction and Turns during Epoch 1"},
        )
    positions = [
        [axis.transData.transform((tick, 0))[0] / fig.bbox.width for axis in fig.axes]
        for tick in fig.axes[0].get_xticks()
    ]
    plt.close(fig)
    return positions


def preview(rows, positions, svg):
    colors = {label: STYLES[m]["color"] for m, label in METHODS.items()}
    points = []
    for p in POINTS:
        subset = [r for r in rows if r["point"] == p]
        first = subset[0]
        tag = f"Epoch 1 · {first['x']}%"
        points.append(
            dict(
                tag=tag,
                judge=first["turns_judge"],
                x=positions[len(points)],
                values=[
                    dict(
                        name=r["method"],
                        users=r["n_users"],
                        sessions=r["sessions"],
                        color=colors[r["method"]],
                        value=r["fsr_pct"],
                        turns=r["turns"],
                        penalized=r["penalized_turns"],
                        num=r["passed"],
                        den=r["applicable"],
                    )
                    for r in subset
                ],
            )
        )
    return dict(image=base64.b64encode(svg.read_bytes()).decode(), points=points)


def coverage_note(rows, total):
    exceptions = {}
    for row in rows:
        if row["n_users"] == total:
            continue
        where = f"{row['x']}\\%"
        exceptions.setdefault(row["method"], []).append(f"{row['n_users']} at {where}")
    note = f"Each point pools all completed evaluations for that method. All {total} users contribute"
    if not exceptions:
        return note + " at every checkpoint."
    return (
        note
        + " except for "
        + " and ".join(
            f"{name} ({' and '.join(labels)})" for name, labels in exceptions.items()
        )
        + "."
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--source", type=Path, default=HERE / "runs/deepseek/evo9-1221/progress.csv"
    )
    cli.add_argument("--output", type=Path, default=HERE / "figures/evo9-1221")
    args = cli.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    data, users, sha = load(args.source)
    rows, cohorts = aggregate(data, users)
    table(out / "fsr_input.csv", list(data.values()))
    table(out / "evolving_dynamics.csv", rows)
    positions = plot(rows, out)
    view = preview(rows, positions, out / "evolving_dynamics.svg")
    template = Path(__file__).with_name("fsr_view.html").read_text()
    (out / "index.html").write_text(
        template.replace("__SOURCE__", json.dumps(view, ensure_ascii=False))
    )
    note = coverage_note(rows, len(users))
    print(note)
    caption = (
        r"\begin{figure}[!htb]"
        "\n"
        r"  \centering"
        "\n"
        r"  \includegraphics[width=\columnwidth]{figures/evolving_dynamics.pdf}"
        "\n"
        r"  \caption{\textbf{First-turn satisfaction and Turns during the first learning epoch.} "
        r"Dashed gray lines mark Current Session. "
        r"Qwen4 High evaluates first-turn satisfaction at all checkpoints. Turns use DeepSeek High at 0\% and 100\% "
        r"and Qwen4 High at intermediate checkpoints. "
        f"{note}}}"
        "\n"
        r"  \label{fig:evolving-dynamics}"
        "\n"
        r"\end{figure}"
        "\n"
    )
    (out / "evolving_dynamics.tex").write_text(caption)
    audit = dict(
        input_sha256=sha,
        people=users,
        cohorts=cohorts,
        excluded=[
            {k: r[k] for k in ("alias", "method", "point", "status")}
            for r in data.values()
            if r["status"] != "completed"
        ],
    )
    (out / "coverage.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
