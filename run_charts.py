# python3 run_charts.py    draw benchmarks/*.png from the results that the other programs saved
#
# Needs matplotlib: pip install matplotlib

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.path import Path as Outline
from matplotlib.patches import PathPatch

RESULTS_DIR = Path("benchmarks")
PAPER = "#fbfaf8"
INK = "#1f1d2b"
SOFT_INK = "#6b6878"
HAIRLINE = "#e8e5df"
FADED = "#b9b5c3"
COLORS = {"raft": "#5b5bd6", "pbft": "#f2694b"}
NAMES = {"raft": "Raft", "pbft": "PBFT"}
RIVALS = {"graft": "GRaft", "etcd": "etcd", "zookeeper": "ZooKeeper"}
FONTS = ["Lato", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]
WIDTH = 10
DOTS_PER_INCH = 200
MARGIN = 0.065


def round_levels(highest) -> list:
    step = next(step for step in (10, 20, 50, 100, 200, 500, 1000) if highest <= 2.4 * step)

    return [level for level in (0, step, 2 * step) if level <= 1.1 * highest]


def load_results(name):
    return json.loads((RESULTS_DIR / f"{name}.json").read_text())


def new_figure(height, title, subtitle, note):
    figure = plt.figure(figsize=(WIDTH, height), facecolor=PAPER)
    figure.text(MARGIN, 1 - 0.42 / height, title, fontsize=21, fontweight="bold", color=INK, va="center")
    figure.text(MARGIN, 1 - 0.82 / height, subtitle, fontsize=12.5, color=SOFT_INK, va="center")
    figure.text(MARGIN, 0.24 / height, note, fontsize=9.5, color=SOFT_INK, va="center")

    return figure


def add_plot(figure, bottom, top, left=MARGIN, right=1 - MARGIN):
    height = figure.get_figheight()
    axes = figure.add_axes((left, bottom / height, right - left, (top - bottom) / height), facecolor=PAPER)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(FADED)
    axes.tick_params(length=0, labelsize=11, labelcolor=SOFT_INK, pad=7)
    axes.set_axisbelow(True)

    return axes


def add_level_lines(axes, levels):
    axes.set_yticks(levels)
    axes.grid(axis="y", color=HAIRLINE, linewidth=1)


def draw_column(axes, center, height, width, color):
    if height == 0:
        return

    points_wide = axes.transData.transform([(0, 0), (width, 0)])
    points_high = axes.transData.transform([(0, 0), (0, height)])
    radius = min(8.0, (points_high[1, 1] - points_high[0, 1]))
    across = width * radius / (points_wide[1, 0] - points_wide[0, 0])
    up = height * radius / (points_high[1, 1] - points_high[0, 1])
    left, right = center - width / 2, center + width / 2
    corners = [(left, 0), (left, height - up), (left, height), (left + across, height), (right - across, height), (right, height), (right, height - up), (right, 0), (left, 0)]
    steps = [Outline.MOVETO, Outline.LINETO, Outline.CURVE3, Outline.CURVE3, Outline.LINETO, Outline.CURVE3, Outline.CURVE3, Outline.LINETO, Outline.CLOSEPOLY]
    axes.add_patch(PathPatch(Outline(corners, steps), facecolor=color, linewidth=0))


def save(figure, name):
    path = RESULTS_DIR / f"{name}.png"
    figure.savefig(path, dpi=DOTS_PER_INCH, facecolor=PAPER)
    plt.close(figure)
    print(f"drew {path}")


def draw_steady():
    before = load_results("pbft_http_before_status_messages")["steady"]
    after = load_results("pbft_http")["steady"]
    stalled_after = 1 + max(second for second, count in enumerate(before) if count > 0)
    figure = new_figure(
        5.4,
        "From total stall to steady",
        "Writes finished each second by a 4-node PBFT cluster with 16 clients writing non-stop",
        "Before: nodes kept resending every message since the last checkpoint. After: they send only what another node is missing.",
    )
    axes = add_plot(figure, 1.0, 4.2, right=0.83)
    seconds = [second + 0.5 for second in range(len(after))]
    axes.set_xlim(0, len(after))
    axes.set_ylim(0, 1.1 * max(after + before))
    add_level_lines(axes, round_levels(max(after)))
    axes.fill_between(seconds, after, color=COLORS["pbft"], alpha=0.1, linewidth=0)

    for values, color, name, number, lift in (
        (after, COLORS["pbft"], "After the fix", f"{sum(after) / len(after):.0f} writes/s on average", 5),
        (before, FADED, "Before", f"nothing after {stalled_after} seconds", 22),
    ):
        axes.plot(seconds, values, color=color, linewidth=3, solid_capstyle="round", solid_joinstyle="round", clip_on=False)
        axes.plot(seconds[-1], values[-1], "o", color=color, markersize=9, markeredgecolor=PAPER, markeredgewidth=2, clip_on=False)
        axes.annotate(name, (seconds[-1], values[-1]), (14, lift), textcoords="offset points", fontsize=13, fontweight="bold", color=INK)
        axes.annotate(number, (seconds[-1], values[-1]), (14, lift - 16), textcoords="offset points", fontsize=10.5, color=SOFT_INK)

    axes.set_xticks([0, 5, 10, 15, 20], ["0 s", "5 s", "10 s", "15 s", "20 s"])
    save(figure, "steady")


def draw_failover():
    figure = new_figure(
        6.6,
        "Kill the leader, and the cluster heals itself",
        "Writes finished each second with 16 clients writing non-stop. Nobody steps in to repair it.",
        "Times are the median of 5 kills. Raft stays slower here because these clients keep asking the dead leader first.",
    )

    failovers = {protocol: load_results(f"{protocol}_http")["failover"] for protocol in ("raft", "pbft")}

    for position, (protocol, failover) in enumerate(failovers.items()):
        answers, killed_after = failover["answers_in_each_second"], failover["killed_after"]
        median = sorted(failover["seconds"])[len(failover["seconds"]) // 2]
        bottom = 3.45 - 2.5 * position
        axes = add_plot(figure, bottom, bottom + 1.55)
        axes.set_xlim(0, len(answers))
        top = 1.1 * max(answers)
        axes.set_ylim(0, top)
        add_level_lines(axes, round_levels(max(answers)))

        for second, count in enumerate(answers):
            draw_column(axes, second + 0.5, count, 0.72, COLORS[protocol])

        axes.axvline(killed_after, color=INK, linewidth=1.5, linestyle=(0, (4, 3)), ymax=1.12, clip_on=False)
        axes.annotate("leader killed", (killed_after, top), (7, 13), textcoords="offset points", fontsize=11, color=INK, va="center")
        axes.text(0, 1.29 * top, NAMES[protocol], fontsize=14, fontweight="bold", color=INK, va="center")
        axes.text(0.95, 1.29 * top, f"writes again after {median:.1f} s", fontsize=12, color=SOFT_INK, va="center")
        axes.set_xticks([0, 5, 10, 15], ["0 s", "5 s", "10 s", "15 s"])

    save(figure, "failover")


def writes_per_second(name) -> dict:
    return {row["clients"]: row["per_second"] for row in load_results(name)["load"] if row["operation"] == "write"}


def draw_pairs(name, title, subtitle, note, pairs):
    figure = new_figure(5.4, title, subtitle, note)
    axes = add_plot(figure, 1.0, 4.0)
    client_counts = list(pairs[0][2])
    axes.set_xlim(-0.5, len(client_counts) - 0.5)
    axes.set_ylim(0, 1.12 * max(value for _, _, speeds in pairs for value in speeds.values()))
    axes.set_yticks([])

    for position, (label, color, speeds) in enumerate(pairs):
        figure.text(MARGIN + 0.1 * position, 4.27 / 5.4, "\u25cf", fontsize=14, color=color, va="center")
        figure.text(MARGIN + 0.02 + 0.1 * position, 4.27 / 5.4, label, fontsize=12.5, color=INK, va="center")

        for group, clients in enumerate(client_counts):
            center, value = group - 0.13 + 0.26 * position, speeds[clients]
            draw_column(axes, center, value, 0.235, color)
            axes.annotate(f"{value:,.0f}", (center, value), (0, 6), textcoords="offset points", ha="center", fontsize=14, fontweight="bold", color=INK)

    axes.set_xticks(range(len(client_counts)), [f"{count} client{'s' if count > 1 else ''}" for count in client_counts], fontsize=12.5)
    save(figure, name)


def draw_speed():
    draw_pairs(
        "speed",
        "What surviving a liar costs",
        "Writes per second. Raft survives crashed nodes. PBFT also survives nodes that lie.",
        "Raft with 3 nodes, PBFT with 4, all on one 2-core laptop, every write saved to disk before it counts.",
        [(NAMES[protocol], COLORS[protocol], writes_per_second(f"{protocol}_http")) for protocol in NAMES],
    )


def draw_speedup():
    before, after = writes_per_second("raft_http_before_speedup"), writes_per_second("raft_http")
    busiest = max(after)
    draw_pairs(
        "speedup",
        f"{after[busiest] / before[busiest]:.1f} times more writes, same laptop",
        "Writes per second of a 3-node Raft cluster",
        "Before: nodes slept between steps and opened a connection per message. After: they wake when work arrives.",
        [("Before", FADED, before), ("After", COLORS["raft"], after)],
    )


def draw_race():
    race = load_results("race")
    writes = {system: next(row["per_second"] for row in race[system]["load"] if (row["operation"], row["clients"]) == ("write", 64)) for system in RIVALS}
    recovery = {system: sorted(race[system]["failover_seconds"])[len(race[system]["failover_seconds"]) // 2] for system in RIVALS}
    panels = [("Writes per second, higher is better", writes, "{:,.0f}"), ("Seconds to recover from a killed leader, lower is better", recovery, "{:.1f} s")]
    figure = new_figure(
        5.4,
        "Python against the professionals",
        "GRaft, etcd and ZooKeeper with 3 nodes each, 64 clients, on the same 2-core laptop",
        "Default settings. GRaft suspects a dead leader sooner than etcd. With equal timeouts the two recover about equally fast.",
    )

    for position, (label, values, form) in enumerate(panels):
        left = MARGIN + 0.45 * position
        axes = add_plot(figure, 1.0, 3.9, left, left + 0.42)
        figure.text(left, 4.2 / 5.4, label, fontsize=11.5, color=INK, va="center")
        axes.set_xlim(-0.5, len(RIVALS) - 0.5)
        axes.set_ylim(0, 1.15 * max(values.values()))
        axes.set_yticks([])

        for place, (system, value) in enumerate(values.items()):
            draw_column(axes, place, value, 0.62, COLORS["raft"] if system == "graft" else FADED)
            axes.annotate(form.format(value), (place, value), (0, 6), textcoords="offset points", ha="center", fontsize=14, fontweight="bold", color=INK)

        axes.set_xticks(range(len(RIVALS)), RIVALS.values(), fontsize=12.5)

    save(figure, "race")


def draw_byzantine():
    shown = (("raft", 1), ("pbft", 1), ("pbft", 2))
    cases = {(case["protocol"], case["liars"]): case for case in load_results("byzantine") if case["lie"] == "answers"}
    figure = new_figure(
        5.4,
        "One node lies. Who notices?",
        "Share of answers that were made up by the lying nodes and accepted by a client",
        "6 clients for 10 seconds. A PBFT client waits for 2 matching signed answers. A Raft client believes the node it asked, and a liar answers fastest.",
    )
    axes = add_plot(figure, 1.25, 4.1)
    axes.set_xlim(-0.5, len(shown) - 0.5)
    axes.set_ylim(0, 112)
    axes.set_yticks([])
    labels = []

    for place, (protocol, liars) in enumerate(shown):
        case = cases[protocol, liars]
        share = 100 * case["made_up"] / case["answers"]
        draw_column(axes, place, share, 0.5, COLORS[protocol])
        axes.annotate(f"{share:.0f}%", (place, share), (0, 7), textcoords="offset points", ha="center", fontsize=20, fontweight="bold", color=INK)
        labels.append(f"{NAMES[protocol]}\n{liars} of {case['nodes']} nodes lying")

    axes.set_xticks(range(len(shown)), labels, fontsize=12.5)
    save(figure, "byzantine")


def main():
    plt.rcParams["font.family"] = [font for font in FONTS if font in matplotlib.font_manager.get_font_names()]
    draw_steady()
    draw_failover()
    draw_speed()
    draw_speedup()
    draw_race()
    draw_byzantine()


if __name__ == "__main__":
    main()
