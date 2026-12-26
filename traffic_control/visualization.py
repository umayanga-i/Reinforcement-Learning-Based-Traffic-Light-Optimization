"""Render the Phase 09 figures from saved tables using a headless backend."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import CONTROLLERS, SCENARIOS, number, read_csv

STYLES = {"fixed-time": ("#0072B2", "o", "Fixed-time"), "dqn": ("#D55E00", "s", "DQN")}
WAIT = "overall_mean_wait_s_per_inserted"


def visualize(analysis: Path, training: Path, output: Path, pdf: bool = False) -> None:
    files = [analysis / name for name in ("summary.csv", "pairs.csv", "comparison.csv")] + [training]
    summary, pairs, effects, episodes = map(read_csv, files)
    label = summary[0]["dataset"]
    if any(r["dataset"] != label for table in (summary, pairs, effects) for r in table):
        raise ValueError("Mixed analysis datasets")
    lookup = {(r["scenario"], r["metric"], r["controller"]): r for r in summary}
    effect_lookup = {(r["scenario"], r["metric"]): r for r in effects}
    output.mkdir(parents=True, exist_ok=True)
    names = []

    def save(fig, name, title, note):
        fig.suptitle(title, ha="left", x=.085, fontsize=15, fontweight="bold")
        fig.text(.085, .018, f"{label}   |   {note}", fontsize=8, color="#454545")
        fig.tight_layout(rect=(0, .065, 1, .96))
        for extension in (("png", "pdf") if pdf else ("png",)):
            path = output / f"{name}.{extension}"
            fig.savefig(path, dpi=320, facecolor="white")
            names.append(path.name)
        plt.close(fig)

    def controller_panel(ax, metric, scenarios):
        for j, controller in enumerate(CONTROLLERS):
            color, marker, legend = STYLES[controller]
            ax.plot([], [], color=color, marker=marker, ls="", label=legend)
            for i, cell in enumerate(scenarios):
                row = lookup[cell, metric, controller]
                x = i + (j-.5)*.25
                center = number(row["mean"])
                if center is None:
                    ax.text(x, .05+j*.06, "NA", transform=ax.get_xaxis_transform(),
                            ha="center", color=color, fontsize=8)
                    continue
                low, high = number(row["ci95_low"]), number(row["ci95_high"])
                if low is not None:
                    ax.vlines(x, low, high, color=color, lw=1.6)
                ax.plot(x, center, marker=marker, color=color)
        labels = [s.replace("-", "\n") + "\n" + "/".join(lookup[s, metric, c]["n"] for c in CONTROLLERS)
                  for s in scenarios]
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
        ax.set_xlim(-.5, len(labels)-.5)
        ax.set_ylabel(lookup[scenarios[0], metric, "dqn"]["unit"])
        ax.grid(axis="y", alpha=.2)

    note = "Mean across runs · 95% t intervals for n ≥ 2 · counts below labels: fixed-time/DQN"
    for name, metric, title in (
        ("overall_wait", WAIT, "Overall waiting time"),
        ("normal_wait", "normal_mean_wait_s_per_inserted", "Normal vehicle waiting time"),
        ("emergency_wait", "emergency_mean_wait_s_per_inserted", "Emergency vehicle waiting time"),
        ("overall_queue", "overall_mean_queue_vehicles", "Intersection queue length"),
        ("normal_throughput", "normal_throughput_vehicles_per_hour", "Normal vehicle junction throughput"),
        ("emergency_clearance", "mean_emergency_clearance_s", "Detection-to-exit time for cleared emergencies")):
        fig, ax = plt.subplots(figsize=(9, 4.4))
        controller_panel(ax, metric, SCENARIOS)
        ax.legend()
        save(fig, name, title, note)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True)
    for ax, arm in zip(axes.flat, "NESW"):
        controller_panel(ax, f"mean_queue_{arm}_vehicles", SCENARIOS)
        ax.set_title(f"{arm} approach")
    axes.flat[0].legend()
    save(fig, "approach_queues", "Queue length by incoming approach", note)

    for name, groups, axis in (("by_demand", ["symmetric", "asymmetric"], 1),
                               ("by_distribution", ["low", "moderate", "high"], 0)):
        fig, axes = plt.subplots(1, len(groups), figsize=(10, 4.5), sharey=True)
        for ax, group in zip(axes, groups):
            cells = [s for s in SCENARIOS if s.split("-")[axis] == group]
            labels = []
            for i, cell in enumerate(cells):
                row = effect_lookup[cell, WAIT]
                vals = [float(r["difference"]) for r in pairs if r["scenario"] == cell and
                        r["metric"] == WAIT and r["difference"]]
                labels.append(f"{cell.split('-')[1-axis]}\nn={len(vals)}")
                ax.scatter(i+np.linspace(-.09, .09, len(vals)) if len(vals)>1 else [i]*len(vals),
                           vals, color="#777777", alpha=.7, s=16)
                if vals:
                    ax.plot(i, float(row["mean"]), "D", color="#332288")
                    if row["ci95_low"]:
                        ax.vlines(i, float(row["ci95_low"]), float(row["ci95_high"]), color="#332288")
                else:
                    ax.text(i, .06, "NA", ha="center", transform=ax.get_xaxis_transform())
            ax.axhline(0, color="#777777", lw=.7)
            ax.set_xticks(range(len(cells)), labels)
            ax.set_xlim(-.45, len(cells)-.55)
            ax.set_title(group.capitalize())
        axes[0].set_ylabel("DQN − fixed-time (s/inserted vehicle)")
        save(fig, name, "Paired difference in overall waiting time",
             "Gray points: individual seeds · diamonds: mean · lines: 95% paired bootstrap intervals")
    rows = sorted((r for r in episodes if r["split"] == "training"), key=lambda r: int(r["episode"]))
    if not rows:
        raise ValueError("No training episodes")
    waits = []
    for r in rows:
        counts = {group: int(r[f"{group}_inserted"]) for group in ("normal", "emergency")}
        n = sum(counts.values())
        total = sum(float(r[f"{group}_wait_vehicle_seconds"]) for group, count in counts.items() if count)
        waits.append(total / n if n else np.nan)
    for name, values, title, unit in (
        ("training_reward", [float(r["reward"]) for r in rows], "Training reward", "Episode reward (reward units)"),
        ("training_wait", waits, "Training waiting time", "Mean wait (s/inserted vehicle)")):
        fig, ax = plt.subplots(figsize=(8, 4.4))
        ax.plot([int(r["episode"]) for r in rows], values, "-o", color=STYLES["dqn"][0], ms=4, label="Training DQN")
        ax.set(xlabel="Training episode", ylabel=unit)
        ax.legend()
        ax.grid(axis="y", alpha=.2)
        save(fig, name, title, "One observation per training episode")
    if "epsilon" in rows[0]:
        fig, ax = plt.subplots(figsize=(8, 4.4))
        ax.plot([int(r["episode"]) for r in rows], [float(r["epsilon"]) for r in rows])
        ax.set(xlabel="Training episode", ylabel="Random request probability")
        save(fig, "training_epsilon", "Exploration schedule", "Configured probability at eligible policy decisions")
    loss_file = training.with_name("loss.csv")
    if loss_file.is_file():
        files.append(loss_file)
        updates = read_csv(loss_file)
        fig, ax = plt.subplots(figsize=(8, 4.4))
        ax.plot([int(r["update"]) for r in updates], [float(r["batch_mse"]) for r in updates])
        ax.set(xlabel="Replay update", ylabel="Minibatch mean squared error")
        save(fig, "training_loss", "Replay training loss", "One observation per optimizer update after warmup")
    (output / "figures.json").write_text(json.dumps(dict(dataset=label, dpi=320, pdf=pdf, figures=names,
        inputs={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}), indent=2))
