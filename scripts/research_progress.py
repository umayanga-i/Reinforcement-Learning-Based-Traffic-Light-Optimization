"""Generate live figures and submission text exclusively from published run artifacts."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "project_evidence"
RUN = ROOT / "results/training/submission"


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def live_figures():
    paths = sorted(RUN.glob("runs/*-training-*/episode.csv"))
    if not paths:
        return
    checkpoints = sorted(RUN.glob("checkpoint-*/history.json"))
    label = [len(paths), len(checkpoints), (RUN / "final").exists()]
    output = EV / "graphs/training-to-date"
    output.mkdir(exist_ok=True)
    marker = output / "sources.json"
    if marker.exists() and json.loads(marker.read_text())["progress"] == label:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [read(path)[0] for path in paths]
    episodes = [int(r["episode"]) for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
    waits = [float(r["overall_mean_wait_s_per_inserted"]) if r["overall_mean_wait_s_per_inserted"] else float("nan") for r in rows]
    histories = [json.loads(p.read_text()) for p in checkpoints]
    losses = [r for history in histories for r in history["losses"]]
    panels = [(episodes,[float(r["reward"]) for r in rows],"Episode reward","Episode"),
              (episodes,waits,"Observed wait (s / inserted vehicle)","Episode"),
              (episodes,[float(r["epsilon"]) for r in rows],"Exploration probability","Episode"),
              ([r["update"] for r in losses],[r["batch_mse"] for r in losses],"Minibatch MSE","Committed optimizer update")]
    for ax,(x,y,title,xlabel) in zip(axes.flat,panels):
        ax.plot(x,y,".-",color="#17726b",ms=4)
        ax.set(title=title,xlabel=xlabel)
        ax.grid(axis="y",alpha=.2)
        if not x:
            ax.text(.5,.5,"Awaiting validation checkpoint",transform=ax.transAxes,ha="center")
    fig.suptitle(f"Production DQN  |  {len(rows)} of 120 training episodes observed",fontsize=17)
    fig.savefig(output / "progress.png",dpi=320)
    plt.close(fig)
    marker.write_text(json.dumps({"progress":label,"sources":[str(p.relative_to(ROOT)) for p in paths+checkpoints]},indent=2))
    # Keep representative progress panels alongside the corresponding training evidence.
    import shutil
    for milestone in (1,60,120):
        if len(rows) == milestone:
            path = EV / f"screenshots/05_dqn_training/production-progress-ep{milestone}.png"
            shutil.copyfile(output / "progress.png",path)
            row=rows[-1]
            data=dict(file=str(path.relative_to(EV)), description="CSV-rendered training progress panel",
                      controller="training-dqn", scenario=row["demand"]+"-"+row["distribution"],
                      seed=row["seed"], episode=milestone, time_s=row["horizon_s"], purpose="training")
            path.with_suffix(".json").write_text(json.dumps(data,indent=2))
    if histories:
        path = EV / "model_information/checkpoints.md"
        lines = ["# Validation checkpoints","","| Episode | Mean greedy reward / s | Online model SHA-256 |",
                 "|---|---|---|"]
        for checkpoint,history in zip(checkpoints,histories):
            meta=json.loads((checkpoint.parent / "model/metadata.json").read_text())
            lines.append(f'| {history["completed"]} | {history["score"]:.6f} | {meta["files_sha256"]["online.keras"]} |')
        path.write_text("\n".join(lines)+"\n")


def results_text():
    summary = ROOT / "results/summaries/submission"
    if not (EV / "graphs/figures.json").exists():
        return
    from release_check import verify
    verify()
    metric = "emergency_mean_delay_s_per_scheduled"
    rows = [r for r in read(summary / "comparison.csv") if r["metric"] == metric]
    selection=json.loads((RUN/"selection.json").read_text())
    content=["# Production evaluation","",
             f'Validation selected {selection["best"]}. The full matrix contains 60 paired seeds and 120 runs.',
             "", "Primary delay difference in seconds per scheduled emergency, DQN minus fixed-time.",
             "", "| Scenario | Eligible pairs | Mean difference | 95% paired bootstrap interval |",
             "|---|---:|---:|---|"]
    for r in rows:
        vals=[f"{float(r[k]):.2f}" if r[k] else "missing" for k in ("mean","ci95_low","ci95_high")]
        content.append(f'| {r["scenario"]} | {r["n"]} | {vals[0]} | {vals[1]} to {vals[2]} |')
    content += ["","Negative differences indicate lower delay under DQN. The estimates condition on one trained model. "
                "Use primary_tests.csv for multiplicity-adjusted directional tests and summary.csv for exposure and censoring."]
    for name in ("report_materials/production_results.md","presentation_materials/production_results.md"):
        (EV/name).write_text("\n".join(content)+"\n")
    ledger = ROOT / "PROGRESS.md"
    milestone = "Production matrix verified: 120 trained episodes and 60 complete held-out pairs."
    if milestone not in ledger.read_text():
        with ledger.open("a") as stream:
            stream.write("\n"+milestone+" See project_evidence/report_materials/production_results.md, "
                         "results/raw/submission and results/summaries/submission.\n")
