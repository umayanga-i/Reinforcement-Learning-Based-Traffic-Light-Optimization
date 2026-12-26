"""Sequential frozen evaluation with atomic controller records and resumable pairs."""
import csv
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import tempfile

from .config import ROOT, SCENARIO_CELLS, Seeds, Settings
from .dqn import DQN
from .episode import run_scenario
from .metrics import collect
from .scenario_generator import ScenarioArtifact, load_scenario, prepare_scenario
from .simulator import SUMO_VERSION
from .training import weight_digest, write_csv, write_json


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pin(path: Path, data: dict) -> None:
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(data)):
            raise ValueError(f"Experiment identity changed: {path}")
    else:
        write_json(path, data)


def _table(path: Path, rows: list[dict], fallback: str) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    write_csv(path, rows, columns or [fallback])


def _controller(root: Path, bundle: ScenarioArtifact, settings: Settings, agent: DQN,
                identity: dict, controller: str) -> dict:
    folder = root / controller
    key = dict(identity, controller=controller, run_id=f"{identity['pair_id']}-{controller}")
    if folder.exists():
        saved = json.loads((folder / "complete.json").read_text())
        if saved["identity"] != key or any(_digest(folder / name) != checksum
                                           for name, checksum in saved["files"].items()):
            raise ValueError(f"Completed run changed: {folder}")
        # The cached row feeds the consolidated CSV. Verify it against the
        # checksummed run file before reusing a completed controller.
        with (folder / "run.csv").open(encoding="utf-8", newline="") as stream:
            expected = {k: "" if v is None else str(v) for k, v in saved["row"].items()}
            if list(csv.DictReader(stream)) != [expected]:
                raise ValueError(f"Cached run summary changed: {folder}")
        return saved["row"]

    policy = agent.choose_action if controller == "dqn" else None
    result = run_scenario(bundle.directory, settings, policy=policy)
    if load_scenario(bundle.directory).metadata != bundle.metadata:
        raise ValueError("Scenario changed during evaluation")
    if weight_digest(agent) != key["weights_sha256"]:
        raise ValueError("Frozen weights changed")
    metrics, vehicles = collect(bundle.metadata, result)
    row = dict(key, status="complete", **metrics)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        staged = Path(temp) / "record"
        staged.mkdir()
        _table(staged / "run.csv", [row], "run_id")
        _table(staged / "vehicles.csv", vehicles, "id")
        _table(staged / "events.csv", list(result.events), "event")
        _table(staged / "signals.csv", [asdict(t) for t in result.signal_trace], "start_s")
        intervals = [dict(start_s=i.start_s, action=i.transition.requested_action,
                          terminal=i.transition.terminal, **asdict(i.reward)) for i in result.intervals]
        _table(staged / "intervals.csv", intervals, "start_s")
        files = {file.name: _digest(file) for file in sorted(staged.iterdir())}
        write_json(staged / "complete.json", dict(identity=key, row=row, files=files))
        staged.rename(folder)
    return row


def evaluate(settings: Settings, model: Path, output: Path, runs: int | None = None,
             scenario: Path | None = None) -> Path:
    """Evaluate one saved scenario or every testing cell. Repeat the same call to resume."""
    count = settings.testing.seeds_per_scenario if runs is None else runs
    if count < 1:
        raise ValueError("Runs per scenario must be positive")
    if scenario is None:
        settings.seeds.scenario_seed("testing", *SCENARIO_CELLS[-1], count - 1)
        metadata = json.loads((model / "metadata.json").read_text(encoding="utf-8"))
        if "scenario_seeds" not in metadata:
            raise ValueError("Paired testing requires a model with training and validation seed provenance")
        original = Seeds(**metadata["scenario_seeds"])
        for split in ("training", "validation"):
            block = original.range_for(split)
            if any(settings.seeds.scenario_seed("testing", *cell, i) in block
                   for cell in SCENARIO_CELLS for i in range(count)):
                raise ValueError(f"Testing would reuse the model's {split} seeds")
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".evaluation.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        return _evaluate(settings, model, output, count, scenario)
    finally:
        lock.unlink()


def _evaluate(settings: Settings, model: Path, output: Path, count: int, scenario: Path | None) -> Path:
    agent = DQN.load(model, settings)
    weights = weight_digest(agent)
    controllers = ["dqn"] if scenario else ["fixed-time", "dqn"]
    config = dict(schema=1, settings=asdict(settings), controllers=controllers,
                  runs_per_scenario=count if scenario is None else 1,
                  scenario=str(scenario.resolve()) if scenario else None,
                  weights_sha256=weights, model_metadata=json.loads((model / "metadata.json").read_text()),
                  sumo_config_sha256=_digest(ROOT / "intersection/sumo_config.sumocfg"),
                  python=platform.python_version(), sumo=SUMO_VERSION,
                  versions={name: version(name) for name in ("numpy", "traci", "tensorflow", "keras")})
    snapshot = output / "configuration.json"
    _pin(snapshot, config)
    write_json(output / "status.json", dict(status="partial"))
    rows = []
    context = {}
    try:
        plan = [(None, 0)] if scenario else [(cell, i) for cell in SCENARIO_CELLS for i in range(count)]
        for cell, index in plan:
            context = dict(cell=cell, repetition=index)
            bundle = load_scenario(scenario) if scenario else prepare_scenario(
                settings.scenario, settings.seeds, "testing", *cell, index, output / "inputs")
            meta = bundle.metadata
            pair_id = f"{meta['scenario']}-{meta['seed']}"
            root = output / pair_id
            root.mkdir(exist_ok=True)
            identity = {name: meta[name] for name in ("scenario", "split", "seed", "sumo_seed",
                                                      "horizon_seconds", "route_sha256", "network_sha256")}
            identity.update(pair_id=pair_id, step_seconds=1, weights_sha256=weights,
                            manifest_sha256=_digest(bundle.directory / "metadata.json"),
                            configuration_sha256=_digest(snapshot))
            _pin(root / "input.json", identity)
            for controller in controllers:
                context.update(pair_id=pair_id, controller=controller)
                if _digest(ROOT / "intersection/sumo_config.sumocfg") != config["sumo_config_sha256"]:
                    raise ValueError("SUMO configuration changed")
                rows.append(_controller(root, bundle, settings, agent, identity, controller))
            _pin(root / "complete.json", dict(identity=identity, controllers=controllers, status="complete"))
        _table(output / "runs.csv", rows, "run_id")
    except (Exception, KeyboardInterrupt) as error:
        failure = dict(context, status="partial", error=repr(error))
        with (output / "failures.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(failure) + "\n")
        write_json(output / "status.json", failure)
        raise
    write_json(output / "status.json", dict(status="complete", runs=len(rows), scenarios=len(plan)))
    return output / "runs.csv"
