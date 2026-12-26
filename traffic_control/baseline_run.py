"""Publish a reproducible record of a standalone fixed-time run."""
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

from .config import Settings
from .episode import run_scenario
from .metrics import collect
from .scenario_generator import load_scenario
from .simulator import SUMO_VERSION


def run_baseline(directory: Path, settings: Settings, gui: bool | None, output: Path) -> Path:
    artifact = load_scenario(directory)
    metadata = artifact.metadata
    record = {name: metadata[name] for name in (
        "scenario", "seed", "sumo_seed", "network_sha256", "route_sha256", "horizon_seconds", "counts",
    )}
    record.update(controller="fixed-time", configuration=asdict(settings),
                  scenario_configuration=metadata["configuration"], step_seconds=1,
                  gui=settings.testing.gui if gui is None else gui, python=platform.python_version(),
                  traci=version("traci"), required_sumo=SUMO_VERSION)
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    run_path = output / f"fixed-time-{digest}.json"
    with TemporaryDirectory(dir=output) as temporary:
        staged = Path(temporary) / "record.json"
        try:
            result = run_scenario(artifact.directory, settings, gui=gui)
        except Exception as exc:
            record.update(status="failed", error=str(exc))
            staged.write_text(json.dumps(record), encoding="utf-8")
            staged.replace(run_path.with_suffix(".failed.json"))
            raise
        record["metrics"], record["vehicles"] = collect(metadata, result)
        record.update(status="complete", signal_trace=[asdict(row) for row in result.signal_trace],
                      events=result.events, mean_queue_vehicles=result.episode_reward.average_queue_vehicles,
                      normal_wait_vehicle_seconds=result.episode_reward.normal_wait_vehicle_seconds,
                      emergency_wait_vehicle_seconds=record["metrics"]["emergency_wait_vehicle_seconds"])
        staged.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
        staged.replace(run_path)
    return run_path
