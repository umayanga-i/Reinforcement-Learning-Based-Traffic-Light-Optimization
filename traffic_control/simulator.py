"""Locate SUMO and own the lifetime of each TraCI session."""
from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import logging
import os
from pathlib import Path
import shutil
import sysconfig
from uuid import uuid4

from traci.connection import Connection

from .config import ROOT, Emergency, Signal, Smoke
from .seeding import RunSeeds

SUMO_VERSION = "1.28.0"
NETWORK_SHA256 = "5bea84bff0fc693bce6de329d42b5778100464ca5a9a85a847015a21243a75f4"


def find_sumo(gui: bool) -> Path:
    name = "sumo-gui" if gui else "sumo"
    home = os.environ.get("SUMO_HOME")
    binary = shutil.which(name, path=str(Path(home) / "bin")) if home else None
    # Direct invocations of a venv's Python do not put its scripts on PATH.
    binary = binary or shutil.which(name, path=sysconfig.get_path("scripts")) or shutil.which(name)
    if not binary:
        raise FileNotFoundError(f"Install SUMO {SUMO_VERSION} and set SUMO_HOME or put {name} on PATH")
    return Path(binary).resolve()


def find_sumo_home(executable: Path) -> Path | None:
    """Locate SUMO resources in Windows archives and Linux system layouts."""
    configured = os.environ.get("SUMO_HOME")
    prefix = executable.parent.parent
    candidates = ([Path(configured)] if configured else []) + [prefix, prefix / "share" / "sumo"]
    return next((path.resolve() for path in candidates if (path / "data").is_dir()), None)


@contextmanager
def sumo_session(gui: bool, seed: int, route_file: Path | None = None) -> Iterator[Connection]:
    """Launch a scoped SUMO connection with an optional pre-generated route file."""
    import traci

    directory = ROOT / "intersection"
    if hashlib.sha256((directory / "environment.net.xml").read_bytes()).hexdigest() != NETWORK_SHA256:
        raise ValueError("Original network checksum mismatch")
    executable = find_sumo(gui)
    home = find_sumo_home(executable)
    if home is not None:
        os.environ["SUMO_HOME"] = str(home)
    command = [str(executable), "-c", str(directory / "sumo_config.sumocfg"),
               "--seed", str(seed), "--no-step-log", "true"]
    if route_file is not None:
        command.extend(("--route-files", str(route_file.resolve())))
    if gui:
        command.extend(("--start", "--quit-on-end", "--window-size", "1280,800",
                        "--gui-settings-file", str(ROOT / "configs" / "sumo_view.xml")))
    label = uuid4().hex
    traci.start(command, label=label, doSwitch=False, numRetries=3)
    connection = traci.getConnection(label)
    try:
        version = connection.getVersion()
        if version[1] != f"SUMO {SUMO_VERSION}":
            raise ValueError(f"Expected SUMO {SUMO_VERSION}, received {version[1]} from {executable}")
        yield connection
    finally:
        connection.close()


def startup_smoke(settings: Smoke, signal: Signal, emergency: Emergency) -> None:
    from .signal_safety import SignalManager

    seeds = RunSeeds.derive(settings.seed, 0, 0)
    with sumo_session(settings.gui, seeds.sumo) as connection:
        manager = SignalManager(connection, signal, emergency)
        for _ in range(settings.steps):
            manager.step(0)
        manager.finish()
        changes = sum(event["event"] == "transition" for event in manager.events)
        logging.info("%s, %d verified links, %d managed transitions, time %d s, SUMO seed %d",
                     connection.getVersion(), len(manager.plan.links), changes, manager.time_s, seeds.sumo)
