"""Exercise the unmodified network with the installed headless binary."""
from dataclasses import replace

import pytest

from traffic_control.config import load_settings
from traffic_control.simulator import find_sumo, startup_smoke


def test_headless_startup(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    try:
        find_sumo(gui=False)
    except FileNotFoundError:
        pytest.skip("Headless SUMO is unavailable")
    settings = load_settings()
    startup_smoke(replace(settings.smoke, gui=False), settings.signal, settings.emergency)
