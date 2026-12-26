import argparse
from types import SimpleNamespace

import pytest

from traffic_control.evidence import ViewOptions, add_options, find_sumo_window


def test_camera_options_validate_finite_physical_extent():
    parser = argparse.ArgumentParser()
    add_options(parser)
    parser.set_defaults(gui=True)
    options = ViewOptions.from_args(parser.parse_args(['--window-screenshots']))
    assert options.half_extent_metres == 30
    assert options.window_screenshots
    for extent in ('nan', 'inf', '0', '-3'):
        with pytest.raises(ValueError, match='finite and positive'):
            ViewOptions.from_args(parser.parse_args(['--view-half-extent-metres', extent]))


def test_window_capture_selects_only_the_current_sumo_connection(monkeypatch):
    # FOX can omit the PID; select the unique TraCI port instead of another SUMO window.
    connection = SimpleNamespace(_process=SimpleNamespace(pid=123),
                                 _socket=SimpleNamespace(getpeername=lambda: ('127.0.0.1', 4567)))
    def properties(command, **kwargs):
        if command[0] == 'xwininfo':
            return '  0x101 "SUMO 1.28.0"\n  0x102 "SUMO 1.28.0"\n'
        port = 9999 if command[2] == '0x101' else 4567
        return f'WM_COMMAND(STRING) = {{ "sumo-gui", "--remote-port", "{port}" }}\nWM_CLASS(STRING) = "SUMO GUI", "sumo-gui"\n'
    monkeypatch.setattr('traffic_control.evidence.subprocess.check_output', properties)
    assert find_sumo_window(connection) == '0x102'
    connection._socket = SimpleNamespace(getpeername=lambda: ('127.0.0.1', 1111))
    with pytest.raises(RuntimeError, match='Cannot identify'):
        find_sumo_window(connection)


def test_window_images_wait_for_sumo_repaint_and_flush_last_tick(monkeypatch, tmp_path):
    from pathlib import Path
    from traffic_control.evidence import observe_view

    displayed_tick = -1
    scheduled = []
    captured = []
    gui = SimpleNamespace(getIDList=lambda: ['view'], setSchema=lambda *a: None,
                          setBoundary=lambda *a: None,
                          screenshot=lambda view, path: scheduled.append(Path(path)))
    manager = SimpleNamespace(connection=SimpleNamespace(gui=gui,
                              vehicletype=SimpleNamespace(setColor=lambda *a: None),
                              getVersion=lambda: (22, 'SUMO 1.28.0')),
                              events=[], priority=SimpleNamespace(requests={}))
    monkeypatch.setattr('traffic_control.evidence.find_sumo_window', lambda connection: 'owned-window')
    def import_window(command, **kwargs):
        assert command[:3] == ['import', '-window', 'owned-window']
        captured.append(displayed_tick)
        Path(command[-1]).write_bytes(b'window image' * 20)
    monkeypatch.setattr('traffic_control.evidence.subprocess.run', import_window)
    options = ViewOptions(tmp_path, 0, 2, 1, 0, frozenset({'intersection'}), frozenset(), True, 30, True)
    metadata = dict(scenario='high-asymmetric', seed=100005, route_sha256='route-hash')
    with observe_view(manager, options, metadata, 'greedy-dqn', 0, 'test') as capture:
        for tick in range(2):
            capture(SimpleNamespace(inbound={}), SimpleNamespace(start_s=tick, reason='controller',
                    stage=SimpleNamespace(value='green')))
            assert captured == list(range(tick))
            # simulationStep presents the queued viewport, then returns to Python.
            displayed_tick = tick
            for path in scheduled:
                path.write_bytes(b'viewport image' * 20)
            scheduled.clear()
    assert captured == [0, 1]
