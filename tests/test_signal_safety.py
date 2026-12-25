"""Pure state-machine tests for signal timer boundaries and transfer invariants."""
import pytest

from traffic_control.config import Signal
from traffic_control.signal_safety import SignalState, Stage, next_signal


TIMING = Signal(3, 8, 2, 3, 4)


def test_minimum_and_repeated_request_boundaries():
    initial = SignalState()
    assert next_signal(initial, TIMING, 2, 1, 2, False) == initial
    assert next_signal(initial, TIMING, 3, 0, 2, False) == initial
    assert next_signal(initial, TIMING, 7, 0, 2, False) == initial
    assert next_signal(initial, TIMING, 3, 1, 2, False) == SignalState(Stage.YELLOW, 0, 3)
    assert next_signal(initial, TIMING, 8, 0, 2, False) == SignalState(Stage.YELLOW, 0, 8, True)


def test_clearance_cannot_be_cancelled_or_shortened_by_repeated_requests():
    yellow = SignalState(Stage.YELLOW, 0, 8, True)
    assert next_signal(yellow, TIMING, 9, 0, 2, False) == yellow
    red = next_signal(yellow, TIMING, 10, 3, 2, False)
    assert red == SignalState(Stage.ALL_RED, 0, 10, True)
    assert next_signal(red, TIMING, 12, 3, 2, False) == red
    assert next_signal(red, TIMING, 13, 0, 2, False) == SignalState(Stage.GREEN, 2, 13)


def test_occupied_junction_blocks_any_admission_past_nominal_clearance():
    red = SignalState(Stage.ALL_RED, 2, 10)
    assert next_signal(red, TIMING, 13, 0, 1, True) == red
    assert next_signal(red, TIMING, 16, 1, 0, True) == red
    with pytest.raises(RuntimeError, match="remained occupied"):
        next_signal(red, TIMING, 17, 1, 0, True)
    assert next_signal(red, TIMING, 17, 1, 0, False) == SignalState(Stage.GREEN, 1, 17)
