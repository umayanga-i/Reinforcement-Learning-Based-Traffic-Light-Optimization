"""Deterministic lifecycle and arbitration checks without a SUMO process."""
from dataclasses import replace
from types import SimpleNamespace

from traffic_control.config import Emergency
from traffic_control.emergency_priority import Detection, EmergencyPriority, VehicleSnapshot, locate_movement


def snapshot(*, approaching=None, internal=None, outbound=None, invalid=(), arrived=(), teleported=()):
    return VehicleSnapshot(set(), approaching or {}, internal or {}, outbound or {},
                           set(invalid), set(arrived), set(teleported))


def arbiter():
    events = []

    def emit(event, **fields):
        events.append((event, fields))

    return EmergencyPriority(Emergency(150, 4, 3, 2, 180), emit), events


NORTH = Detection("N2TL", "TL2S", 0, 60)
SOUTH = Detection("S2TL", "TL2N", 0, 52)
EAST = Detection("E2TL", "TL2S", 3, 30)


def test_distance_and_intended_turn_are_route_based():
    plan = SimpleNamespace(lane_lengths_m={"N2TL_0": 750.0}, movement_actions={("N2TL", "TL2E"): 1})
    route = ("N2TL", "TL2E")
    assert locate_movement(plan, "N2TL_0", "N2TL", route, 0, 670) == Detection("N2TL", "TL2E", 1, 80)
    assert locate_movement(plan, "N2TL_0", "N2TL", route, 1, 670) is None
    assert locate_movement(plan, "N2TL_0", "N2TL", route, 0, float("nan")) is None
    assert locate_movement(plan, "N2TL_0", "N2TL", route, 0, 751) is None


def test_priority_order_prefers_earliest_then_compatible_then_distance_and_id():
    priority, _ = arbiter()
    priority.observe(snapshot(approaching={"a": NORTH, "c": EAST, "d": SOUTH, "b": SOUTH}), 1, 0)
    assert priority.select(1, 0) == 0
    assert priority.primary == "b"
    # Changing proximity or stage during clearance cannot steal a latched request.
    priority.observe(snapshot(approaching={"c": EAST, "b": replace(SOUTH, distance_m=80)}), 2, None)
    assert priority.select(2, None) == 0
    priority.observe(snapshot(approaching={"a_new": NORTH, "c": EAST}, teleported=["b"]), 3, 0)
    assert priority.select(3, 0) == 3


def test_cohort_late_join_cannot_renew_hold_and_other_action_can_be_selected():
    priority, events = arbiter()
    priority.observe(snapshot(approaching={"first": NORTH}), 0, 0)
    assert priority.select(0, 0) == 0
    priority.serve(0, 0)

    priority.observe(snapshot(approaching={"first": NORTH, "late": SOUTH, "other": EAST}), 2, 0)
    assert priority.select(2, 0) == 0
    priority.serve(2, 0)
    assert priority.requests["late"].granted_s == 2
    assert priority.consecutive_batches == 1

    priority.observe(snapshot(internal={"first": ("N2TL", "TL2S")},
                              approaching={"late": SOUTH, "other": EAST}), 3, 0)
    assert ("entered_junction", {"vehicle": "first", "action": 0}) in events
    priority.observe(snapshot(outbound={"first": "TL2S"},
                              approaching={"late": SOUTH, "new": NORTH, "other": EAST}), 4, 0)
    assert priority.select(4, 0) == 3
    assert priority.requests["late"].eligible_s == 7
    releases = {fields["vehicle"]: fields["reason"] for event, fields in events if event == "release"}
    assert releases == {"first": "cleared", "late": "hold_limit"}


def test_clearing_primary_keeps_already_granted_follower_ahead_of_conflict():
    priority, _ = arbiter()
    priority.observe(snapshot(approaching={"first": NORTH}), 0, 0)
    priority.select(0, 0)
    priority.serve(0, 0)
    priority.observe(snapshot(approaching={"first": NORTH, "later": SOUTH, "nearer": EAST}), 1, 0)
    priority.serve(1, 0)
    priority.observe(snapshot(outbound={"first": "TL2S"}, approaching={"later": SOUTH, "nearer": EAST}), 2, 0)
    assert priority.select(2, 0) == 0
    assert priority.primary == "later" and priority.hold_started_s == 0


def test_no_false_clearance_for_invalid_disappeared_teleported_or_unfinished():
    priority, events = arbiter()
    raw = {name: NORTH for name in ("gone", "invalid", "teleport", "pending", "reported_arrived")}
    priority.observe(snapshot(approaching=raw, invalid=["unresolvable"]), 0, None)
    priority.observe(snapshot(approaching={"pending": NORTH, "invalid": EAST},
                              invalid=["unresolvable"], arrived=["reported_arrived"],
                              teleported=["teleport"]), 1, None)
    priority.observe(snapshot(approaching={"pending": NORTH, "teleport": NORTH}), 2, None)
    priority.finish(2)
    terminal = {fields["vehicle"]: event for event, fields in events if event not in {"detected", "release"}}
    assert terminal == {"gone": "disappeared", "invalid": "invalid_detection", "teleport": "teleported",
                        "pending": "unfinished", "unresolvable": "invalid_detection",
                        "reported_arrived": "arrived_without_clearance"}
    assert sum(event == "invalid_detection" and data["vehicle"] == "unresolvable" for event, data in events) == 1
    assert not priority.requests


def test_detection_boundary_and_crossing_without_preemption():
    priority, events = arbiter()
    priority.observe(snapshot(approaching={"vehicle": replace(NORTH, distance_m=151)}), 0, None)
    assert priority.select(0, None) is None
    priority.observe(snapshot(approaching={"vehicle": replace(NORTH, distance_m=150)}), 1, None)
    assert priority.select(1, None) == 0
    priority.observe(snapshot(internal={"vehicle": ("N2TL", "TL2S")}), 2, None)
    assert priority.select(2, None) is None
    priority.observe(snapshot(outbound={"vehicle": "TL2S"}), 3, None)
    assert [event for event, _ in events] == [
        "detected", "priority_request", "entered_junction", "release", "cleared"]
