"""Movement-specific detection and deterministic emergency arbitration."""
from collections.abc import Callable
from dataclasses import dataclass, field
import math

from traci.connection import Connection

from .config import Emergency
from .scenario_generator import EMERGENCY_TYPE
from .signal_plan import SignalPlan


@dataclass(frozen=True)
class Detection:
    approach: str
    exit_edge: str
    action: int
    distance_m: float


@dataclass(frozen=True)
class InboundVehicle:
    lane: str
    approach: str
    distance_m: float
    speed_mps: float
    emergency: bool


@dataclass
class VehicleSnapshot:
    ordinary_actions: set[int]
    approaching: dict[str, Detection]
    internal: dict[str, tuple[str, str]]
    outbound: dict[str, str]
    invalid: set[str]
    arrived: set[str]
    teleported: set[str]
    inbound: dict[str, InboundVehicle] = field(default_factory=dict)


def locate_movement(
    plan: SignalPlan, lane: str, road: str, route: tuple[str, ...], route_index: int, position_m: float,
) -> Detection | None:
    """Resolve the intended movement from the route, even before the vehicle changes lanes."""
    length_m = plan.lane_lengths_m.get(lane)
    if (length_m is None or lane.rsplit("_", 1)[0] != road
            or not 0 <= position_m <= length_m
            or not 0 <= route_index < len(route) - 1 or route[route_index] != road):
        return None
    exit_edge = route[route_index + 1]
    action = plan.movement_actions.get((road, exit_edge))
    if action is None:
        return None
    return Detection(road, exit_edge, action, length_m - position_m)


def read_vehicles(connection: Connection, plan: SignalPlan, tracked: set[str]) -> VehicleSnapshot:
    """Read TraCI once per tick and classify observations before arbitration."""
    arrived = set(connection.simulation.getArrivedIDList())
    teleported = set(connection.simulation.getStartingTeleportIDList())
    snapshot = VehicleSnapshot(set(), {}, {}, {}, set(), arrived, teleported)
    vehicles = connection.vehicle
    for vehicle in sorted(set(vehicles.getIDList()) - teleported):
        lane = vehicles.getLaneID(vehicle)
        if lane in plan.lane_lengths_m:
            road = vehicles.getRoadID(vehicle)
            is_emergency = vehicles.getTypeID(vehicle) == EMERGENCY_TYPE
            position_m = vehicles.getLanePosition(vehicle)
            speed_mps = vehicles.getSpeed(vehicle)
            length_m = plan.lane_lengths_m[lane]
            if lane.rsplit("_", 1)[0] == road and 0 <= position_m <= length_m:
                if not math.isfinite(speed_mps) or speed_mps < 0:
                    raise RuntimeError(f"Invalid inbound speed for {vehicle}")
                snapshot.inbound[vehicle] = InboundVehicle(lane, road, length_m - position_m,
                                                           speed_mps, is_emergency)
            detection = locate_movement(plan, lane, road, vehicles.getRoute(vehicle),
                                        vehicles.getRouteIndex(vehicle), position_m)
            if is_emergency and detection is not None:
                snapshot.approaching[vehicle] = detection
            elif is_emergency or vehicle in tracked:
                snapshot.invalid.add(vehicle)
            elif detection is not None:
                snapshot.ordinary_actions.add(detection.action)
        elif vehicle not in tracked:
            edge = lane.rsplit("_", 1)[0]
            if edge in plan.exit_edges:
                snapshot.outbound[vehicle] = edge
            elif lane in plan.internal_lanes:
                snapshot.internal[vehicle] = plan.internal_movements[lane]
        else:
            if vehicles.getTypeID(vehicle) != EMERGENCY_TYPE:
                snapshot.invalid.add(vehicle)
            elif lane in plan.internal_lanes:
                snapshot.internal[vehicle] = plan.internal_movements[lane]
            else:
                road = vehicles.getRoadID(vehicle)
                if road in plan.exit_edges:
                    snapshot.outbound[vehicle] = road
                else:
                    snapshot.invalid.add(vehicle)
    return snapshot


@dataclass
class Request:
    detection: Detection
    detected_s: int
    eligible_s: int
    granted_s: int | None = None
    inbound: bool = True


class EmergencyPriority:
    """Arbitrate on snapshots. A compatible batch shares one non-renewable hold deadline."""

    def __init__(self, settings: Emergency, emit: Callable[..., None]):
        self.settings = settings
        self.emit = emit
        self.requests: dict[str, Request] = {}
        self.primary: str | None = None
        self.consecutive_batches = 0
        self.hold_started_s: int | None = None
        self.action_eligible_s: dict[int, int] = {}
        self._invalid: set[str] = set()
        self._teleported: set[str] = set()

    def _release(self, vehicle: str, time_s: int, reason: str) -> None:
        request = self.requests[vehicle]
        if request.granted_s is not None or self.primary == vehicle:
            self.emit("release", vehicle=vehicle, action=request.detection.action, reason=reason,
                      granted=request.granted_s is not None)
        if self.primary == vehicle:
            self.primary = None
        request.granted_s = None
        request.eligible_s = time_s + self.settings.cooldown_seconds

    def _end(self, vehicle: str, time_s: int, outcome: str) -> None:
        request = self.requests[vehicle]
        self.emit(outcome, vehicle=vehicle, action=request.detection.action, detected_s=request.detected_s,
                  elapsed_s=time_s - request.detected_s, inbound=request.inbound)
        self._release(vehicle, time_s, outcome)
        del self.requests[vehicle]

    def observe(self, snapshot: VehicleSnapshot, time_s: int, green: int | None) -> None:
        """Reconcile clearance and exceptional exits before considering new service."""
        self._teleported.update(snapshot.teleported)
        invalid = set(snapshot.invalid)
        invalid_reported = set()
        for vehicle, request in sorted(self.requests.items()):
            detection = request.detection
            movement = (detection.approach, detection.exit_edge)
            if vehicle in snapshot.teleported:
                self._end(vehicle, time_s, "teleported")
            elif snapshot.outbound.get(vehicle) == detection.exit_edge:
                self._end(vehicle, time_s, "cleared")
            elif snapshot.internal.get(vehicle) == movement:
                if request.inbound:
                    self.emit("entered_junction", vehicle=vehicle, action=detection.action)
                    request.inbound = False
                    if self.primary == vehicle and request.granted_s is None:
                        self._release(vehicle, time_s, "entered_without_grant")
            elif vehicle in snapshot.arrived:
                self._end(vehicle, time_s, "arrived_without_clearance")
            elif vehicle in snapshot.approaching:
                updated = snapshot.approaching[vehicle]
                if (updated.approach, updated.exit_edge) != movement or not request.inbound:
                    self._end(vehicle, time_s, "invalid_detection")
                    invalid.add(vehicle)
                    invalid_reported.add(vehicle)
                else:
                    request.detection = updated
            elif vehicle in invalid or vehicle in snapshot.internal or vehicle in snapshot.outbound:
                self._end(vehicle, time_s, "invalid_detection")
                invalid.add(vehicle)
                invalid_reported.add(vehicle)
            else:
                self._end(vehicle, time_s, "disappeared")

        for vehicle in sorted(invalid - self._invalid - self._teleported - invalid_reported):
            self.emit("invalid_detection", vehicle=vehicle)
        self._invalid = invalid

        for vehicle, detection in sorted(snapshot.approaching.items()):
            if (vehicle not in self.requests and vehicle not in self._teleported and vehicle not in invalid
                    and detection.distance_m <= self.settings.detection_metres):
                self.requests[vehicle] = Request(detection, time_s, time_s)
                self.emit("detected", vehicle=vehicle, action=detection.action, approach=detection.approach,
                          exit_edge=detection.exit_edge, distance_m=detection.distance_m,
                          compatible=green == detection.action)

        granted = [vehicle for vehicle, request in self.requests.items() if request.granted_s is not None]
        if not granted:
            self.hold_started_s = None
        elif self.hold_started_s is not None and time_s - self.hold_started_s >= self.settings.max_hold_seconds:
            action = self.requests[granted[0]].detection.action
            self.action_eligible_s[action] = time_s + self.settings.cooldown_seconds
            self.interrupt(time_s, "hold_limit")
        elif self.primary is None:
            # Members already granted keep the same hold budget after the first EV clears.
            self.primary = min(granted, key=lambda vehicle: self._rank(vehicle, green))

    def _rank(self, vehicle: str, green: int | None) -> tuple[int, bool, float, str]:
        request = self.requests[vehicle]
        return (request.detected_s, request.detection.action != green, request.detection.distance_m, vehicle)

    def _eligible(self, request: Request, time_s: int) -> bool:
        action = request.detection.action
        return (request.inbound and request.detection.distance_m <= self.settings.detection_metres
                and max(request.eligible_s, self.action_eligible_s.get(action, 0)) <= time_s)

    def select(self, time_s: int, green: int | None) -> int | None:
        if self.primary is not None:
            request = self.requests[self.primary]
            if request.granted_s is None and not self._eligible(request, time_s):
                self._release(self.primary, time_s, "out_of_zone")
        if self.primary is None:
            eligible = [v for v, request in self.requests.items() if self._eligible(request, time_s)]
            if eligible:
                self.primary = min(eligible, key=lambda vehicle: self._rank(vehicle, green))
                action = self.requests[self.primary].detection.action
                self.emit("priority_request", vehicle=self.primary, action=action, compatible=green == action)
        return self.requests[self.primary].detection.action if self.primary is not None else None

    def serve(self, time_s: int, action: int) -> None:
        if self.primary is None or self.requests[self.primary].detection.action != action:
            return
        if self.hold_started_s is None:
            self.hold_started_s = time_s
            self.consecutive_batches += 1
        for vehicle, request in sorted(self.requests.items()):
            if (request.granted_s is None and request.detection.action == action
                    and self._eligible(request, time_s)):
                request.granted_s = time_s
                self.emit("grant", vehicle=vehicle, action=action, hold_started_s=self.hold_started_s)

    def interrupt(self, time_s: int, reason: str) -> None:
        for vehicle, request in sorted(self.requests.items()):
            if request.granted_s is not None or vehicle == self.primary:
                self._release(vehicle, time_s, reason)
        self.hold_started_s = None

    def finish(self, time_s: int) -> None:
        """Censor every detected EV without an observed exit at the horizon."""
        for vehicle in sorted(self.requests):
            self._end(vehicle, time_s, "unfinished")
