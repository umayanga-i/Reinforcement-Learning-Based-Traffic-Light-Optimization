"""Single writer and simulation clock for controller-requested signal changes."""
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
import math
from numbers import Integral

from traci.connection import Connection

from .config import Emergency, Signal
from .emergency_priority import EmergencyPriority, VehicleSnapshot, read_vehicles
from .signal_plan import ACTION_COUNT, PROGRAM_ID, TLS_ID, SignalPlan


class Stage(str, Enum):
    GREEN = "green"
    YELLOW = "yellow"
    ALL_RED = "all_red"


@dataclass(frozen=True)
class SignalState:
    stage: Stage = Stage.GREEN
    action: int = 0
    since_s: int = 0
    must_change_group: bool = False


@dataclass(frozen=True)
class AppliedSignal:
    start_s: int
    policy_action: int | None
    ordinary_action: int
    priority_action: int | None
    target_action: int
    green_action: int | None
    stage: Stage
    reason: str


@dataclass(frozen=True)
class SignalTick:
    traffic: VehicleSnapshot
    signal: AppliedSignal


def next_signal(
    state: SignalState, timing: Signal, time_s: int, requested: int, fallback: int, occupied: bool,
) -> SignalState:
    """Calculate one boundary transition. During clearance, action names the outgoing group."""
    elapsed_s = time_s - state.since_s
    if state.stage == Stage.GREEN:
        at_max = elapsed_s >= timing.max_green_seconds
        if at_max or (requested != state.action and elapsed_s >= timing.min_green_seconds):
            return SignalState(Stage.YELLOW, state.action, time_s, at_max)
    elif state.stage == Stage.YELLOW:
        if elapsed_s >= timing.yellow_seconds:
            return SignalState(Stage.ALL_RED, state.action, time_s, state.must_change_group)
    elif elapsed_s >= timing.all_red_seconds:
        if not occupied:
            action = fallback if state.must_change_group and requested == state.action else requested
            return SignalState(Stage.GREEN, action, time_s)
        if elapsed_s >= timing.all_red_seconds + timing.clearance_timeout_seconds:
            raise RuntimeError("Conflict area remained occupied during all-red clearance")
    return state


class SignalManager:
    """Attach at t=0. Both controller types submit the same per-tick action request."""

    def __init__(self, connection: Connection, timing: Signal, emergency: Emergency):
        if connection.simulation.getTime() != 0 or connection.simulation.getDeltaT() != 1:
            raise ValueError("SignalManager requires a fresh simulation with one-second steps")
        durations = (*vars(timing).values(), emergency.max_hold_seconds, emergency.cooldown_seconds,
                     emergency.max_consecutive_grants, emergency.max_red_seconds)
        if (any(isinstance(value, bool) or not isinstance(value, Integral) or value <= 0 for value in durations)
                or timing.min_green_seconds > timing.max_green_seconds):
            raise ValueError("Expected positive integer timings and grant count, with min green <= max green")
        if not math.isfinite(emergency.detection_metres) or emergency.detection_metres <= 0:
            raise ValueError("Expected a finite, positive detection distance")
        self.before_step = None
        self.connection = connection
        self.plan = SignalPlan.verified(connection)
        self.timing = timing
        self.time_s = 0
        self.state = SignalState()
        self.events: list[dict] = []
        self.priority = EmergencyPriority(emergency, self._emit)
        self.wait_since_s: dict[int, int] = {}
        self.last_green_end_s = [0] * ACTION_COUNT
        self.overdue: set[int] = set()
        self.reserved: int | None = None
        self.normal_service_since_s: int | None = None
        self.override: tuple[int, str] | None = None
        self.closed = False

        tls = connection.trafficlight
        if tls.getProgram(TLS_ID) != PROGRAM_ID or tls.getRedYellowGreenState(TLS_ID) != self._state_string():
            raise ValueError("Expected the verified action 0 startup green")
        # One write per transition. Online mode disables autonomous cycling and permits an explicit all-red.
        tls.setRedYellowGreenState(TLS_ID, self._state_string())
        self._verify()
        self._emit("started", action=self.action, stage=self.stage.value)

    def _emit(self, event: str, **fields: object) -> None:
        self.events.append({"time_s": self.time_s, "event": event, **fields})

    @property
    def action(self) -> int:
        return self.state.action

    @property
    def stage(self) -> Stage:
        return self.state.stage

    @property
    def green(self) -> int | None:
        return self.action if self.stage == Stage.GREEN else None

    def _state_string(self) -> str:
        if self.stage == Stage.GREEN:
            return self.plan.green_states[self.action]
        if self.stage == Stage.YELLOW:
            return self.plan.yellow_states[self.action]
        return self.plan.all_red_state

    def _verify(self) -> None:
        tls = self.connection.trafficlight
        if (tls.getProgram(TLS_ID) != "online" or tls.getRedYellowGreenState(TLS_ID) != self._state_string()
                or self.connection.simulation.getTime() != self.time_s):
            raise RuntimeError("Unexpected live signal or simulation clock")

    def _enter(self, state: SignalState, target: int, reason: str) -> None:
        previous = self.state
        self.state = state
        self.connection.trafficlight.setRedYellowGreenState(TLS_ID, self._state_string())
        self._verify()
        if previous.stage == Stage.GREEN:
            self.last_green_end_s[previous.action] = self.time_s
        self._emit("transition", old_stage=previous.stage.value, old_action=previous.action,
                   stage=state.stage.value, action=state.action, target=target, reason=reason,
                   previous_duration_s=self.time_s - previous.since_s, signal_state=self._state_string())

    def _occupied(self) -> bool:
        for lane in sorted(self.plan.internal_lanes):
            count = self.connection.lane.getLastStepVehicleNumber(lane)
            if count < 0:
                raise RuntimeError(f"Unknown junction occupancy at {lane}")
            if count > 0:
                return True
        # A front on an exit edge can leave its rear within the junction.
        vehicle_api = self.connection.vehicle
        for edge in self.plan.exit_edges:
            for vehicle in self.connection.edge.getLastStepVehicleIDs(edge):
                position_m = vehicle_api.getLanePosition(vehicle)
                length_m = vehicle_api.getLength(vehicle)
                if not math.isfinite(position_m) or position_m < 0 or not math.isfinite(length_m) or length_m <= 0:
                    raise RuntimeError(f"Unknown junction occupancy at {vehicle}")
                if position_m < length_m:
                    return True
        return False

    def _oldest(self, actions: set[int]) -> int:
        return min(actions, key=lambda action: (self.wait_since_s[action], action))

    def _request(self, normal: int, ordinary: set[int]) -> tuple[int, str]:
        self.wait_since_s = {a: self.wait_since_s.get(a, self.time_s) for a in ordinary if a != self.green}
        settings = self.priority.settings
        overdue = {a for a, since_s in self.wait_since_s.items() if self.time_s - since_s >= settings.max_red_seconds}
        for action in sorted(overdue - self.overdue):
            self._emit("red_age_limit", action=action, red_age_s=self.time_s - self.wait_since_s[action])
        self.overdue = overdue

        if self.reserved is not None:
            if self.normal_service_since_s is not None:
                if self.time_s - self.normal_service_since_s >= self.timing.min_green_seconds:
                    self.reserved = self.normal_service_since_s = None
            elif self.reserved not in ordinary:
                self._emit("normal_service_cancelled", action=self.reserved)
                self.reserved = None
        if self.reserved is None and self.wait_since_s:
            grant_limit = (self.priority.hold_started_s is None
                           and self.priority.consecutive_batches >= settings.max_consecutive_grants)
            candidates = overdue or (set(self.wait_since_s) if grant_limit else set())
            if candidates:
                self.reserved = self._oldest(candidates)
                self.priority.interrupt(self.time_s, "normal_service")
                self._emit("normal_service_reserved", action=self.reserved,
                           reason="red_age" if overdue else "grant_limit",
                           red_age_s=self.time_s - self.wait_since_s[self.reserved])
        if self.reserved is not None:
            return self.reserved, "normal_service"
        emergency_action = self.priority.select(self.time_s, self.green)
        if emergency_action is not None:
            return emergency_action, "priority"
        return normal, "controller"

    def _record_override(self, normal: int, target: int, reason: str) -> None:
        override = (target, reason) if target != normal else None
        if self.override == override:
            return
        self._end_override()
        if override is not None:
            self.override = override
            self._emit("override_started", normal_action=normal, target=target, reason=reason)

    def _end_override(self) -> None:
        if self.override is not None:
            target, reason = self.override
            self._emit("override_ended", target=target, reason=reason)
            self.override = None

    def _observe(self) -> VehicleSnapshot:
        snapshot = read_vehicles(self.connection, self.plan, set(self.priority.requests))
        self.priority.observe(snapshot, self.time_s, self.green)
        return snapshot

    def _advance(self, normal: int, choose: Callable[[VehicleSnapshot], int | None] | None) -> SignalTick:
        self._verify()
        traffic = self._observe()
        target, reason = self._request(normal, traffic.ordinary_actions)
        priority_action = target if reason == "priority" else None
        elapsed_s = self.time_s - self.state.since_s
        policy_action = None
        if (choose is not None and reason == "controller" and self.stage == Stage.GREEN
                and elapsed_s >= self.timing.min_green_seconds):
            decision = choose(traffic)
            if decision is not None:
                policy_action = normal = target = self._validate_action(decision)
        waiting = set(self.wait_since_s) - {self.action}
        fallback = self._oldest(waiting) if waiting else (self.action + 1) % ACTION_COUNT
        occupied = self.stage == Stage.ALL_RED and elapsed_s >= self.timing.all_red_seconds and self._occupied()
        if occupied and elapsed_s == self.timing.all_red_seconds:
            self._emit("clearance_extended", action=self.action)
        state = next_signal(self.state, self.timing, self.time_s, target, fallback, occupied)

        if state != self.state:
            if state.stage == Stage.YELLOW:
                reason = "maximum_green" if state.must_change_group else reason
                if self.priority.hold_started_s is not None:
                    self.priority.interrupt(self.time_s, reason)
                # A maximum-green rollover cannot admit this group again immediately.
                if state.must_change_group and target == self.action:
                    target = fallback
            elif state.stage == Stage.GREEN and state.action != target:
                target, reason = state.action, "maximum_green"
            self._enter(state, target, reason)
        if self.green is not None:
            if self.reserved == self.green and self.normal_service_since_s is None:
                self.priority.consecutive_batches = 0
                self.normal_service_since_s = self.time_s
                self._emit("normal_service", action=self.action,
                           red_age_s=self.time_s - self.wait_since_s.get(self.action, self.time_s))
            elif reason == "priority":
                self.priority.serve(self.time_s, self.action)
            elif reason == "controller":
                self.priority.consecutive_batches = 0
        self._record_override(normal, target, reason)
        applied = AppliedSignal(self.time_s, policy_action, normal, priority_action, target,
                                self.green, self.stage, reason)
        if self.before_step is not None:
            self.before_step(traffic, applied)
        self.connection.simulationStep()
        self.time_s += 1
        self._verify()
        return SignalTick(traffic, applied)

    @staticmethod
    def _validate_action(action: int) -> int:
        if isinstance(action, bool) or not isinstance(action, Integral) or not 0 <= action < ACTION_COUNT:
            raise ValueError("Expected a controller action in 0..3")
        return int(action)

    def step(
        self, normal_action: int, *, choose: Callable[[VehicleSnapshot], int | None] | None = None,
    ) -> SignalTick:
        """Advance a second, allowing a fresh request on eligible ordinary green boundaries."""
        if self.closed:
            raise RuntimeError("SignalManager is closed")
        action = self._validate_action(normal_action)
        try:
            return self._advance(action, choose)
        except Exception as exc:
            self.closed = True
            self._end_override()
            self._emit("failed", reason=str(exc), stage=self.stage.value, action=self.action)
            raise

    def finish(self) -> VehicleSnapshot | None:
        """Consume the final snapshot and censor open detections without taking another step."""
        if self.closed:
            return
        self.closed = True
        try:
            self._verify()
            final = self._observe()
        except Exception as exc:
            self._emit("failed", reason=str(exc), stage=self.stage.value, action=self.action)
            raise
        self.priority.finish(self.time_s)
        self._end_override()
        self._emit("finished", stage=self.stage.value, action=self.action, elapsed_s=self.time_s - self.state.since_s)
        return final
