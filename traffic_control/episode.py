"""Run policy decisions through the shared signal manager and attribute elapsed rewards."""
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

from .config import Settings
from .fixed_time import FixedSchedule
from .scenario_generator import load_scenario
from .simulator import sumo_session
from .emergency_priority import VehicleSnapshot
from .observation import StateEncoder, StateVector
from .replay import Transition
from .reward import IntervalReward, WaitingLedger
from .signal_safety import AppliedSignal, SignalManager


@dataclass(frozen=True)
class DecisionInterval:
    start_s: int
    transition: Transition
    reward: IntervalReward


@dataclass(frozen=True)
class EpisodeResult:
    intervals: tuple[DecisionInterval, ...]
    forced_prefix: IntervalReward
    episode_reward: IntervalReward
    signal_trace: tuple[AppliedSignal, ...]
    stopped_seconds: dict[str, float]
    events: tuple[dict, ...]
    departed: set[str]
    arrived: set[str]
    inserted_s: dict[str, int]
    arrived_s: dict[str, int]
    exited_s: dict[str, int]
    teleported_s: dict[str, int]
    final_location: dict[str, str]


@dataclass
class OpenDecision:
    start_s: int
    state: StateVector
    action: int
    reward: IntervalReward

    def close(self, next_state: StateVector | None) -> DecisionInterval:
        return DecisionInterval(self.start_s, Transition(
            self.state, self.action, self.reward.discounted_return, next_state, self.reward.elapsed_s,
        ), self.reward)


def run_scenario(
    directory: Path, settings: Settings, *, policy: Callable[[StateVector], int] | None = None,
    gui: bool | None = None, view=None, episode: int = 0, purpose: str = "demonstration",
) -> EpisodeResult:
    """Run fixed-time by default, or a supplied DQN policy, against the same saved inputs."""
    artifact = load_scenario(directory)
    metadata = artifact.metadata
    config = metadata["configuration"]
    horizon_s = config["demand_seconds"] + config["clearance_seconds"]
    if horizon_s != metadata["horizon_seconds"] or metadata["sumo_seed"] != metadata["seed"]:
        raise ValueError("Inconsistent scenario horizon or simulator seed")
    if policy is None:
        settings.fixed_time.validate(settings.signal)
    with sumo_session(settings.testing.gui if gui is None else gui, metadata["sumo_seed"],
                      artifact.route_file) as connection:
        manager = SignalManager(connection, settings.signal, settings.emergency)
        if view is not None and gui:
            from .evidence import observe_view
            controller = "fixed-time" if policy is None else ("training-dqn" if episode else "greedy-dqn")
            with observe_view(manager, view, metadata, controller, episode, purpose) as observe:
                manager.before_step = observe
                return _run_episode(manager, settings, horizon_s, policy)
        return _run_episode(manager, settings, horizon_s, policy)


def run_dqn_episode(
    manager: SignalManager, settings: Settings, horizon_s: int, policy: Callable[[StateVector], int],
) -> EpisodeResult:
    """Run a finite episode; the supplied policy receives only ordinary decision boundaries."""
    return _run_episode(manager, settings, horizon_s, policy)


def _run_episode(
    manager: SignalManager, settings: Settings, horizon_s: int, policy: Callable[[StateVector], int] | None,
) -> EpisodeResult:
    if (isinstance(horizon_s, bool) or not isinstance(horizon_s, Integral) or horizon_s < 1
            or manager.time_s != 0 or manager.closed):
        raise ValueError("An episode requires a positive integer horizon and a fresh signal manager")
    if manager.timing != settings.signal or manager.priority.settings != settings.emergency:
        raise ValueError("Policy settings and signal manager settings differ")
    schedule = FixedSchedule(settings.fixed_time) if policy is None else None
    encoder = StateEncoder(settings) if policy is not None else None
    ledger = WaitingLedger(settings.reward)
    prefix = IntervalReward()
    total = IntervalReward()
    intervals: list[DecisionInterval] = []
    trace: list[AppliedSignal] = []
    opened: OpenDecision | None = None
    held_action = manager.action
    discount = settings.training.discount_per_second

    def choose(traffic: VehicleSnapshot) -> int | None:
        nonlocal opened
        if opened is not None and manager.time_s - opened.start_s < settings.training.decision_seconds:
            return None
        state = encoder.encode(traffic, manager.state, manager.time_s, manager.last_green_end_s,
                               ledger.stopped_seconds)
        state.setflags(write=False)
        action = policy(state)
        if action is None:
            raise ValueError("The policy must submit one of the four requests")
        if opened is not None:
            intervals.append(opened.close(state))
        opened = OpenDecision(manager.time_s, state, action, IntervalReward())
        return action

    inserted: dict[str, int] = {}
    arrivals: dict[str, int] = {}
    exits: dict[str, int] = {}
    teleports: dict[str, int] = {}

    def observe(snapshot: VehicleSnapshot, time_s: int) -> None:
        for vehicle in snapshot.teleported:
            teleports.setdefault(vehicle, time_s)
        for vehicle in snapshot.outbound:
            if vehicle not in teleports:
                exits.setdefault(vehicle, time_s)

    for _ in range(horizon_s):
        if schedule is None:
            tick = manager.step(held_action, choose=choose)
        else:
            tick = manager.step(schedule.request)
            schedule.observe(tick.signal)
        held_action = tick.signal.ordinary_action
        observe(tick.traffic, tick.signal.start_s)
        simulation = manager.connection.simulation
        inserted.update(dict.fromkeys(simulation.getDepartedIDList(), manager.time_s - 1))
        arrivals.update(dict.fromkeys(simulation.getArrivedIDList(), manager.time_s))
        trace.append(tick.signal)
        reward = ledger.measure(tick.traffic)
        total.add(reward, discount)
        active_reward = prefix if opened is None else opened.reward
        if schedule is None:
            active_reward.add(reward, discount)

    final = manager.finish()
    observe(final, manager.time_s)
    locations = {key: location for location, group in (
        ("inbound", final.inbound), ("internal", final.internal), ("outbound", final.outbound)
    ) for key in group}
    if opened is not None:
        intervals.append(opened.close(None))
    return EpisodeResult(tuple(intervals), prefix, total, tuple(trace), dict(ledger.stopped_seconds), tuple(manager.events),
                         set(inserted), set(arrivals), inserted, arrivals, exits, teleports, locations)
