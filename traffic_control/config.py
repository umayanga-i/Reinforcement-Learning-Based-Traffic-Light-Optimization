"""Typed INI settings shared by every command."""
import math
from configparser import ConfigParser
from dataclasses import MISSING, dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARMS = ("N", "E", "S", "W")
DEMAND_LEVELS = ("low", "moderate", "high")
DISTRIBUTIONS = ("symmetric", "asymmetric")
SCENARIO_CELLS = tuple((level, profile) for profile in DISTRIBUTIONS for level in DEMAND_LEVELS)
SEED_SPLITS = ("training", "validation", "testing")
# For an inbound arm in clockwise compass order.
MOVEMENT_OFFSETS = {"r": -1, "s": 2, "l": 1}


@dataclass(frozen=True)
class Training:
    episodes: int
    hidden_widths: tuple[int, ...]
    learning_rate: float
    discount_per_second: float
    batch_size: int
    replay_capacity: int
    warmup: int
    target_sync_updates: int
    epsilon_start: float
    epsilon_end: float
    gui: bool
    decision_seconds: int = 10
    sampling: str = "shuffled"
    updates_per_episode: int = 32
    validation_interval: int = 12
    training_seed: int = 42

    def __post_init__(self) -> None:
        if self.sampling not in ("shuffled", "cyclic") or not 0 <= self.training_seed < 2**31:
            raise ValueError("Invalid sampling mode or training seed")
        counts = (self.updates_per_episode, self.validation_interval, self.episodes, self.batch_size, self.replay_capacity, self.warmup,
                  self.target_sync_updates, self.decision_seconds, *self.hidden_widths)
        if not self.hidden_widths or any(type(value) is not int or value <= 0 for value in counts):
            raise ValueError("training counts, decision times and model widths must be positive integers")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be positive and finite")
        if not self.batch_size <= self.warmup <= self.replay_capacity:
            raise ValueError("require batch_size <= warmup <= replay_capacity")
        if not (0 <= self.epsilon_end <= self.epsilon_start <= 1 and 0 <= self.discount_per_second <= 1):
            raise ValueError("invalid exploration or discount")


@dataclass(frozen=True)
class Testing:
    gui: bool
    seeds_per_scenario: int


@dataclass(frozen=True)
class Scenario:
    demand_seconds: int
    clearance_seconds: int
    emergency_probability: float
    low: int
    moderate: int
    high: int
    arrival_distribution: str
    weibull_shape: float
    departure_speed_mps: float
    symmetric: tuple[float, ...]
    asymmetric: tuple[float, ...]
    movement_probabilities: tuple[float, ...]
    destination_weights_n: tuple[float, ...]
    destination_weights_e: tuple[float, ...]
    destination_weights_s: tuple[float, ...]
    destination_weights_w: tuple[float, ...]

    def destination_probabilities(self, origin: int) -> tuple[float, ...]:
        weights = getattr(self, f"destination_weights_{ARMS[origin].lower()}")
        combined = [0.0] * len(ARMS)
        for offset, probability in zip(MOVEMENT_OFFSETS.values(), self.movement_probabilities, strict=True):
            destination = (origin + offset) % len(ARMS)
            combined[destination] = probability * weights[destination]
        total = sum(combined)
        if total <= 0:
            raise ValueError(f"No enabled movement and destination for approach {ARMS[origin]}")
        return tuple(value / total for value in combined)


@dataclass(frozen=True)
class Signal:
    min_green_seconds: int
    max_green_seconds: int
    yellow_seconds: int
    all_red_seconds: int
    clearance_timeout_seconds: int = 120


@dataclass(frozen=True)
class Emergency:
    detection_metres: float
    max_hold_seconds: int
    cooldown_seconds: int
    max_consecutive_grants: int
    max_red_seconds: int


@dataclass(frozen=True)
class Reward:
    normal_wait: float
    emergency_wait: float
    queue: float
    wait_scale_vehicle_seconds: float
    queue_scale_vehicle_seconds: float

    def __post_init__(self) -> None:
        if (any(not math.isfinite(value) or value < 0 for value in vars(self).values())
                or self.emergency_wait <= self.normal_wait
                or min(self.wait_scale_vehicle_seconds, self.queue_scale_vehicle_seconds) <= 0):
            raise ValueError("reward scales must be positive and emergency waiting penalty must exceed normal")


@dataclass(frozen=True)
class Observation:
    queue_scale_vehicles: float = 30
    emergency_count_scale: float = 4
    emergency_wait_scale_seconds: float = 60
    emergency_range_metres: float = 750

    def __post_init__(self) -> None:
        if (any(not math.isfinite(value) or value <= 0 for value in vars(self).values())
                or self.emergency_count_scale <= 1):
            raise ValueError("observation scales must be positive and emergency count scale must exceed one")


@dataclass(frozen=True)
class Seeds:
    training: int
    training_count: int
    validation: int
    validation_count: int
    testing: int
    testing_count: int

    def range_for(self, split: str) -> range:
        if split not in SEED_SPLITS:
            raise ValueError(f"Unknown seed split: {split}")
        start = getattr(self, split)
        return range(start, start + getattr(self, f"{split}_count"))

    def scenario_seed(self, split: str, level: str, profile: str, repetition: int) -> int:
        block = self.range_for(split)
        cell = SCENARIO_CELLS.index((level, profile))
        if not 0 <= repetition < len(block) // len(SCENARIO_CELLS):
            raise ValueError(f"Repetition {repetition} is outside the {split} seed range")
        return block[repetition * len(SCENARIO_CELLS) + cell]


@dataclass(frozen=True)
class Smoke:
    steps: int
    gui: bool
    seed: int


@dataclass(frozen=True)
class FixedTime:
    sequence: tuple[int, ...] = (0, 1, 2, 3)
    green_seconds: tuple[int, ...] = (10, 10, 10, 10)

    def validate(self, signal: Signal) -> None:
        if set(self.sequence) != set(range(4)) or len(self.sequence) != len(self.green_seconds):
            raise ValueError("Fixed-time slots must cover all four actions and have matching durations")
        if any(a == b for a, b in zip(self.sequence, self.sequence[1:] + self.sequence[:1])):
            raise ValueError("Adjacent fixed-time slots must have different actions")
        if any(not signal.min_green_seconds <= value <= signal.max_green_seconds for value in self.green_seconds):
            raise ValueError("Fixed green durations must lie within the shared green limits")


@dataclass(frozen=True)
class Settings:
    training: Training
    testing: Testing
    scenario: Scenario
    signal: Signal
    emergency: Emergency
    reward: Reward
    seeds: Seeds
    smoke: Smoke
    observation: Observation = Observation()
    fixed_time: FixedTime = FixedTime()


def _read(directory, name, schema):
    parser = ConfigParser(interpolation=None)
    filename = directory / f"{name}.ini"
    try:
        with filename.open(encoding="utf-8") as stream:
            parser.read_file(stream)
    except FileNotFoundError:
        if schema in (Observation, FixedTime):
            return schema()
        raise
    if parser.sections() != [name] or parser.defaults():
        raise ValueError(f"{filename}: expected only [{name}]")
    section = parser[name]
    if schema is Reward:
        for old, new in (("wait_scale", "wait_scale_vehicle_seconds"),
                         ("queue_scale", "queue_scale_vehicle_seconds")):
            if old in section and new not in section:
                section[new] = section.pop(old)
    layout = fields(schema)
    unexpected = set(section) - {field.name for field in layout}
    missing = {field.name for field in layout if field.default is MISSING and field.name not in section}
    if unexpected or missing:
        raise ValueError(f"{filename}: unexpected or missing keys {unexpected | missing}")
    values = {}
    for field in layout:
        if field.name not in section:
            continue
        raw = section[field.name]
        try:
            if field.type == bool:
                value = section.getboolean(field.name)
            elif field.type in (tuple[int, ...], tuple[float, ...]):
                cast = int if field.type == tuple[int, ...] else float
                value = tuple(cast(part) for part in raw.split(","))
            else:
                value = field.type(raw)
            if not isinstance(value, str):
                numbers = value if isinstance(value, tuple) else (value,)
                if any(not math.isfinite(n) or n < 0 for n in numbers):
                    raise ValueError("expected finite nonnegative values")
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{filename}: {field.name}: {exc}") from exc
        values[field.name] = value
    return schema(**values)


def load_settings(directory: Path = ROOT / "configs") -> Settings:
    settings = Settings(**{f.name: _read(directory, f.name, f.type) for f in fields(Settings)})
    s = settings.scenario
    positive = (s.demand_seconds, s.weibull_shape,
                settings.testing.seeds_per_scenario, settings.smoke.steps,
                *vars(settings.signal).values(), *vars(settings.emergency).values())
    if min(positive) <= 0:
        raise ValueError("counts, timings and detection distance must be positive")
    if s.emergency_probability > 1 or not s.low < s.moderate < s.high:
        raise ValueError("invalid emergency probability or demand ordering")
    if s.arrival_distribution not in ("weibull", "uniform"):
        raise ValueError("arrival_distribution must be weibull or uniform")
    for weights in (s.symmetric, s.asymmetric):
        if len(weights) != len(ARMS) or min(weights) <= 0 or not math.isclose(sum(weights), 1):
            raise ValueError("four positive N,E,S,W approach probabilities must sum to one")
    if max(s.symmetric) - min(s.symmetric) > 1e-9 or max(s.asymmetric) == min(s.asymmetric):
        raise ValueError("invalid symmetric or asymmetric distribution")
    if len(s.movement_probabilities) != len(MOVEMENT_OFFSETS) or not math.isclose(sum(s.movement_probabilities), 1):
        raise ValueError("three right/through/left movement probabilities must sum to one")
    for origin, arm in enumerate(ARMS):
        row = getattr(s, f"destination_weights_{arm.lower()}")
        if len(row) != len(ARMS) or row[origin] != 0:
            raise ValueError(f"Destination weights for {arm} need four values and a zero U-turn weight")
        s.destination_probabilities(origin)
    if settings.signal.min_green_seconds > settings.signal.max_green_seconds:
        raise ValueError("minimum green exceeds maximum green")
    blocks = sorted((settings.seeds.range_for(split) for split in SEED_SPLITS), key=lambda block: block.start)
    if settings.smoke.seed >= 2**31 or any(
        block.stop > 2**31 or block.stop - block.start < len(SCENARIO_CELLS) for block in blocks
    ):
        raise ValueError("seed ranges must fit in [0, 2**31) and cover all six cells")
    if any(left.stop > right.start for left, right in zip(blocks, blocks[1:])):
        raise ValueError("training, validation and testing seed ranges must be disjoint")
    if len(settings.seeds.range_for("testing")) < len(SCENARIO_CELLS) * settings.testing.seeds_per_scenario:
        raise ValueError("testing seed range cannot cover the configured repetitions in all six cells")
    settings.fixed_time.validate(settings.signal)
    return settings
