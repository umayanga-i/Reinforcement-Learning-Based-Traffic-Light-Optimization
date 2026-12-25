"""TensorFlow/Keras DQN, target-network updates and versioned model bundles."""
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .config import Seeds, Settings, Training
from .observation import FEATURE_NAMES, STATE_DIM, STATE_VERSION, StateVector
from .replay import ReplayBuffer, Transition, checked_state, q_targets
from .reward import REWARD_VERSION, STOPPED_SPEED_MPS
from .seeding import RunSeeds
from .signal_plan import ACTION_COUNT, ACTION_ORDER
from .simulator import NETWORK_SHA256

BUNDLE_VERSION = 1
ACTION_VERSION = 1
MODEL_FILE = "online.keras"
TARGET_FILE = "target.weights.h5"


def _contract(settings: Settings) -> dict:
    return {
        "bundle_version": BUNDLE_VERSION,
        "state_version": STATE_VERSION,
        "input_dimension": STATE_DIM,
        "features": list(FEATURE_NAMES),
        "observation": asdict(settings.observation),
        "action_version": ACTION_VERSION,
        "action_order": list(ACTION_ORDER),
        "reward_version": REWARD_VERSION,
        "reward": asdict(settings.reward),
        "stopped_speed_mps": STOPPED_SPEED_MPS,
        "network_sha256": NETWORK_SHA256,
        "signal": asdict(settings.signal),
        "emergency": asdict(settings.emergency),
        "step_s": 1,
        "decision_seconds": settings.training.decision_seconds,
        "discount_per_second": settings.training.discount_per_second,
        "tensorflow": tf.__version__,
        "keras": keras.version(),
    }


def _network(training: Training, seed: int) -> keras.Sequential:
    rng = np.random.default_rng(seed)
    layers = [keras.Input(shape=(STATE_DIM,), dtype="float32")]
    for width in (*training.hidden_widths, ACTION_COUNT):
        hidden = len(layers) <= len(training.hidden_widths)
        initializer = keras.initializers.GlorotUniform(seed=int(rng.integers(0, 2**31)))
        layers.append(keras.layers.Dense(width, activation="relu" if hidden else "linear",
                                        kernel_initializer=initializer))
    return keras.Sequential(layers, name="emergency_dqn")


def _file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class DQN:
    def __init__(self, settings: Settings, seeds: RunSeeds):
        self.settings = settings
        self.seeds = seeds
        self.online = _network(settings.training, seeds.tensorflow)
        self.online.compile(optimizer=keras.optimizers.Adam(settings.training.learning_rate),
                            loss="mean_squared_error")
        self.online.optimizer.build(self.online.trainable_variables)
        self.target = _network(settings.training, seeds.tensorflow)
        self.target.set_weights(self.online.get_weights())
        self.replay = ReplayBuffer(settings.training.replay_capacity, np.random.default_rng(seeds.numpy))
        self.exploration = np.random.default_rng(seeds.python)
        self.updates = 0

    def q_values(self, state: StateVector) -> StateVector:
        """Predict one finite vector of Q-values in the verified legacy action order."""
        values = self.online(checked_state(state)[None, :], training=False).numpy()[0]
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite online Q-values")
        return values

    def choose_action(self, state: StateVector, epsilon: float = 0.0) -> int:
        """Sample a uniformly random request with probability epsilon, otherwise use argmax."""
        if not 0 <= epsilon <= 1:
            raise ValueError("Epsilon must be in [0, 1]")
        if epsilon > 0 and self.exploration.random() < epsilon:
            checked_state(state)
            return int(self.exploration.integers(ACTION_COUNT))
        return int(np.argmax(self.q_values(state)))

    def epsilon_for_episode(self, episode: int) -> float:
        """Linearly interpolate from configured start to end over the training schedule."""
        training = self.settings.training
        if not 0 <= episode < training.episodes:
            raise ValueError("Episode is outside the configured epsilon schedule")
        proportion = episode / max(1, training.episodes - 1)
        return (1 - proportion) * training.epsilon_start + proportion * training.epsilon_end

    def learn(self) -> float | None:
        """Take one uniform replay update if warmup is satisfied. Return batch MSE."""
        training = self.settings.training
        if len(self.replay) < training.warmup:
            return None
        batch = self.replay.sample(training.batch_size)
        states = np.stack([row.state for row in batch])
        current_q = self.online(states, training=False).numpy()
        following = [row.next_state for row in batch if not row.terminal]
        bootstrap_q = (self.target(np.stack(following), training=False).numpy().max(axis=1)
                       if following else np.empty(0, dtype=np.float32))
        targets = q_targets(current_q, batch, bootstrap_q, training.discount_per_second)
        if not np.isfinite(targets).all():
            raise FloatingPointError("Nonfinite DQN training targets")
        self.online.reset_metrics()
        loss = float(self.online.train_on_batch(states, targets))
        if not math.isfinite(loss):
            raise FloatingPointError("Nonfinite DQN training loss")
        self.updates += 1
        if self.updates % training.target_sync_updates == 0:
            self.target.set_weights(self.online.get_weights())
        return loss

    def save(self, path: Path) -> None:
        """Atomically publish model, optimizer, target weights and compatibility metadata."""
        if path.exists():
            raise FileExistsError(f"Checkpoint already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            bundle = Path(directory) / "bundle"
            bundle.mkdir()
            self.online.save(bundle / MODEL_FILE)
            self.target.save_weights(bundle / TARGET_FILE)
            metadata = {
                "compatibility": _contract(self.settings),
                "training": asdict(self.settings.training),
                "seeds": asdict(self.seeds),
                "scenario_seeds": asdict(self.settings.seeds),
                "updates": self.updates,
                "replay_and_rng_state_saved": False,
                "files_sha256": {name: _file_digest(bundle / name) for name in (MODEL_FILE, TARGET_FILE)},
            }
            (bundle / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                                                  encoding="utf-8")
            bundle.rename(path)

    @classmethod
    def load(cls, path: Path, settings: Settings) -> "DQN":
        """Validate the checkpoint contract before loading a Keras model."""
        if not path.is_dir() or not (path / "metadata.json").is_file():
            raise ValueError("Expected a versioned DQN bundle with metadata.json; legacy models require their encoder")
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        expected = _contract(settings)
        actual = metadata.get("compatibility") if isinstance(metadata, dict) else None
        if not isinstance(actual, dict):
            raise ValueError("Missing DQN compatibility metadata")
        if actual != expected:
            mismatches = sorted(key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key))
            raise ValueError(f"Incompatible DQN checkpoint: {', '.join(mismatches)}")
        try:
            training_values = dict(metadata["training"])
            training_values["hidden_widths"] = tuple(training_values["hidden_widths"])
            training = Training(**training_values)
            seeds = RunSeeds(**metadata["seeds"])
            scenario_seeds = Seeds(**metadata["scenario_seeds"])
            updates = metadata["updates"]
            if (training.decision_seconds != settings.training.decision_seconds
                    or training.discount_per_second != settings.training.discount_per_second
                    or type(updates) is not int or updates < 0
                    or any(type(seed) is not int or not 0 <= seed < 2**31 for seed in vars(seeds).values())):
                raise ValueError("Invalid checkpoint training state")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid DQN training metadata") from exc
        digests = metadata.get("files_sha256")
        if not isinstance(digests, dict):
            raise ValueError("Missing DQN metadata file checksums")
        for name in (MODEL_FILE, TARGET_FILE):
            file = path / name
            if not file.is_file() or _file_digest(file) != digests.get(name):
                raise ValueError(f"DQN checkpoint file missing or checksum mismatch: {name}")

        agent = cls(replace(settings, training=training, seeds=scenario_seeds), seeds)
        online = keras.models.load_model(path / MODEL_FILE, safe_mode=True)
        activations = ["relu"] * len(training.hidden_widths) + ["linear"]
        if (online.input_shape != (None, STATE_DIM) or online.output_shape != (None, ACTION_COUNT)
                or len(online.layers) != len(activations)
                or any(not isinstance(layer, keras.layers.Dense) or layer.units != width
                       or layer.activation.__name__ != activation
                       for layer, width, activation in zip(
                           online.layers, (*training.hidden_widths, ACTION_COUNT), activations, strict=True,
                       ))
                or not isinstance(online.optimizer, keras.optimizers.Adam)
                or online.loss != "mean_squared_error"
                or not math.isclose(float(online.optimizer.learning_rate.numpy()), training.learning_rate,
                                    rel_tol=1e-6)
                or int(online.optimizer.iterations.numpy()) != updates):
            raise ValueError("Checkpoint network or optimizer does not match its metadata")
        agent.online = online
        agent.target.load_weights(path / TARGET_FILE)
        agent.updates = updates
        return agent
