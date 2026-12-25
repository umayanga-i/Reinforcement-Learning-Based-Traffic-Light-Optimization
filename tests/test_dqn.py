"""Replay, forward learning, target synchronization and persistence."""
from dataclasses import replace
import json

import numpy as np
import pytest

from traffic_control.config import load_settings
from traffic_control.dqn import DQN
from traffic_control.observation import STATE_DIM
from traffic_control.replay import ReplayBuffer, Transition, q_targets
from traffic_control.seeding import RunSeeds


def small_settings():
    settings = load_settings()
    return replace(settings, training=replace(settings.training, hidden_widths=(16,), episodes=3,
                                              batch_size=4, warmup=4, replay_capacity=8,
                                              learning_rate=.03, target_sync_updates=2))


def test_forward_outputs_use_emergency_inputs_and_epsilon_is_seeded():
    settings = small_settings()
    seeds = RunSeeds.derive(13, 0, 0)
    agent = DQN(settings, seeds)
    replica = DQN(settings, seeds)
    base = np.zeros(STATE_DIM, dtype=np.float32)
    emergency = base.copy()
    emergency[84:89] = [1, .5, .85, .2, 1]
    assert agent.q_values(base).shape == (4,)
    assert not np.allclose(agent.q_values(base), agent.q_values(emergency))
    np.testing.assert_array_equal(agent.q_values(emergency), replica.q_values(emergency))
    assert agent.choose_action(emergency, epsilon=0) == np.argmax(agent.q_values(emergency))
    exploratory = [agent.choose_action(emergency, epsilon=1) for _ in range(20)]
    assert len(set(exploratory)) == 4
    assert exploratory == [replica.choose_action(emergency, epsilon=1) for _ in range(20)]
    assert [agent.epsilon_for_episode(i) for i in range(3)] == [1, .505, .01]
    with pytest.raises(ValueError, match="153"):
        agent.choose_action(np.zeros(80))


def test_replay_is_bounded_copies_states_and_samples_without_replacement():
    replay = ReplayBuffer(3, np.random.default_rng(15))
    state = np.zeros(STATE_DIM, dtype=np.float32)
    for action in range(4):
        state[0] = action / 4
        replay.append(Transition(state, action, -action, state, 2))
    state[:] = 1
    batch = replay.sample(3)
    assert len(replay) == 3 and {row.requested_action for row in batch} == {1, 2, 3}
    for row in batch:
        assert row.state[0] == row.next_state[0] == row.requested_action / 4
    with pytest.raises(ValueError, match="duration"):
        replay.append(Transition(state, 0, 0, None, 0))
    with pytest.raises(ValueError, match="sample size"):
        replay.sample(4)


def test_targets_discount_variable_durations_and_never_bootstrap_terminal():
    state = np.zeros(STATE_DIM, dtype=np.float32)
    current_q = np.full((3, 4), 9, dtype=np.float32)
    data = (Transition(state, 2, -1, state, 2), Transition(state, 0, -3, None, 10),
            Transition(state, 1, -2, state, 1))
    targets = q_targets(current_q, data, np.array([8, 6], dtype=np.float32), .5)
    np.testing.assert_array_equal(targets, [[9, 9, 1, 9], [-3, 9, 9, 9], [9, 1, 9, 9]])


def test_synthetic_learning_sync_and_model_round_trip(tmp_path):
    settings = small_settings()
    agent = DQN(settings, RunSeeds.derive(25, 0, 0))
    state = np.zeros(STATE_DIM, dtype=np.float32)
    state[84] = 1
    initial_q = float(agent.q_values(state)[2])
    sample = Transition(state, 2, -1, None, 3)
    assert agent.learn() is None
    for _ in range(settings.training.warmup):
        agent.replay.append(sample)
    original_target = agent.target.get_weights()
    loss = agent.learn()
    assert loss > 0 and agent.updates == 1
    for initial, actual in zip(original_target, agent.target.get_weights(), strict=True):
        np.testing.assert_array_equal(initial, actual)
    agent.learn()
    for online, target in zip(agent.online.get_weights(), agent.target.get_weights(), strict=True):
        np.testing.assert_array_equal(online, target)
    for _ in range(33):
        agent.learn()
    learned_q = float(agent.q_values(state)[2])
    print(f"Synthetic terminal target -1.0, initial Q {initial_q:.6f}, learned Q {learned_q:.6f}")
    assert abs(learned_q + 1) < .2 * abs(initial_q + 1)

    path = tmp_path / "checkpoint"
    agent.save(path)
    restored = DQN.load(path, load_settings())
    np.testing.assert_array_equal(agent.q_values(state), restored.q_values(state))
    for a, b in zip(agent.target.get_weights(), restored.target.get_weights(), strict=True):
        np.testing.assert_array_equal(a, b)
    assert restored.updates == agent.updates == int(restored.online.optimizer.iterations.numpy())
    for a, b in zip(agent.online.optimizer.variables, restored.online.optimizer.variables, strict=True):
        np.testing.assert_array_equal(a.numpy(), b.numpy())
    assert len(restored.replay) == 0
    with pytest.raises(FileExistsError):
        restored.save(path)
    with pytest.raises(ValueError, match="legacy"):
        DQN.load(tmp_path / "trained_model.h5", settings)
    with pytest.raises(ValueError, match="reward"):
        DQN.load(path, replace(settings, reward=replace(settings.reward, emergency_wait=6)))

    metadata_path = path / "metadata.json"
    contents = metadata_path.read_text(encoding="utf-8")
    metadata = json.loads(contents)
    assert metadata["compatibility"]["input_dimension"] == 153
    metadata["compatibility"]["action_order"].reverse()
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="action_order"):
        DQN.load(path, settings)
    metadata_path.write_text(contents, encoding="utf-8")
    target_path = path / "target.weights.h5"
    target_path.write_bytes(target_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        DQN.load(path, settings)
