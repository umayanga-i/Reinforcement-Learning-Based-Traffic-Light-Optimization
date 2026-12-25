from dataclasses import replace

import numpy as np

from traffic_control.config import ROOT, SCENARIO_CELLS, load_settings
from traffic_control.observation import STATE_DIM
from traffic_control.replay import ReplayBuffer, Transition
from traffic_control.training import schedule


def test_schedule_covers_cells_and_split_seeds():
    settings = load_settings()
    for mode in ("cyclic", "shuffled"):
        configured = replace(settings, training=replace(settings.training, episodes=14, sampling=mode))
        plan = schedule(configured)
        assert plan == schedule(configured)
        for offset in (0, 6):
            assert {(d, p) for d, p, _ in plan[offset:offset + 6]} == set(SCENARIO_CELLS)
        seeds = {settings.seeds.scenario_seed("training", *cell) for cell in plan}
        assert len(seeds) == 14
        assert seeds.isdisjoint(settings.seeds.range_for("testing"))
        assert seeds.isdisjoint(settings.seeds.range_for("validation"))
    assert load_settings(ROOT / "configs/smoke_training").training.episodes == 6


def test_replay_restore_preserves_wrapped_fifo_and_sampling(tmp_path):
    state = np.zeros(STATE_DIM, dtype=np.float32)
    replay = ReplayBuffer(4, np.random.default_rng(7))
    for i in range(7):
        replay.append(Transition(state, i % 4, -i, state if i % 2 else None, i + 1))
    replay.save(tmp_path / "replay.npz")
    restored = ReplayBuffer(4, np.random.default_rng(7))
    restored.restore(tmp_path / "replay.npz")
    for buffer in (replay, restored):
        buffer.append(Transition(state, 2, -9, None, 1))
    assert [(r.elapsed_s, r.terminal) for r in replay.sample(4)] == [
        (r.elapsed_s, r.terminal) for r in restored.sample(4)]
