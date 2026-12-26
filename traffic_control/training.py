"""Balanced six-cell training with isolated SUMO runs and atomic validation checkpoints."""
import csv
from dataclasses import asdict
import hashlib
import json
import logging
from pathlib import Path
import platform
import shutil
import tempfile
import time

import numpy as np
import tensorflow as tf

from .config import SCENARIO_CELLS, Settings
from .dqn import DQN
from .episode import run_scenario
from .metrics import collect
from .scenario_generator import prepare_scenario
from .seeding import RunSeeds
from .simulator import SUMO_VERSION


def schedule(settings: Settings) -> list[tuple[str, str, int]]:
    training = settings.training
    if training.episodes < len(SCENARIO_CELLS):
        raise ValueError("Multi-scenario training requires at least six episodes")
    rng = np.random.default_rng(np.random.SeedSequence([training.training_seed, 71]))
    plan = []
    for block in range((training.episodes + 5) // 6):
        cells = list(SCENARIO_CELLS)
        if training.sampling == "shuffled":
            rng.shuffle(cells)
        for demand, distribution in cells:
            if len(plan) == training.episodes:
                break
            settings.seeds.scenario_seed("training", demand, distribution, block)
            plan.append((demand, distribution, block))
    return plan


def write_json(path: Path, value: object) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(path)


def weight_digest(agent: DQN) -> str:
    digest = hashlib.sha256()
    for weight in agent.online.get_weights():
        digest.update(weight.tobytes())
    return digest.hexdigest()


def run_cell(agent, settings, root, split, cell, repetition, episode, epsilon, view=None):
    started = time.monotonic()
    bundle = prepare_scenario(settings.scenario, settings.seeds, split, *cell, repetition, root / "inputs")
    training = split == "training"
    gui = settings.training.gui if training else settings.testing.gui
    if training and view is not None:
        gui = (view.gui if view.gui is not None else gui) and (not view.episodes or episode in view.episodes)
    result = run_scenario(bundle.directory, settings, policy=lambda state: agent.choose_action(state, epsilon),
                          gui=gui, view=view if training else None, episode=episode,
                          purpose="training" if settings.scenario.emergency_probability == .005 else "smoke-training")
    losses = []
    if training:
        for interval in result.intervals:
            agent.replay.append(interval.transition)
        for _ in range(settings.training.updates_per_episode):
            loss = agent.learn()
            if loss is not None:
                losses.append({"episode": episode, "update": agent.updates, "batch_mse": loss})
    reward = result.episode_reward
    cfg = settings.reward
    utility = -(cfg.normal_wait * reward.normal_wait_vehicle_seconds +
                cfg.emergency_wait * reward.emergency_wait_vehicle_seconds) / cfg.wait_scale_vehicle_seconds
    utility -= cfg.queue * reward.queued_vehicle_seconds / cfg.queue_scale_vehicle_seconds
    row = dict(episode=episode, split=split, demand=cell[0], distribution=cell[1], epsilon=epsilon,
               seed=bundle.metadata["sumo_seed"], route_sha256=bundle.metadata["route_sha256"],
               horizon_s=reward.elapsed_s, reward=utility, discounted_return=reward.discounted_return,
               mean_queue_vehicles=reward.average_queue_vehicles, decisions=len(result.intervals),
               replay_size=len(agent.replay), cumulative_updates=agent.updates)
    metrics, vehicles = collect(bundle.metadata, result)
    row.update(metrics)
    records = root / "runs" / f"{episode:08d}-{split}-{cell[0]}-{cell[1]}"
    records.mkdir(parents=True, exist_ok=True)
    write_csv(records / "vehicles.csv", vehicles, list(vehicles[0]) if vehicles else ["id"])
    write_json(records / "events.json", result.events)
    write_csv(records / "episode.csv", [row], list(row))
    write_json(records / "runtime.json", {"elapsed_wall_s": time.monotonic() - started})
    return row, losses


def train_pipeline(settings: Settings, output: Path, resume: bool, device: str, view=None) -> None:
    plan = schedule(settings)
    cfg = settings.training
    seeds = RunSeeds.derive(cfg.training_seed, 0, 0)
    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
    else:
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            raise ValueError("Requested GPU is unavailable")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logging.info("Training device: %s", gpus)
    seeds.apply(tensorflow=True)
    config = json.loads(json.dumps(asdict(settings)))
    snapshot = dict(settings=config, device=device, python=platform.python_version(), tensorflow=tf.__version__,
                    keras=tf.keras.version(), numpy=np.__version__, sumo=SUMO_VERSION, seeds=asdict(seeds))
    if resume:
        if json.loads((output / "configuration.json").read_text()) != snapshot:
            raise ValueError("Resume requires the original configuration, device and software versions")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "configuration.json", snapshot)
    # Exclusive creation prevents two trainers publishing the same episode range.
    lock = output / ".training.lock"
    with lock.open("x") as stream:
        import os
        stream.write(str(os.getpid()))
    try:
        _train(settings, output, plan, seeds, view)
        write_json(output / "status.json", {"status": "complete", "episodes": len(plan)})
    except BaseException as exc:
        write_json(output / "status.json", {"status": "partial", "error": str(exc)})
        raise
    finally:
        lock.unlink()


def _train(settings, root, plan, seeds, view):
    cfg = settings.training
    checkpoints = sorted(root.glob("checkpoint-[0-9]*"))
    agent = DQN(settings, seeds)
    initial_digest = weight_digest(agent)
    rows, loss_rows, scores = [], [], []
    start = 0
    for checkpoint in checkpoints:
        history = json.loads((checkpoint / "history.json").read_text())
        rows.extend(history["episodes"])
        loss_rows.extend(history["losses"])
        scores.append((history["score"], checkpoint.name))
        start = history["completed"]
    if checkpoints:
        latest = checkpoints[-1]
        agent = DQN.load(latest / "model", settings)
        agent.replay.restore(latest / "replay.npz")
        agent.exploration.bit_generator.state = history["exploration_rng"]
        agent.replay.rng.bit_generator.state = history["replay_rng"]
    write_json(root / "status.json", {"status": "running", "resumed_after": start})
    logging.info("Training ready: %d/%d episodes committed, output %s", start, len(plan), root)
    batch_rows, batch_losses = [], []
    for index in range(start, len(plan)):
        episode = index + 1
        demand, distribution, repetition = plan[index]
        logging.info("Starting episode %d/%d %s %s, epsilon %.4f",
                     episode, len(plan), demand, distribution, agent.epsilon_for_episode(index))
        row, losses = run_cell(agent, settings, root, "training", (demand, distribution), repetition,
                               episode, agent.epsilon_for_episode(index), view)
        batch_rows.append(row)
        batch_losses.extend(losses)
        logging.info("Episode %d/%d %s %s, reward %.3f, updates %d",
                     episode, len(plan), demand, distribution, row["reward"], agent.updates)
        if episode % cfg.validation_interval and episode != len(plan):
            continue
        validation = []
        for validation_index, cell in enumerate(SCENARIO_CELLS, start=1):
            logging.info("Episode %d/%d validation %d/%d: %s %s",
                         episode, len(plan), validation_index, len(SCENARIO_CELLS), *cell)
            validation.append(run_cell(agent, settings, root, "validation", cell, 0, episode, 0)[0])
        score = float(np.mean([r["reward"] / r["horizon_s"] for r in validation]))
        batch_rows.extend(validation)
        history = dict(completed=episode, score=score, episodes=batch_rows, losses=batch_losses,
                       exploration_rng=agent.exploration.bit_generator.state, replay_rng=agent.replay.rng.bit_generator.state)
        checkpoint = root / f"checkpoint-{episode:08d}"
        with tempfile.TemporaryDirectory(dir=root) as temp:
            stage = Path(temp) / "checkpoint"
            stage.mkdir()
            agent.save(stage / "model")
            agent.replay.save(stage / "replay.npz")
            write_json(stage / "history.json", history)
            stage.rename(checkpoint)
        logging.info("Published %s, validation score %.6f", checkpoint.name, score)
        rows.extend(batch_rows)
        loss_rows.extend(batch_losses)
        scores.append((score, checkpoint.name))
        batch_rows, batch_losses = [], []
        if episode < len(plan) and (root / "stop-after-checkpoint").exists():
            (root / "stop-after-checkpoint").unlink()
            raise SystemExit("Stopped at published checkpoint")
    best_score, best = max(scores, key=lambda pair: pair[0])
    for name, source in (("best", best), ("final", scores[-1][1])):
        if not (root / name).exists():
            with tempfile.TemporaryDirectory(dir=root) as temp:
                stage = Path(temp) / "model"
                shutil.copytree(root / source / "model", stage)
                stage.rename(root / name)
    write_csv(root / "episodes.csv", rows, list(rows[0]))
    write_csv(root / "loss.csv", loss_rows, ["episode", "update", "batch_mse"])
    write_json(root / "selection.json", dict(best=best, best_validation_reward_per_second=best_score,
               final=scores[-1][1], initial_weights_sha256=initial_digest, final_weights_sha256=weight_digest(agent)))
