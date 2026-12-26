# Evidence gallery

This directory publishes a small, reviewed evidence set: **15 screenshots, 12 simulation videos, 10 architecture illustrations, one complete training-history figure and the CSV/JSON sources behind them**. Raw capture batches and local logs remain ignored by Git.

The pictures are actual SUMO renders. Blue vehicles are normal traffic; pink vehicles are emergencies. The **real world** scheme and close junction camera make lane arrows, signal colors and vehicle movement readable. Screenshots are kept at native resolution; the videos are silent H.264, 1920 × 1080, 25 s long, at four simulation seconds per playback second.

## Start here

- [Main project explanation and video previews](../README.md)
- [Every selected file, caption and checksum](EVIDENCE_INDEX.md)
- [Capture selection manifest](gallery/selection.json)
- [CSV/JSON evidence sources](gallery/data/)

## Six traffic scenarios

These frozen-DQN snapshots illustrate the scenario layouts and queues. They are not a statistical comparison between demand levels or controllers.

| Symmetric approaches | Asymmetric approaches |
|---|---|
| **Low demand** — 36 scheduled vehicles, seed 100000 | **Low demand** — 36 scheduled vehicles, seed 100003 |
| ![Low symmetric](gallery/screenshots/low-symmetric.png) | ![Low asymmetric](gallery/screenshots/low-asymmetric.png) |
| **Moderate demand** — 54 scheduled vehicles, seed 100001 | **Moderate demand** — 54 scheduled vehicles, seed 100004 |
| ![Moderate symmetric](gallery/screenshots/moderate-symmetric.png) | ![Moderate asymmetric](gallery/screenshots/moderate-asymmetric.png) |
| **High demand** — 72 scheduled vehicles, seed 100002 | **High demand** — 72 scheduled vehicles, seed 100005 |
| ![High symmetric](gallery/screenshots/high-symmetric.png) | ![High asymmetric](gallery/screenshots/high-asymmetric.png) |

Every scenario has a [fixed-time and frozen-DQN video pair](../README.md#simulation-videos). The main README also shows two looping GIF previews of the high-asymmetric recordings, at 640 px wide and 8 fps with the same 25 s duration and 4× playback speed. Their JSON sidecars record the source MP4 hash and FFmpeg conversion command. Both sides use identical route bytes and SUMO seeds. They use shared emergency arbitration, so a fixed-time clip can also show emergency preemption.

## Follow one emergency

High-asymmetric scenario, seed 100005, frozen DQN, `vehicle_000006`:

| Event | Time (s) | Evidence |
|---|---:|---|
| Detected on the south approach | 48 | Event trace; 138.38 m from the stop line, outside the close camera |
| Outgoing N/S left group turns yellow | 56 | [Yellow screenshot](gallery/screenshots/priority-yellow.png) |
| All signals red after four seconds of yellow | 60 | [All-red screenshot](gallery/screenshots/priority-all-red.png) |
| N/S through/right group receives green and grants the emergency | 62 | [Grant screenshot](gallery/screenshots/priority-grant.png) |
| Vehicle enters the junction | 64 | [Junction entry](gallery/screenshots/priority-junction-entry.png) |
| Vehicle appears on its intended outgoing edge | 71 | [Observed exit](gallery/screenshots/priority-junction-exit.png) |

The observed detection-to-exit interval for this trip is **23 s**. The same event record includes other emergencies in the batch. Entry/exit and a green grant are different observations. [Read the complete event trace](gallery/data/priority-events.json).

## Training and model selection

![Completed CPU run](gallery/figures/training-history.png)

The figure uses 120 completed CPU training episodes, 60 six-scenario validation rows and 3,808 recorded optimizer updates. Checkpoint 96 was selected by the mean greedy validation reward per simulated second; checkpoint 120 is the final model. These diagnostics condition on one training initialization and varying training scenarios.

| Source | What it contains |
|---|---|
| [Training episodes](gallery/data/training-episodes.csv) | Reward, seeds, per-class waits/counts, queue exposure and censoring |
| [Replay loss](gallery/data/training-loss.csv) | Per-update minibatch MSE |
| [Selection](gallery/data/model-selection.json) | Selected/final checkpoint and weight hashes |
| [Training configuration](gallery/data/training-configuration.json) | Exact CPU run settings, device and software versions |
| [GPU verification](gallery/data/gpu-verification.json) | RTX 3050 CUDA matrix result and completed short GPU training check |
| [Validation](gallery/data/validation.json) | 117 passing tests and checked GUI replay/media properties |

The separate full GPU run was cancelled and its partial outputs were deleted at the user's request. The completed CPU history, frozen-policy demonstrations and completed GPU smoke evidence are retained.

## Architecture illustrations

These SVGs explain implementation contracts; they are diagrams rather than runtime measurements.

[System architecture](gallery/diagrams/system_architecture.svg) · [SUMO/TraCI](gallery/diagrams/sumo_traci.svg) · [DQN network](gallery/diagrams/dqn_architecture.svg) · [State/action/reward](gallery/diagrams/state_action_reward.svg) · [Replay and target](gallery/diagrams/replay_target.svg) · [Scenario generation](gallery/diagrams/scenario_generation.svg) · [Emergency detection](gallery/diagrams/emergency_detection.svg) · [Safe preemption](gallery/diagrams/safe_preemption.svg) · [Paired testing](gallery/diagrams/paired_testing.svg) · [Evaluation](gallery/diagrams/evaluation.svg)

## Provenance and reproduction

The demonstrations use **90 s demand + 150 s clearance**, **36/54/72 vehicles**, and **emergency probability 0.12**. Production defaults use 5,400 s demand + 300 s clearance, 500/1,000/1,500 vehicles and probability 0.005. These demonstration counts and recordings are excluded from the planned held-out research estimates.

The frozen model is the completed CPU run's checkpoint 96, whose hash is recorded in the [demonstration configuration](gallery/data/demonstration-configuration.json). Each PNG/MP4 has an adjacent JSON sidecar with controller, scenario, seed, trigger time, route checksum, camera settings and media hash. [Demonstration run measurements](gallery/data/demonstration-runs.csv) retain class denominators and unfinished trips. [Capture review inventory](gallery/data/capture-review.csv) records reviewed originals and the selection decision.

The source CPU run used Python 3.12.16, TensorFlow 2.16.1, Keras 3.3.3 and SUMO 1.25.0. These demonstration replays use Python 3.11.18 and SUMO 1.28.0. They are explicitly visual demonstrations, not a rerun of the original research comparison.

From the repository root, after training a compatible model:

```bash
unset SUMO_HOME
.venv/bin/python scripts/regenerate_evidence.py \
  --model results/training/my-run/best --window-screenshots
.venv/bin/python scripts/plot_training_evidence.py
.venv/bin/python scripts/evidence_index.py
python3 scripts/check_repository.py
```

New recordings go to ignored raw folders. Review them before changing `gallery/selection.json` and the published gallery. Keep complete model bundles and research run data locally. Repeated empty frames, duplicate viewport/window versions and superseded pilot media are omitted from the upload.

## What the evidence supports

The captures demonstrate a working junction view, ordinary queues, shared emergency arbitration, clearance stages and vehicle crossings. The CPU history demonstrates completed neural training and validation selection. The GPU record demonstrates CUDA execution and a completed short learning run.

The full held-out six-scenario × ten-seed controller comparison remains pending. No waiting-time reduction percentage or superiority claim is supported by this demonstration gallery.
