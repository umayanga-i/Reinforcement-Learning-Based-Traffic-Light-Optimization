# Emergency-Aware Traffic-Light Optimization

A TensorFlow deep Q-network (DQN) controls one four-way SUMO intersection, with route-aware emergency priority and a shared signal safety manager. A fixed-time controller provides the comparison baseline. Both controllers use the same generated traffic, measurements and clearance rules.

![SUMO junction with normal and emergency vehicles](project_evidence/gallery/screenshots/high-symmetric.png)

**Blue vehicles are normal traffic; pink vehicles are emergencies.** The screenshots are actual SUMO captures in the **real world** view. The gallery demonstrates system behavior; it does not establish that DQN outperforms fixed-time control.

[Watch the videos](#simulation-videos) · [Browse the evidence](project_evidence/README.md) · [Run the project](#quick-start) · [Read the architecture](docs/ARCHITECTURE.md)

## What is implemented

- A 153-feature emergency-aware state and four discrete signal requests.
- A neural DQN with a target network, replay memory, epsilon-greedy exploration and versioned model bundles.
- Route-aware emergency arbitration, bounded priority, yellow/all-red clearance and ordinary-service reservations.
- Deterministic traffic across six demand/distribution scenarios with separate training, validation and testing seeds.
- Shared fixed-time and DQN simulation, per-class vehicle measurements, paired evaluation and CSV-based analysis.
- CPU, NVIDIA GPU and Colab training workflows, with checkpoints and automatic final model export.

Only `SignalManager` writes traffic-light states. Controllers submit requests; emergency priority follows the same minimum/maximum green and clearance rules.

![Shared simulation and controller architecture](project_evidence/gallery/diagrams/system_architecture.svg)

## Simulation videos

The two previews below **play automatically and loop inside this README**. They are compact GIF versions of the recorded simulations. Click a preview or its **Full video** link for the original silent, 1920 × 1080 MP4. Each 25 s clip shows 100 simulation seconds at **4× playback speed**. If GitHub opens a file page, select **View raw** or **Download raw file**.

| Fixed-time with emergency priority | Frozen DQN with emergency priority |
|---|---|
| [![Animated fixed-time simulation, high asymmetric traffic](project_evidence/gallery/previews/fixed-time-high-asymmetric.gif)](project_evidence/gallery/videos/fixed-time-high-asymmetric.mp4) | [![Animated frozen-DQN simulation, high asymmetric traffic](project_evidence/gallery/previews/greedy-dqn-high-asymmetric.gif)](project_evidence/gallery/videos/greedy-dqn-high-asymmetric.mp4) |
| [Full video: fixed-time](project_evidence/gallery/videos/fixed-time-high-asymmetric.mp4) | [Full video: frozen DQN](project_evidence/gallery/videos/greedy-dqn-high-asymmetric.mp4) |

All six scenarios are available for both controllers:

| Demand | Approach distribution | Scenario seed | Fixed-time | Frozen DQN |
|---|---|---:|---|---|
| Low | Symmetric | 100000 | [Video](project_evidence/gallery/videos/fixed-time-low-symmetric.mp4) | [Video](project_evidence/gallery/videos/greedy-dqn-low-symmetric.mp4) |
| Moderate | Symmetric | 100001 | [Video](project_evidence/gallery/videos/fixed-time-moderate-symmetric.mp4) | [Video](project_evidence/gallery/videos/greedy-dqn-moderate-symmetric.mp4) |
| High | Symmetric | 100002 | [Video](project_evidence/gallery/videos/fixed-time-high-symmetric.mp4) | [Video](project_evidence/gallery/videos/greedy-dqn-high-symmetric.mp4) |
| Low | Asymmetric | 100003 | [Video](project_evidence/gallery/videos/fixed-time-low-asymmetric.mp4) | [Video](project_evidence/gallery/videos/greedy-dqn-low-asymmetric.mp4) |
| Moderate | Asymmetric | 100004 | [Video](project_evidence/gallery/videos/fixed-time-moderate-asymmetric.mp4) | [Video](project_evidence/gallery/videos/greedy-dqn-moderate-asymmetric.mp4) |
| High | Asymmetric | 100005 | [Video](project_evidence/gallery/videos/fixed-time-high-asymmetric.mp4) | [Video](project_evidence/gallery/videos/greedy-dqn-high-asymmetric.mp4) |

These demonstrations use **36/54/72 vehicles, 90 s demand, 150 s clearance and emergency probability 0.12** so the behavior is visible in short clips. Each controller pair uses the same route bytes and SUMO seed. Production defaults use **500/1,000/1,500 vehicles and emergency probability 0.005**. The gallery's frozen policy comes from CPU checkpoint 96; it is separate from the independent GPU training run. See [capture settings and provenance](project_evidence/README.md#provenance-and-reproduction).

## Emergency service, step by step

In the high-asymmetric DQN demonstration, `vehicle_000006` is detected upstream at 48 s. The current group finishes its minimum green before the safety manager changes it:

| Yellow at 56 s | All-red at 60 s | Compatible green at 62 s |
|---|---|---|
| ![Outgoing group in yellow](project_evidence/gallery/screenshots/priority-yellow.png) | ![All signals red during clearance](project_evidence/gallery/screenshots/priority-all-red.png) | ![Compatible green and emergency grant](project_evidence/gallery/screenshots/priority-grant.png) |

The trace records junction entry at **64 s** and the intended outgoing edge at **71 s**, giving **23 s from detection to observed exit** for this vehicle. A grant and an actual crossing are separate events. These are demonstration observations for one trip, not average emergency performance. [Full event trace](project_evidence/gallery/data/priority-events.json).

| Signal/priority setting | Production default |
|---|---:|
| Minimum / maximum green | 10 / 60 s |
| Yellow / minimum all-red | 4 / 2 s |
| Emergency observation / priority range | 750 / 150 m |
| Maximum priority hold / cooldown | 45 / 10 s |
| Maximum consecutive priority batches | 2 |

An occupied junction extends all-red; a configured obstruction timeout fails the run. Priority cannot skip clearance or extend green past the maximum.

## Training evidence and current status

![Completed CPU training and validation history](project_evidence/gallery/figures/training-history.png)

| Evidence | Observed status |
|---|---|
| Completed CPU run | 120 training episodes, 3,808 optimizer updates |
| Model selection | Checkpoint 96 selected by greedy six-scenario validation; final checkpoint 120 retained |
| CUDA verification | RTX 3050 Laptop GPU; matrix multiplication executed on `GPU:0` |
| GPU smoke run | Six training episodes, 12 validation runs, 18 optimizer updates; model export completed |
| Separate full GPU run | Launched for 120 episodes; monitor its local logs and `status.json` |
| Held-out research comparison | Full six-scenario × ten-seed evaluation remains pending |

The chart is generated from the published [episode CSV](project_evidence/gallery/data/training-episodes.csv), [loss CSV](project_evidence/gallery/data/training-loss.csv) and [selection report](project_evidence/gallery/data/model-selection.json). Training scenarios vary between episodes; the trajectories are training diagnostics. They do not measure a paired advantage over fixed-time control. [GPU verification record](project_evidence/gallery/data/gpu-verification.json).

The CPU run used Python 3.12.16 and SUMO 1.25.0. The regenerated demonstrations and current pinned GPU environment use Python 3.11.18 and SUMO 1.28.0. Keep old checkpoints with their original settings when resuming training. See [validation evidence](docs/VALIDATION_REPORT.md) and the [progress ledger](PROGRESS.md) for historical commands and platform coverage.

## Quick start

For a fresh Linux checkout, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run from the repository root:

```bash
uv venv --python 3.11.18 .venv
uv pip install --python .venv/bin/python -r requirements.txt
unset SUMO_HOME
.venv/bin/python main.py validate
.venv/bin/python main.py smoke
```

The requirements pin TensorFlow 2.16.1, Keras 3.3.3, NumPy 1.26.4, and SUMO/TraCI/sumolib 1.28.0. The packaged SUMO binary is preferred when `SUMO_HOME` is unset. Use [train_colab.ipynb](train_colab.ipynb) for the separate Colab CPU workflow; its training output streams into the notebook and Drive log.

### Train on CPU

Start with the short six-scenario smoke profile:

```bash
.venv/bin/python -u main.py --configs configs/smoke_training train \
  --device cpu --no-gui --output results/training/my-smoke
```

For the full 120-episode profile:

```bash
.venv/bin/python -u main.py train \
  --device cpu --no-gui --output results/training/my-run
```

Use a new output directory for a new experiment. To resume a published checkpoint, repeat the original command with `--resume`, keeping the configuration, software versions and device unchanged. After an unclean interruption, verify the PID in `.training.lock` has stopped before removing a stale lock.

### Train on an NVIDIA GPU

Create a separate environment so existing CPU runs remain reproducible:

```bash
uv venv --python 3.11.18 .venv-gpu
uv pip install --python .venv-gpu/bin/python -r requirements-gpu.txt
./scripts/train_gpu.sh results/training/my-gpu-run
```

The launcher sets CUDA library/compiler paths, verifies actual GPU computation, enables memory growth and exports the completed model bundles automatically. For a persistent terminal session, run `tmux new-session -d -s traffic-gpu './scripts/train_gpu.sh results/training/my-gpu-run'`. SUMO and TraCI still execute on the CPU. See [TensorFlow's GPU requirements](https://www.tensorflow.org/install/pip).

Monitor a local run with:

```bash
tail -f project_evidence/training_logs/rtx3050-training.log
cat results/training/my-gpu-run/status.json
```

### Saved models

Training publishes complete `best/` and `final/` bundles inside the run directory. The GPU launcher also exports both to `models/<run-name>/`. To export a completed CPU run:

```bash
.venv/bin/python scripts/export_models.py \
  --run results/training/my-run --output models/my-run
```

Keep `online.keras`, `metadata.json` and `target.weights.h5` together. The loader validates the feature order, four-action order, reward/timing contract and hashes. Model binaries, replay checkpoints and generated run folders remain local and are excluded from Git.

### Watch SUMO and reproduce captures

```bash
.venv/bin/python main.py --configs configs/smoke_training train \
  --device cpu --gui --output results/training/my-gui-run
```

GUI sessions select **real world** automatically. To record selected episodes, add `--evidence project_evidence --gui-episodes 1,3,6`. Add `--window-screenshots` for toolbar captures on Linux X11 with ImageMagick, xwininfo and xprop installed. `--view-half-extent-metres` controls the camera, with a 30 m default.

To regenerate the six-scenario demonstrations after training:

```bash
.venv/bin/python scripts/regenerate_evidence.py \
  --model results/training/my-run/best --window-screenshots
.venv/bin/python scripts/evidence_index.py
```

The committed gallery is curated separately; new raw captures stay ignored until reviewed. To regenerate the published training chart from its CSVs, run `.venv/bin/python scripts/plot_training_evidence.py`.

## Evaluate and analyze

The intended research matrix has **60 matched scenario/seed pairs, 120 controller runs**, with disjoint training, validation and testing seeds. Complete it with a frozen model before drawing performance conclusions:

```bash
.venv/bin/python main.py compare --model results/training/my-run/best \
  --output results/raw/my-comparison
.venv/bin/python main.py analyze --runs results/raw/my-comparison/runs.csv \
  --output results/summaries/my-comparison --label 'Held-out paired evaluation'
.venv/bin/python main.py visualize --analysis results/summaries/my-comparison \
  --training results/training/my-run/episodes.csv --output results/graphs/my-comparison --pdf
```

Measurements separate normal and emergency vehicles, expose scheduled/inserted/completed/censored counts, and report stopped time, queue exposure, throughput and emergency detection-to-clear durations. Analysis retains within-seed pairing and missing values. See the [experiment protocol](docs/EXPERIMENT_PROTOCOL.md) for the preregistered outcomes, uncertainty and tests.

## Code and documentation

| Location | Purpose |
|---|---|
| [traffic_control/](traffic_control/) | Shared runner, safety, priority, observation/reward, DQN, metrics and analysis |
| [configs/](configs/) | Production settings, smoke profile and GUI view |
| [intersection/](intersection/) | Preserved original network geometry and SUMO inputs |
| [tests/](tests/) | Pure logic and headless SUMO integration checks |
| [project_evidence/](project_evidence/README.md) | Curated screenshots, video pairs, diagrams, CSVs and provenance |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Contracts, features, reward and model serialization |
| [docs/REQUIREMENTS_TRACEABILITY.md](docs/REQUIREMENTS_TRACEABILITY.md) | Requirements mapped to implementation and acceptance evidence |
| [PROGRESS.md](PROGRESS.md) | Commands, measured outcomes and outstanding work |

Run the verification suite with `env -u SUMO_HOME CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q -ra tests`. The latest recorded suite passed **117 tests**; the separate GPU smoke evidence is recorded above.

## GitHub contents

The repository includes source code, configuration, documentation and the compact [curated evidence gallery](project_evidence/README.md). Virtual environments, caches, downloaded CUDA wheels, raw capture batches, logs, models and run/replay outputs are ignored. Two animated GIF previews play inside the README and link to the original MP4 files; no external hosting or generated HTML player is required.

Before committing, run `python3 scripts/check_repository.py` to check local Markdown links, gallery hashes, accidental generated files and upload size. See [GitHub's file-size guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) for repository and release limits.

## Limits and provenance

This is a one-junction simulation with passenger vehicle dynamics, perfect TraCI visibility and one-second steps. It measures inbound stops; grants do not guarantee immediate passage. Horizon censoring, rare emergencies, one training initialization and untested real-world sensing limit generalization. Windows and hosted Colab remain unverified here. Comparative research conclusions require the full held-out matrix.

The original network and starting controller design come from [aadi1011/Traffic-Light-Optimization-With-Reinforcement-Learning](https://github.com/aadi1011/Traffic-Light-Optimization-With-Reinforcement-Learning). The [repository audit](docs/REPOSITORY_ANALYSIS.md) records asset hashes and historical behavior; the ignored nested reference checkout is preserved locally.
