# Emergency-aware DQN traffic light optimization

This project studies whether an adaptive signal can reduce normal waiting time, intersection queues and emergency delays at one simulated four-way junction. Both controllers receive the same emergency service and safety rules. **Linux CPU smoke validation has passed. Full training, held-out research evaluation and performance conclusions remain open.**

Start with the [execution guide](docs/EXECUTION_GUIDE.md) for a bounded end-to-end run. See the [experiment protocol](docs/EXPERIMENT_PROTOCOL.md), [validation report](docs/VALIDATION_REPORT.md), [requirements checklist](docs/FINAL_REQUIREMENTS_CHECKLIST.md) and [progress ledger](PROGRESS.md).

## From the original controller to the current system

The reference project generated a shared route file and used separate training and test loops, 80 occupancy inputs, five 400-unit ReLU layers, four linear outputs and FIFO replay. It used the online network for bootstrapping and rewarded decreases in the current inbound wait sum. The extension keeps the geometry, movement mapping and dense DQN. It adds immutable scenario bundles, emergency observations, incremental wait accounting, a target network, a common SUMO runner, a fixed schedule, paired evaluation and offline analysis. See the [original architecture and asset audit](docs/REPOSITORY_ANALYSIS.md).

Both controllers request a group. Only `SignalManager` commands the signal. Group 0 serves N/S through and right, 1 N/S left, 2 E/W through and right, and 3 E/W left. Startup checks the pinned network, TL program 0, eight phase strings, timings, 20 controlled links, lane lengths and junction conflict masks. No two groups can be combined.

### Signal safety and emergency preemption

The manager samples TraCI once per simulated second. Green lasts 10–60 s, including priority. At the maximum it must change groups. A change requires 4 s of outgoing yellow and at least 2 s of all-red. An occupied internal lane or a vehicle rear spanning the exit extends all-red. A further 120 s of obstruction fails the run. The manager checks the live clock and state around each step.

Within 150 m, `emergency_vehicle` requests use the inbound and intended exit edges. The earliest detection wins, then compatibility with current green, shorter distance and vehicle ID. Compatible vehicles share a 45 s hold budget starting at first grant. Interrupted requests cool down for 10 s. After two consecutive batches or 180 s of continuous ordinary red demand, the oldest waiting ordinary group can reserve a minimum green. This protects service opportunities. Clearance and earlier reservations can extend actual red time. Detection, grant, override, junction exit and exceptional outcomes are separate events.

### State, reward and replay

Observation v2 contains 153 float32 values clipped to [0,1]. The input order is fixed in model metadata.

| Indices | Inputs |
|---|---|
| 0–79 | Binary occupancy for W, N, E, S, each with general lanes 0–2 and left lane 3. Ten distance bins per group have boundaries at 7, 14, 21, 28, 40, 60, 100, 160 and 400 m. |
| 80–83 | Stopped counts in N, E, S, W order divided by 30 vehicles |
| 84–143 | W, N, E, S × right, through, left. Each movement has emergency presence, count/4, nearest proximity (1 − distance/range), greatest stopped time/60 s and stopped-at-red flag. |
| 144–152 | Four green indicators, elapsed green/60 s and four red ages/180 s |

The policy can observe emergencies up to 750 m away (`observation.ini`). Mandatory priority begins at 150 m (`emergency.ini`). This gives the network information before preemption suspends decisions. Earlier v1 bundles use different feature semantics and must be kept with their original code.

For each one-second tick, let N and E be increments of normal and emergency inbound stopped vehicle-seconds. Let Q be the total stopped count at the start of that tick. The default reward is

```text
u = −(wN N + wE E) / SW − wQ Q Δt / SQ
  = −(N + 5 E) / 10 − Q × 1 s / 100
```

The scales are 10 and 100 vehicle-seconds. The queue term adds 0.01 to the class-specific cost of 0.10 or 0.50 per stopped second. Queue exposure and stopped time therefore overlap. Vehicles leaving the approach never refund prior penalties. The episode reward is the undiscounted sum.

After minimum green, ordinary decisions are at least 10 s apart. A replay sample retains the requested action and spans T seconds until the next eligible decision or horizon, including intervening clearance and overrides. Forced startup contributes only to episode totals. The target is `sum(gamma^k * u[k], k=0..T-1) + gamma^T * max Q_target(next)`, dropping the bootstrap at termination. The other three outputs keep their online predictions.

| Research setting | Default |
|---|---|
| Network and optimization | 153 → 5 × 400 ReLU → 4 linear, Adam 0.001, mean squared error |
| Replay | FIFO 50,000 transitions, warmup 600, uniform batches of 100 without replacement, 32 updates per eligible episode |
| Target and exploration | Hard copy every 100 updates, discount 0.98 per second, linear epsilon 1 → 0.01 over 120 episodes |
| Sampling | Shuffled six-cell blocks, root seed 42, validation every 12 episodes |

## Install

Use **64-bit Python 3.11** in a fresh virtual environment. The pinned [requirements](requirements.txt) install **Eclipse SUMO 1.28.0**, its data, TraCI and sumolib alongside TensorFlow 2.16.1 and Keras 3.3.3. If an older environment already occupies `.venv`, use a new name such as `.venv311` throughout these commands.

On Linux, run from the project directory.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
unset SUMO_HOME
python -m pip install -r requirements.txt
```

On Windows, run in PowerShell from the project directory.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
Remove-Item Env:SUMO_HOME -ErrorAction SilentlyContinue
python -m pip install -r requirements.txt
```

Keep the environment active for the commands below. Clearing `SUMO_HOME` in this shell prevents a previous system installation from overriding the packaged simulator. For a separate installation, set `SUMO_HOME` to the matching 1.28.0 directory containing `bin/` and `data/`. The launcher checks `SUMO_HOME/bin`, the Python environment’s scripts directory, then `PATH`. It verifies the server version over TraCI.

For optional NVIDIA acceleration on Linux or WSL2 with a compatible driver, install the matching extra with `python -m pip install "tensorflow[and-cuda]==2.16.1"`. Check device visibility with `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`. Install SUMO inside WSL when running the project there. Native Windows users may need the Visual C++ Redistributable. [TensorFlow installation and platform requirements](https://www.tensorflow.org/install/pip)

## Run

```sh
python --version
sumo --version
python -m pip check
python main.py validate
python main.py smoke
python -m pytest -q tests
python main.py --help
```

The smoke command opens a localhost TraCI connection and verifies the original network, static program, 20 controlled links and conflict matrix. It uses the shared signal manager for 70 one-second steps on the supplied route snapshot. The repeated action 0 request exercises a maximum-green rollover under the default settings. Set gui in smoke.ini to true for interactive inspection.

## Train on Google Colab

Open [train_colab.ipynb](train_colab.ipynb) in a CPU runtime, set `revision` to the Git branch or commit containing these changes, and run the cells in order. The notebook mounts Drive, creates a Python 3.11.18 environment, installs the same requirements, then validates the configuration and runs a headless smoke test.

The training cell runs the 120-episode profile and saves checkpoints in `MyDrive/traffic-training/py311-sumo128/full-dqn`. After completion, the export cell bundles `best/`, `final/` and `selection.json` into `dqn-models.tar.gz` next to the run folder. To resume, use the same commit and exact software versions, including the Python patch version. Start a fresh run for checkpoints created under a different runtime.

## Train the DQN

From the repository root, launch the full CPU training profile in a new output directory:

```sh
python main.py --configs configs train --device cpu --output results/training/full-v2
```

Use a fresh directory. For long sessions consider a terminal multiplexer. Monitor `status.json` and the latest `checkpoint-*` directory. The older local `full-01` run stopped before a committed checkpoint and predates observation v2. Leave it intact.

The full profile uses 120 episodes so each of the six cells receives 20 training runs. The 500/1,000/1,500 vehicle demand levels span the legacy moderate load. Independent emergency draws use probability 0.005. The default retains five 400-unit hidden layers and applies up to 32 minibatch updates after each episode once 600 replay samples are available. These are pilot defaults. Set `sampling` to `shuffled` for seeded permutations within each six-episode block, or `cyclic` for a fixed balanced order. `training_seed` controls scheduling and the derived initializer, exploration and replay streams. Each cell uses a fresh training scenario seed on each visit.

For a short CPU exercise use a fresh output directory:

```sh
python main.py --configs configs/smoke_training train --output results/training/my-smoke
```

This profile uses six 120-second episodes, 6/9/12 vehicles, two 16-unit layers and emergency probability 0.35 to exercise priority. For GPU use `--device gpu` in an environment with a TensorFlow-visible GPU. On Windows use the project's virtual environment Python executable.

Every validation interval (12 full episodes or 3 smoke episodes), and at the end, the frozen greedy policy runs once on each of six fixed validation bundles. Selection maximizes the unweighted mean of undiscounted reward per simulated second across the six cells. The earlier checkpoint wins an exact tie. Fixed inputs give every candidate the same demand. Report unfinished vehicles alongside this observed-horizon score. Testing seeds are reserved for later paired evaluation.

The run directory contains the effective configuration, immutable inputs, per-run vehicle CSVs and emergency events, checkpoint histories, `episodes.csv`, `loss.csv`, `selection.json`, and loadable `best/` and `final/` bundles. Mean class wait uses inserted vehicles, including accrued wait for unfinished trips. Empty denominators produce blank CSV values. Queue lengths are time averages in vehicles and arrivals/hour uses the full horizon.

To resume, repeat the original train command with `--resume`. A published checkpoint restores the model, optimizer, target, update count, replay ring and both RNG states. Work since the last published validation checkpoint is repeated. A hard process kill may leave `.training.lock`; check its PID is no longer running before removing that stale file. For separate greedy inference use `python main.py --configs CONFIG_DIRECTORY test --model RUN_DIRECTORY/best --scenario SAVED_SCENARIO_DIRECTORY`.

### Watch training in SUMO-GUI

Training runs headlessly by default. To watch a short run, make sure `sumo-gui` is available through `SUMO_HOME` or `PATH`. Set `gui = true` under `[training]` in `configs/smoke_training/training.ini`. From the repository root, with your Python environment active, run this command with a fresh output directory.

```sh
python main.py --configs configs/smoke_training train --device cpu --output results/training/gui-demo
```

A SUMO-GUI window opens for each training episode and closes when that episode ends. To watch validation too, set `gui = true` under `[testing]` in `configs/smoke_training/testing.ini`. The trainer reads these settings at startup, so editing them during a run takes effect the next time you launch training.

## Check the DQN

```sh
python -m pytest -q tests/test_observation_reward.py tests/test_dqn.py
python -m pytest -q tests/test_managed_sumo.py -k dqn
```

The Keras DQN takes 153 normalized features and predicts four request values in the verified legacy action order. The original 80 occupancy cells are joined by approach queues, movement-specific emergency features and signal timing. The reward charges observed stopped time and time-averaged queue exposure. Each emergency stopped second carries five times the default normal wait penalty. The managed smoke runs a short test episode with an emergency override and takes a replay update. See the [feature indices, reward equation and checkpoint contract](docs/ARCHITECTURE.md#observation-reward-and-learning).

## Generate a scenario

```sh
python main.py generate --demand low --distribution symmetric --split testing --repetition 0
```

Choose low, moderate or high demand and symmetric or asymmetric approach weights. The research profile uses Weibull shape 2, 10 m/s departure speed and N/E/S/W shares of 25/25/25/25% or 40/10/40/10%. Edit `configs/scenario.ini` for counts, the demand window, clearance, Weibull or uniform arrivals, departure speed, movement probabilities, destination weights and emergency probability. Movement probabilities are in right, through, left order. For each origin, multiply those probabilities by the corresponding destination weights in N, E, S, W order, then normalize across its three legal exits. The default weights retain the original 12.5% right, 75% through, 12.5% left mix.

Each scheduled vehicle independently has probability 0.005 of receiving the `emergency_vehicle` type. Both types use passenger permissions and identical dynamics. A seed can yield zero emergencies. The XML specifies a legal numeric departure lane, a numeric speed and a fixed route for each vehicle. For both Weibull and uniform arrivals, scheduled seconds fall inside the demand window and SUMO may defer actual insertion.

`configs/seeds.ini` defines disjoint half-open ranges by start and count. Each range has 60,000 seeds starting at 123, 100000 and 200000 respectively for training, validation and testing. Within a split, seed = start + 6 × repetition + cell index. The cell order is low, moderate, high symmetric, followed by low, moderate, high asymmetric. Repetitions start at zero. The scenario seed also serves as the SUMO seed.

The command writes `scenario.rou.xml` and `metadata.json` together below `results/scenarios/<split>/<category>/<seed>-<fingerprint>/`. Use `--output` to choose another root. Metadata records the configuration, scheduled vehicles, class counts, seeds and checksums. Repeating the same request verifies and reuses the saved files. Both controllers should call `load_scenario` on the same directory and pass its route file and saved SUMO seed to their runs.

## Run the fixed-time baseline

Pass the directory containing the generated route XML and metadata. The runner uses the bundle's SUMO seed and runs for its demand window plus saved post-demand clearance.

```sh
python main.py fixed-time --scenario /path/to/generated/bundle --no-gui
```

Use `--gui` for SUMO GUI or omit both switches to use `testing.gui`. Set the cyclic action sequence and the green seconds for each slot in `configs/fixed_time.ini`. Defaults are 0, 1, 2, 3 with 10 seconds each. Each slot counts delivered ordinary green. An interrupted slot that has started yields to the next slot. An unstarted slot remains pending. This preserves cycle order without replaying an already served slot after preemption. Mandatory priority, fairness and clearance come from the shared manager.

The command prints the path to an atomic JSON run record under `results/raw`. Use `--output DIRECTORY` to change the location. The record contains configuration, input hashes, seed, per-second planned requests and actual signals, events and wait totals. Repeating an identical run replaces its completed record. A failed execution writes a separate failure record.

## Configuration and layout

configs/ contains ten INIs named fixed_time, training, testing, scenario, signal, emergency, observation, reward, seeds and smoke. Use `python main.py --configs PATH validate` for an alternate directory. Phase 04 config directories use the default observation scales and decision spacing. Timings are seconds, detection range is metres and arm weights follow N,E,S,W. The 5,400 s demand window and 300 s additional clearance are separate. Demand counts and timing/reward defaults are pilot settings. The main experiment uses six scenarios with ten held-out seeds each. The smoke command uses the smoke, signal and emergency settings. See the [signal and preemption contract](docs/ARCHITECTURE.md#signal-control-and-emergency-service).

traffic_control/ holds the shared control, observation, reward and learning code. `RunSeeds.derive` takes a root seed, stable numeric scenario index and repetition. The DQN uses the derived TensorFlow, Python and NumPy seed values for model initialization, exploration and replay. For a generated scenario, launch SUMO with the seed saved in its metadata.

intersection/ includes byte-for-byte copies of the three original SUMO inputs from commit ae185bb1d461c72217a10a9a8dcfbab11d83e179 of the [reference project](https://github.com/aadi1011/Traffic-Light-Optimization-With-Reinforcement-Learning/tree/ae185bb1d461c72217a10a9a8dcfbab11d83e179/intersection). Future per-run routes belong in isolated run directories. models/ is reserved. Active checkpoints live under results/training/<run>/. results/ has training, raw, summaries and graphs directories. tests/ covers unit, model and headless SUMO integration checks. docs/ holds the original specification, architecture, audit, plan and requirements traceability. The optional historical-model checks read reference/models if present and skip explicitly on a standalone checkout.

## Paired testing and raw metrics

After full training publishes the validation-selected `best` bundle, launch the complete comparison from the repository root.

```bash
python main.py --configs configs compare --model results/training/full-v2/best --output results/raw/full-v2
```

The default in `testing.ini` is ten repetitions per cell. The six cells are low, moderate and high symmetric, then low, moderate and high asymmetric. Testing seed = 200000 + 6 × zero-based repetition + zero-based cell index. The default run uses 200000–200059. Override with `--runs N` per cell. Model metadata embeds training and validation seed ranges. Paired evaluation rejects missing provenance and overlapping testing seeds.

For a complete short example including standalone inference, see the [execution guide](docs/EXECUTION_GUIDE.md).

Each pair uses one saved route and manifest, including departure lane, speed and type. The common runner launches separate sequential SUMO sessions, fixed-time first and greedy DQN second, with the same network, SUMO seed, one-second steps, demand plus clearance horizon, safety manager and emergency arbitration. It checks route hashes before and after simulation and checks frozen weights. The weight digest identifies the paired experiment even on baseline rows.

Repeat the same command to resume. Each controller publishes a directory atomically with checksummed CSVs and a completion record. The pair completion record follows both runs. Check `status.json` before using the consolidated `runs.csv`. Interrupted runs leave individual completed records available for reuse. Simulation errors are appended to `failures.jsonl`. After a hard kill, check that the PID in `.evaluation.lock` is inactive before removing that lock. Use a fresh output directory for changed configurations or models. The experiment snapshot records effective settings, model metadata and software versions.

Within each pair and controller directory, `run.csv` contains one summary, `vehicles.csv` includes every scheduled ID, `events.csv` records priority and signal events, and `signals.csv` records every second. `intervals.csv` contains DQN decisions only. Fixed-time has no policy intervals.

- Waiting counts each inbound second below 0.1 m/s. Mean wait includes every inserted vehicle, including zero waits and observations through the horizon for unfinished trips. Scheduled trips still pending insertion have blank waits. Separate observed delay includes insertion delay through the horizon.
- Mean queue equals stopped vehicle-seconds divided by the entire horizon, including clearance. Approach means use the origin arm. Overall means pool vehicles across classes.
- Throughput counts first observed junction exits onto outgoing edges per hour, excluding crossings inferred from teleportation. Arrivals per hour count completed journeys. Unfinished equals scheduled minus arrived, including pending insertions. Vehicle records include final location and teleport time when observed.
- Emergency generated and evaluated counts mean scheduled and inserted. Clearance spans first detection in the configured zone through observed exit onto the intended outgoing edge. Only measured clearances enter the mean. Detected vehicles without that endpoint are counted separately. Blank estimates indicate missing measurements. Counts remain numeric even with no emergencies.

## Analyze saved results and regenerate figures

Run the two offline commands independently from the project root. The example uses the saved functional smoke experiment. For the research dataset, use the corresponding full-run CSVs, output directories and dataset label. The label appears in every summary table and figure.

```bash
python main.py analyze --runs results/raw/phase10/runs.csv --output results/summaries/phase10 --label 'Phase 10 smoke'
python main.py visualize --analysis results/summaries/phase10 --training results/training/phase10/episodes.csv --output results/graphs/phase10 --pdf
```

- `summary.csv` gives each valid completed run equal weight within its scenario and controller. It reports the sample SD and a two-sided Student t interval for the mean. For vehicle means it also gives a separate pooled mean and vehicle denominator. Run-level intervals assume independent seeds and approximately normal sampling of the mean.
- `pairs.csv` retains seed, controller values, completion status, emergency counts and DQN minus fixed-time differences. `comparison.csv` summarizes those differences over jointly observed seeds, including the median and percentile 95% interval from 10,000 resamples of seed pairs with RNG seed 4901. Small samples limit interval reliability. One observation yields a point estimate with blank SD and interval. Missing controllers or measurements exclude only the affected comparisons.
- Percentage improvement divides the signed change by the fixed-time value. The summary uses the sum of changes over the sum of fixed-time values on the same eligible pairs. Positive indicates improvement, with decreasing waits and increasing throughput preferred. A zero baseline or descriptive exposure count gives a blank percentage.
- `primary_tests.csv` reports two-sided exact sign tests of emergency delay per scheduled emergency, including insertion delay through the horizon. Ties are counted separately and excluded from the test. Holm adjustment uses the six planned scenarios. The source hash and resampling settings are in `analysis.json`.
- The eleven figures cover the three class/population waiting times, intersection and approach queues, normal throughput, emergency clearance, paired waiting-time differences grouped by demand and distribution, and two training histories. Category labels show eligible sample counts. Training waiting time pools stopped seconds across inserted normal and emergency vehicles within each training episode. PNG resolution is 320 DPI. Add `--pdf` for vector copies. `figures.json` records filenames, settings and source CSV hashes.


## Known limitations

This is a simulation of one junction with passenger dynamics and perfect TraCI visibility. It assumes one-second steps and observes only inbound stops. Downstream delay, sensor error and real-road safety are outside the model. A grant cannot guarantee passage. Short horizons censor trips, and rare emergency counts can leave estimates undefined. The smoke profile deliberately increases emergency frequency and uses tiny networks. Its one pair per cell cannot establish convergence or comparative performance. The proposed research settings still require calibration and a recorded freeze. Windows, GUI and GPU runs remain unverified. Generated artifacts are local and excluded from Git.

## Final university submission

Git excludes generated output under `project_evidence/`, including the local `RUNBOOK.md` and `EVIDENCE_INDEX.md` when present. Follow the [execution guide](docs/EXECUTION_GUIDE.md) for training, evaluation and plot commands from a fresh checkout.
