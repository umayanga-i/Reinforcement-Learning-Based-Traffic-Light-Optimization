# Repository analysis

## Scope and provenance

Phase 01 inspected the working tree. The outer repository at `96eeb41` tracks a title-only README. Its existing local, untracked `.gitignore` excludes `/reference/`, `/.claude/` and, by the final inventory, `/docs/`. The local [original research brief](ORIGINAL_REQUIREMENTS.md) describes the intended upgrade. The four requested documents under docs exist on disk and are ignored by the current Git configuration. The baseline is a separate Git checkout in `reference/` at `ae185bb` (origin `aadi1011/Traffic-Light-Optimization-With-Reinforcement-Learning`). A fresh outer clone alone cannot reproduce the simulation. The nested worktree already has changes to Python cache files and model 3 test outputs/settings. Artifact descriptions below refer to files on disk. No top-level implementation, package manifest, dependency lock, project test suite or license file was found in the project sources. The bundled virtual environment and compiled caches are local installation artifacts.

## Entry points and data flow

All paths in this audit are relative to `reference/` unless stated otherwise.

| File | Responsibility and observed behavior |
|---|---|
| `training_main.py`, `training_settings.ini` | Start in the reference directory. Read INI, select headless SUMO, allocate the next numbered model folder, construct model, memory, generator, simulation and plotter. Run 100 episodes, then save one final model, architecture PNG, INI and three series. GPU discovery prints device availability. |
| `testing_main.py`, `testing_settings.ini` | Select GUI by default, resolve model number (0 selects highest available, currently 3), load H5, generate one seed-10000 episode, take greedy actions and write to that model's shared `test/` directory. |
| `utils.py` | ConfigParser with typed reads. Paths depend on current working directory. Selects binary with sumolib, supplies `-c intersection/sumo_config.sumocfg --no-step-log true --waiting-time-memory 5400` with the memory window derived from max steps. Requires SUMO_HOME. Imports of traci/sumolib occur before the tools-path addition. Training directory numbering assumes parseable names and a single writer. |
| `generator.py` | Rewrites the same route file before every train or test episode. |
| `training_simulation.py` | Starts TraCI, samples state/wait, stores previous transition, chooses action, steps through yellow on change and then green, polls queue every tick, closes connection and trains from replay. |
| `testing_simulation.py` | Duplicates state, wait, queue and signal logic. Uses argmax, records each decision reward and every tick's queue. |
| `model.py`, `memory.py` | Keras functional Q network, batch prediction/fitting and H5 I/O. Python list replay shared across training episodes. |
| `visualization.py` | Saves a PNG (20 × 11.25 inches, 96 dpi at call sites) and one unlabelled text value per line per series. |
| `gpucheck.py` | Standalone device listing via a private TensorFlow module. |
| `intersection/sumo_config.sumocfg` | Loads exactly `environment.net.xml` and `episode_routes.rou.xml`, begins at 0, disables time-to-teleport with −1. The Python loop supplies the 5,400-step cutoff. |

Both entry points assume 1,000 generated cars, 5,400 steps, 10 green steps and 4 yellow steps. The step length read from the installed simulator was 1 s. The server's own static program has different durations (below). Legacy entry points regenerate tracked inputs or overwrite outputs, so they were inspected without launching either workflow.

## Original deep Q-learning

- **Observation.** Binary vector of length 80. Group order is W general, W left, N general, N left, E general, E left, S general, S left. General pools lanes 0–2, left uses lane 3. Index is equivalent to `10 * group + cell`. For distance `750 - lanePosition` metres, successive upper bounds are 7, 14, 21, 28, 40, 60, 100, 160, 400 (exclusive), then 750 (inclusive). Only inbound groups contribute. Multiple vehicles in a cell set the same bit. No phase, speed, wait or class feature.
- **Network.** 80 inputs → five Dense(400, ReLU) → Dense(4, linear). The configured `num_layers=4` is a loop **after** the first hidden layer. Mean squared error, Adam at 0.001. A replay draw has 100 samples by default. Keras fits for one epoch per draw with its own default minibatch size.
- **Control.** Four discrete actions below. Training uses Python random exploration, otherwise argmax, with epsilon = 1 − episode/100 for zero-based episodes (1.00 to 0.01). Testing always takes argmax. On a change the old action's yellow precedes the new green. The first decision directly sets green. Repeating an action extends green. Both loops call setPhaseDuration as well as setPhase.
- **Reward.** At each decision compute W as the sum of getAccumulatedWaitingTime for tracked vehicles on the four inbound edges. Reward for the previous action is W_previous − W_current. A departure from the approaches can produce positive reward as its accrued wait leaves W. Dictionary entries are removed when observed off the inbound edges. A vehicle disappearing without such an observation can leave stale wait. Training reports only the sum of negative decision rewards. Reported cumulative delay is a different quantity, the per-tick sum of inbound halting counts times the assumed one second. Mean queue divides the tick sum by max steps.
- **Replay and targets.** FIFO list capacity 50,000, samples uniformly without replacement once size reaches 600. Stores (state, action, reward, next state). One replay draw per episode with current INI. Target for the chosen output is r + 0.75 max Q(next state), others retain predicted values. One online model supplies both predictions. No separate target model, terminal flag or elapsed-time adjustment. Reward is sampled at the next loop entry, so the final interval at the horizon never enters replay. Holds and changes can span different times.

## Intersection and movement inventory

Network XML version 1.0, generated by netconvert 1.0.1. Right-hand, single four-arm junction `TL` at (0,0). Dead ends DN (0,750), DE (750,0), DS (0,−750), DW (−750,0). Eight external edges have four lanes each, declared simulation length 750.00 m and speed 13.89 m/s. Lane shapes stop at the junction boundary. Use the declared lane length for distance to the stop line. There are 16 incoming and 16 outgoing lanes. Each edge below has lane IDs formed by appending `_0`, `_1`, `_2`, `_3`.

| Arm | Incoming edge | Outgoing edge |
|---|---|---|
| North | N2TL | TL2N |
| East | E2TL | TL2E |
| South | S2TL | TL2S |
| West | W2TL | TL2W |

The table covers all 20 controlled connections. Each cell gives the signal link index and destination lane. The incoming lane index is in the column heading. The 20 internal lanes on 12 internal edges each continue to the indicated outgoing lane via a further internal-to-external connection. There are 12 distinct approach-to-exit movements. Lane 0 allows right **and** through, lanes 1–2 through, lane 3 left. The network contains no U-turn, pedestrian phase or separate right-turn phase.

| Inbound | Lane 0 right | Lane 0 through | Lane 1 through | Lane 2 through | Lane 3 left |
|---|---|---|---|---|---|
| N2TL | 0 → TL2W_0 | 1 → TL2S_0 | 2 → TL2S_1 | 3 → TL2S_2 | 4 → TL2E_3 |
| E2TL | 5 → TL2N_0 | 6 → TL2W_0 | 7 → TL2W_1 | 8 → TL2W_2 | 9 → TL2S_3 |
| S2TL | 10 → TL2E_0 | 11 → TL2N_0 | 12 → TL2N_1 | 13 → TL2N_2 | 14 → TL2W_3 |
| W2TL | 15 → TL2S_0 | 16 → TL2E_0 | 17 → TL2E_1 | 18 → TL2E_2 | 19 → TL2N_3 |

## Signal plan and conflicts

One TLS, ID `TL`, static program ID `0`, offset 0. Below, positions in a signal string count from the **left**, starting at link 0. Uppercase G is protected green, y is yellow and r is red. Every XML phase has duration 100 s. The Python controller overrides the current phase duration.

| Action | Permitted movement | Green index and exact state | Yellow index and exact state | Active links |
|---|---|---|---|---|
| 0 | N/S through and right | 0 `GGGGrrrrrrGGGGrrrrrr` | 1 `yyyyrrrrrryyyyrrrrrr` | 0–3, 10–13 |
| 1 | N/S left | 2 `rrrrGrrrrrrrrrGrrrrr` | 3 `rrrryrrrrrrrrryrrrrr` | 4, 14 |
| 2 | E/W through and right | 4 `rrrrrGGGGrrrrrrGGGGr` | 5 `rrrrryyyyrrrrrryyyyr` | 5–8, 15–18 |
| 3 | E/W left | 6 `rrrrrrrrrGrrrrrrrrrG` | 7 `rrrrrrrrryrrrrrrrrry` | 9, 19 |

The junction request matrix uses the opposite bit order. For request i, the **rightmost** bit of `foes` gives conflict with request 0 (also the indexing in sumolib's Node.areFoes). In this network the ordered internal lanes in TL's `intLanes` match the `via` lanes in link-index order. Thus junction request indices map directly to the signal indices here. Ranges below are inclusive.

| Source link(s) | Foe links for each source |
|---|---|
| 0 | 6–8, 14 |
| 1–3 | 6–9, 14–19 |
| 4 | 6–13, 16–19 |
| 5 | 11–13, 19 |
| 6–8 | 0–4, 11–14, 19 |
| 9 | 1–4, 11–18 |
| 10 | 4, 16–18 |
| 11–13 | 4–9, 16–19 |
| 14 | 0–3, 6–9, 16–19 |
| 15 | 1–3, 9 |
| 16–18 | 1–4, 9–14 |
| 19 | 1–8, 11–14 |

All four green sets have empty intersections with their own members' foe sets. Each pair of *different* action groups contains at least one conflict. Retain the four-action mapping. Never combine groups or give an entire approach green to serve an emergency. This check establishes compatibility of steady green movements. Clearance between groups, startup behavior, and vehicles already in the junction still need dynamic tests. There is no all-red phase index in the supplied program.

## Traffic generation and the supplied route file

generator.py seeds NumPy's global RNG with the episode number (training) or episode_seed (test). It sorts N Weibull(shape=2) draws, rescales using floor of the **second** draw and ceiling of the largest draw to the configured step range, then rounds. This needs at least two draws and does not guarantee all departure times fall in a half-open simulation window. Each car draws straight with probability 0.75, choosing uniformly among four straight routes. Otherwise it draws uniformly among eight turns. This gives symmetric approach probabilities and 12.5% each for left and right in expectation. It writes random departure lane and 10 m/s departure speed.

The route IDs are the ordered origin/destination arm letters separated by an underscore (e.g. N_W), with the matching pair of external edges in the connection table. The inspected XML has all 12 routes, 1,000 standard_car vehicles, 755 straight trips and scheduled departures from 66 through 5,319 s. The sole type has accel 1.0, decel 4.5, length 5.0, minGap 2.5, maxSpeed 25, sigma 0.5. There is no class sampling, demand-level configuration or asymmetric profile. Episode seeding covers route creation only. Python exploration/replay and TensorFlow initialization lack an explicit seed, and SUMO receives no explicit run seed.

## Saved model evidence

Both trained_model.h5 files are 8,170,128 bytes. Their embedded model/training metadata identifies a TensorFlow backend, Keras 2.5.0, functional 80 → 5 × 400 ReLU → 4 linear, Adam (learning rate approximately 0.001) and mean_squared_error. These are metadata observations. A prediction or resumed fit would require a working compatible runtime.

| Folder | SHA-256 of trained_model.h5 | Other material on disk |
|---|---|---|
| models/model_2 | `ee0734c7f29d478760138527f3e65918fe73910119ca57a291af6b159e39c2cd` | Test INI selects 2, seed 10000. Queue and reward PNGs/text (5,400 and 458 rows). No training INI or training series here. |
| models/model_3 | `208ad98542cf3c572759b0f0f3404f0f8f4b158619cc4f2c691a200922ba50c8` | Training INI matches active training defaults. Model diagram, reward/delay/queue PNGs and text (100 rows each). Working-tree test INI selects latest, seed 10000. Queue and reward PNGs/text (5,400 and 510 rows). |

Both test INIs request GUI, 1,000 cars, 5,400 steps, 10/4 timings, 80/4 dimensions. The files provide neither paired experimental measurements nor a full provenance record. Their 80-input shape precludes direct use with an expanded encoder. Archive exact inputs and hashes if legacy inference is reproduced. The inspected network SHA-256 is `5bea84bff0fc693bce6de329d42b5778100464ca5a9a85a847015a21243a75f4`.

## Dependency and execution audit

| Evidence | Finding and consequence |
|---|---|
| reference README | Lists Python 3.11, SUMO 1.2.0, TensorFlow 2.16.1, tensorflow-gpu 2.5.0, Matplotlib 3.6.0 and NumPy 1.19.5. The local TF CPU 2.16.1 package metadata requires NumPy ≥1.23.5 and <2 on Python 3.11. The list mixes TF generations. The Adam and loss fixes in troubleshooting already appear in model.py. |
| Shell environment | Ubuntu 26.04.1 x86_64, system Python 3.14.4. No python or python3.11 on PATH. System package discovery found NumPy 2.3.5, Matplotlib 3.10.7+dfsg1, SciPy 1.16.3, pytest 9.0.2. TensorFlow, Keras, h5py, pandas and pydot were absent from this interpreter. Graphviz dot was absent from PATH. Diagram generation follows model save and can interrupt later exports. |
| Simulator | sumo and sumo-gui on PATH, SUMO_HOME=/usr/share/sumo. System traci and sumolib import, both version 1.25.0. Headless SUMO 1.25.0 loaded the supplied config to t=2 s before the first departure. A read-only loopback TraCI session returned API 22, TLS IDs (TL), program 0, initial phase 0, 1 s steps, and the exact 20 link tuples and eight phases tabulated above. No phase changes were commanded. |
| Local reference/.venv | CPython 3.11 env points to a missing interpreter in /tmp/traffic-python. Installed metadata includes tensorflow-cpu 2.16.1, Keras 3.16.0, NumPy 1.26.4, h5py 3.16.0, Matplotlib 3.11.2, traci/sumolib 1.29.0. These files cannot establish a working stack and their SUMO client versions differ from the installed server. |

## Research limitations and Phase 02 decisions

1. Rebuild a project-local CPU environment with one compatible Python/TF/Keras stack and matching SUMO clients. Verify model creation, fit, save/reload, optional legacy inference, and fresh-checkout asset access. Determine reproducible sourcing and attribution for baseline assets before distributing them.
2. Train and test duplicate control code. Neither arbitrates emergencies, imposes fair service, monitors internal occupancy on transfer nor handles exceptional TraCI shutdown. Hard-coded lane lengths and phase IDs can silently diverge from a replacement network.
3. A single fixed demand profile, one test seed, unconditional cutoff and in-place route/test output prevent paired, auditable comparisons. Unfinished trips, insert delays, zero-emergency runs and vehicle class need explicit treatment. A queue integral, training negative reward and individual travel delay have different denominators.
4. Existing statistics lack per-vehicle records, baseline, uncertainty estimates and automated checks. Existing plots and the two startup probes do not establish controller performance, collision-free transitions, GUI operation, model compatibility or training reproducibility.

The next phase can start with environment and asset provenance. The [architecture](ARCHITECTURE.md) specifies how to close the behavioral and experiment gaps after that.
