# Project progress

**Phase 10 audit and Linux smoke validation completed. Full research training, paired evaluation and final research reporting remain open.** This ledger records implementation status independently of historical model outputs.

| Phase | Work | Status | Completion evidence or next milestone |
|---|---|---|---|
| 01 | Repository inspection and system design | Complete | [Audit](docs/REPOSITORY_ANALYSIS.md), [architecture](docs/ARCHITECTURE.md), [plan](docs/IMPLEMENTATION_PLAN.md), [requirements](docs/REQUIREMENTS_TRACEABILITY.md), [coding rules](AGENTS.md) and this ledger |
| 02 | Establish reproducible baseline | Complete | Standalone original assets, verified CPU environment, 20 passing foundation tests including TraCI startup and model compatibility (details below) |
| 03 | Generate deterministic scenarios | Complete | Six categories, disjoint seed ranges, immutable inputs and six TraCI generation checks |
| 04 | Shared signal safety and emergency preemption | Complete | Live verification, four holds, 12 ordered transfers, all 12 emergency movements, bounded priority, clearance and recovery tests |
| 05 | Emergency-aware DQN state, reward and network | Complete | 153 features, duration-aware replay, versioned checkpoint, synthetic fit and managed SUMO episode |
| 06 | Fixed-time baseline | Complete | Generated-input headless runs, exact slot timing, emergency recovery and standalone CLI |
| 07 | Multi-scenario DQN training and episode metrics | Pipeline complete, smoke verified | Six-cell training, held-out validation, best/final bundles, exact checkpoint resume and separate greedy inference |
| 08 | Run paired experiments | Pipeline complete, smoke verified | Six smoke pairs completed. Full research matrix pending selected weights. |
| 09 | Analyze and visualize | Implemented and smoke verified | Offline paired statistics, four CSVs, eleven raster and vector figures |
| 10 | Validate and release | Audit and smoke verified, research release pending | [Validation](docs/VALIDATION_REPORT.md), [checklist](docs/FINAL_REQUIREMENTS_CHECKLIST.md), [protocol](docs/EXPERIMENT_PROTOCOL.md), [commands](docs/EXECUTION_GUIDE.md) |

## Phase 01 evidence and open issues

- Inspected the ignored nested reference checkout at ae185bb under outer revision 96eeb41. Read project sources, settings, documentation, XML, historical run settings and embedded H5 metadata. The outer tree alone lacks the implementation and assets.
- Decoded the network's 20 controlled links and 20 request masks. Each of its four green groups is internally foe-free. A headless startup and read-only TraCI query confirmed the loaded program, phase order and link mapping on SUMO 1.25.0.
- Both saved networks have 80 inputs, five 400-unit ReLU layers and four outputs. The bundled Python 3.11 environment has a missing interpreter. Historical inference was pending at the end of Phase 01 and was verified in Phase 02. Project DQN training, dynamic safety tests and comparative experiments remain pending.
- Phase 02 addressed asset provenance and verified the environment below. Later pilots must settle demand calibration, reward scaling, safety/preemption thresholds and censoring summaries before the evaluation freeze. No performance results have been produced in Phase 01.

## Phase 02 environment and foundation

The original specification governs feature scope. Its seven workflow stages map to the ten delivery phases. The system design was delivered in Phase 01. The legacy README combines incompatible dependency versions, so this foundation uses one TensorFlow/Keras generation with matching SUMO binary and client versions.

The outer intersection directory contains exact copies of all three inputs from reference Git revision ae185bb1d461c72217a10a9a8dcfbab11d83e179. Comparison with each corresponding Git blob succeeded. Byte preservation is explicit in .gitattributes. The application and its startup checks run independently of the ignored reference checkout. Optional legacy inference probes read temporary copies of the two historical checkpoints.

| Command or check executed on Linux x86_64 | Observed result |
|---|---|
| System Python package discovery and sumo --version | System Python 3.14.4, NumPy 2.3.5, TraCI/sumolib 1.25.0, SUMO 1.25.0. No system TensorFlow or Keras. |
| uv venv --python 3.12 .venv | Created a separate CPython 3.12.16 environment. |
| python3 main.py validate | All eight INI sections loaded and validated. |
| python3 -m pytest -q tests/test_foundation.py | 16 passed in the system interpreter. |
| python3 main.py smoke | Sandbox blocked local port allocation on first attempt. With localhost available, API 22, SUMO 1.25.0, TL program 0, 20 links, 70.0 simulated seconds, seed 1433957340. |
| python3 main.py --help and python3 main.py compare | Help lists seven commands. Reserved comparison command returned status 2 and identified phase 08. |
| Portable copy of main.py, traffic_control/, configs/ and intersection/ in a temporary directory | From a different working directory, configuration validation succeeded. Standalone SUMO loaded the copied network and routes through second 70 with one vehicle inserted. |
| python3 -m compileall -q main.py traffic_control tests | Completed successfully. |

New foundation files comprise main.py, requirements.txt, .gitattributes, the eight configs/*.ini files, traffic_control/{config,seeding,simulator}.py and package initializer, three intersection inputs, four test modules, and directory markers in models/ and results/{training,raw,summaries,graphs}/. Updated README.md, .gitignore, PROGRESS.md and docs/REQUIREMENTS_TRACEABILITY.md. The existing docs/ ignore rule still applies to the traceability file on disk.

### Final verification in the project environment

- Installed requirements.txt with uv. The initial sandboxed PyPI request failed DNS resolution. The approved online installer resolved 52 packages. After slow transfers, the two large Linux wheels (TensorFlow and SciPy) were fetched from PyPI and verified against their published SHA-256. The duplicate transfer was interrupted and installation completed with `UV_CACHE_DIR=/tmp/traffic-uv uv pip install --offline --python .venv -r requirements.txt /tmp/tensorflow-2.16.1-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl /tmp/scipy-1.14.1-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl`.
- `UV_CACHE_DIR=/tmp/traffic-uv uv pip check --python .venv` found all 52 packages compatible. Direct imports reported Python 3.12.16, TensorFlow 2.16.1, Keras 3.3.3, NumPy 1.26.4 and TraCI/sumolib 1.25.0. TensorFlow reported one CPU device.
- `.venv/bin/python main.py validate` succeeded. `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -q tests/test_model_runtime.py tests/test_legacy_models.py` passed all three checks. The miniature CPU fit saved/reloaded a .keras file with matching predictions. Both original H5 copies produced four finite outputs on one 80-feature input using compile=False.
- `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -q tests` with loopback access completed **20 passed, 2 warnings** in 4.87 s. Both warnings concerned protobuf Python type deprecations. The full suite includes the real headless SUMO integration test.
- Windows, graphical execution and GPU acceleration have setup instructions but were not exercised here. These platform coverage gaps do not block Phase 03 scenario generation.

## Phase 03 deterministic scenario inputs

- Reconciled the legacy random lane selection with the original brief's precomputation requirement. The generator uses the same network, 12 route IDs and edge pairs, with numeric route-compatible departure lanes. Both type IDs have passenger permissions and identical vehicle parameters. Their speed multiplier is fixed at 1, while in-simulation stochastic behavior uses the saved SUMO seed.
- Added `traffic_control/scenario_generator.py`, the `generate` CLI, scenario/seed settings and `results/scenarios/`. The generator publishes reusable route XML plus JSON with vehicle inputs, counts, settings, runtime versions and checksums. Training, validation and testing use distinct seed ranges. Tests cover the six cells, p=0/0.005/0.5/1, no-emergency draws, route and lane validity, arrival modes/ties, distribution weights, manifest consistency and checksum rejection.

| Command or check | Outcome on Linux, Python 3.12.16, NumPy 1.26.4 and SUMO/TraCI 1.25.0 |
|---|---|
| `.venv/bin/python main.py validate` | Configuration validated. |
| `.venv/bin/python main.py generate --demand low --distribution symmetric --split testing --repetition 0 --output <temp-directory>` (twice) | Seed 200000, 500 scheduled vehicles and 3 emergencies. Both calls reported the same route path. SHA-256 `9091c665e6a92037eb06a3d88b9540d0087f1cd12f63438acb6fe1d3d3307edd`. |
| `.venv/bin/python -m pytest -q tests/test_scenario_generation.py tests/test_foundation.py` | Initial unit run passed 35 tests. Four configuration rejection cases were added before the final suite. |
| `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -q tests` with loopback access | First run found six failures because SUMO retained its default speed-factor deviation. Expressing the factor with zero deviation fixed those failures. Final run **49 passed, 2 protobuf deprecation warnings**. All six short headless cases inserted every scheduled vehicle and matched manifest IDs, types and routes through TraCI. |
| `sha256sum intersection/*` and `git diff --check` | Original asset digests matched Phase 02 and the whitespace check completed. |

The short cases use 18/24/30 vehicles across a 70-second demand window with p=0.5 to exercise both types. They establish input compatibility and classification. Demand calibration, dynamic clearance safety and paired performance measurements remain later-phase work. The local docs/ ignore rule still applies to the architecture and traceability updates.

## Phase 04 shared signal safety and emergency preemption

The latest phase instruction moves the planned Phase 05 preemption work into Phase 04. This retains the original brief's sequence of core signal and priority work followed by baseline and learning delivery. The controller-facing request path and managed smoke are implemented. Fixed-time, training and greedy evaluation integration remain in Phase 07.

- Verified the original static TL program 0 and all 20 link triples, 16 incoming lane lengths and 20 conflict masks against live SUMO. The live API reports eight masks with an additional entry for the alternative right/through branch of that same inbound lane. Preserved the audited four-action order and checked that no action contains XML foes. The manager writes only verified state strings through TraCI's online program after startup.
- Exercised all four green holds and all 12 ordered transfers. With the non-default test settings, each transfer began yellow after 3 s, entered all-red after another 2 s and admitted green after another 3 s when empty. Repeating action 0 at the 8 s maximum forced a different group. A separate compatible EV case verified a grant at 1 s, release and yellow at the 5 s hard maximum, all-red at 7 s and another group at 9 s.
- Verified all 12 right, through and left movements using explicit EV trips. Cases cover arrival on compatible green, red, yellow and all-red, same-group batching, conflicting requests, shared hold deadline and cooldown, ordinary red-age and batch-limit reservations, and return to ordinary requests. Verified exit-edge clearance, horizon censoring and the distinction between unobserved disappearance and a reported arrival without verified clearance. In the manual-removal case, SUMO reported the removed ID as arrived.
- Staged a vehicle with its rear still within the junction and observed an extended all-red before switching. A stopped vehicle on an internal lane caused a failure with all 20 signals red through the configured timeout. Controlled-link mismatch was rejected before actuation and an out-of-band clock step invalidated the run.

| Command or check | Observed result on Linux x86_64, Python 3.12.16, SUMO and TraCI 1.25.0 |
|---|---|
| `.venv/bin/python -m pytest -q tests/test_signal_safety.py tests/test_emergency_priority.py` | 9 passed without opening SUMO. |
| `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -q -ra tests` with localhost access | **82 passed, 2 protobuf deprecation warnings, 0 skipped** in 36.06 s. Includes 24 targeted managed headless cases and the CLI smoke helper test. |
| `.venv/bin/python main.py smoke` with localhost access | TraCI API 22, 20 verified links, three managed transitions, 70 simulated seconds, seed 1433957340. |
| `.venv/bin/python main.py validate`, `.venv/bin/python -m compileall -q main.py traffic_control tests`, `sha256sum intersection/*`, `git diff --check` | Configuration and compilation succeeded, all three original input digests matched, whitespace check passed. |

The initial sandboxed TraCI run could not allocate a local port. The suite completed with loopback access. Acceptance covers the supplied network and one-second headless SUMO ticks. GUI and Windows were unexecuted. Timings still need pilot calibration under sustained mixed demand. Green opportunity and physical vehicle discharge are distinct outcomes. These simulation checks establish no real-world deployment safety. The existing Git ignore rule still applies to the planning files in docs/.

## Phase 05 emergency-aware state, reward and DQN

This phase brings observation and reward forward from the previous Phase 06 plan and the neural learning core forward from Phase 07. Phase 06 retains trip-level measurements. The fixed-time baseline, full multi-scenario training, and greedy testing entry points remain in Phase 07, consistent with the original brief's staged delivery.

- Implemented a 153-float encoder that preserves the legacy 80 incoming occupancy cells. The proposed 133-feature layout grouped right and through EVs, so five features are now recorded separately for each of the 12 intended movements. Snapshot speed, route, approach and vehicle class feed the encoder, reward and priority through the same TraCI observation.
- Replaced the proposed squared queue term with the requested linear time-average queue penalty applied over its elapsed exposure. The inbound stopped-time ledger keeps accrued seconds on exit. Default wait weights of 1 and 5 assign five times the class-specific cost to an emergency stopped second, with a separate shared queue cost. Phase 04 config directories load with default observation scales and decision spacing.
- Added seeded Keras DQN inference, epsilon-greedy selection, FIFO replay, Adam/MSE updates and configurable target-network synchronization. Bundles validate feature order, action order, network, reward, timing and software compatibility, and preserve the online model, optimizer and target weights. A loaded bundle starts fresh replay and random streams.
- The bounded episode records policy requests, arbiter targets and executed signal stages separately. The initial mandatory interval contributes to totals without a replay action. Preemption and clearance remain in the interval opened by the last actual request. Tests close an episode during the mandatory prefix and close a real decision during yellow, with no terminal bootstrap.

| Command or check | Observed result on Linux x86_64, Python 3.12.16, TensorFlow 2.16.1, Keras 3.3.3 and SUMO/TraCI 1.25.0 |
|---|---|
| `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -qs tests/test_observation_reward.py tests/test_dqn.py` | 8 passed. With a terminal target of −1.0, the synthetic action Q-value moved from 0.106997 to −0.963306 in 35 updates. The saved online predictions, optimizer variables and target weights matched on reload. |
| `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -qs tests/test_dqn.py tests/test_managed_sumo.py -k dqn`, with loopback access | 7 passed. The 33-second live DQN case made four real policy decisions, recorded 14 ticks with a west-left priority target, passed a visible EV feature into inference and completed one replay update. A deliberately early horizon passed with no decision, and a yellow horizon produced one terminal row. |
| `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -q -ra tests`, with loopback access | **97 passed, 2 protobuf deprecation warnings, 0 skipped** in 40.66 s. |
| `.venv/bin/python main.py validate`, compilation, intersection SHA-256 and whitespace checks | Passed. All three original intersection inputs retain their prior digests. |

The first live feature assertion used the wrong movement index. After correcting it, the trip still reached the junction before the first post-hold decision. Moving its deterministic departure position from 680 m to 650 m allowed the intended test to observe the EV at that decision. Platform coverage remains headless Linux CPU. This phase produced synthetic and smoke learning evidence. Full training, multi-scenario calibration and policy comparison remain unexecuted. The existing Git ignore rule still applies to docs/.

## Phase 06 fixed-time baseline

The Phase 06 instruction brings the baseline forward from Phase 07. The original trip-level reporting requirements remain open for integration before comparative testing. The fixed schedule consumes delivered ordinary green, advances past a partially served interrupted slot once, and preserves a pending unserved slot. This keeps restart order deterministic during repeated grants.

On Linux with Python 3.12.16 and SUMO/TraCI 1.25.0, the generated validation cases ran 140 s each (8 s demand plus 132 s clearance). With zero emergencies the baseline followed groups 0, 2, 3, 1 for 5, 6, 4, 3 s with 2 s yellow and 1 s all-red. In the four-emergency case all four cleared, followed by ordinary service of all four groups. The same saved zero-emergency bundle also ran with a constant request through the DQN policy interface. The standalone headless CLI wrote its trace and source route hash.

`TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -q -ra tests` with localhost access completed **100 passed, zero skipped, two protobuf deprecation warnings** in 45.21 s. Configuration validation and fixed-time CLI help passed. GUI launch and full comparative experiments were unexecuted.

## Phase 07 multi-scenario training pipeline

Original §§5–12 and 15–18 govern the training and reporting contract. Phase 07 requests only short execution. Full-scale training and research checkpoint selection therefore remain pending, while both smoke and full configurations are available. The full CPU command is in the [README](README.md#train-the-dqn).

| Executed check on Linux CPU, Python 3.12.16, TensorFlow 2.16.1, Keras 3.3.3, SUMO/TraCI 1.25.0 | Measured result |
|---|---|
| `.venv/bin/python main.py --configs configs/smoke_training train --output results/training/smoke-verified` | Six training runs covered all six cells once. Twelve greedy validation runs reused six separate validation seeds. Training generated 23 EVs across all four arms, observed 23 clearances, 20 priority grants and 155 seconds with priority differing from the ordinary request. |
| Replay and weight check | 29 policy transitions, 18 recorded minibatch losses and nine target synchronizations. Online weight SHA-256 changed from f922b253… to a86b18a7…. |
| Validation and save | Episodes 3 and 6 both scored −0.1654861111 reward units/s averaged across six cells. The prespecified earliest-tie rule selected episode 3. Both best and final model bundles are available. |
| Resume exercise | Copied the episode-3 checkpoint and matching configuration from the preliminary smoke run into a temporary directory, then ran `train --resume` with the same profile. The resumed final weight digest, selection, loss CSV and episode CSV matched the uninterrupted preliminary run. The final smoke added per-vehicle and clearance reporting. |
| Standalone greedy reload | Loaded `results/training/smoke-verified/best` using the smoke configuration on validation seed 100001. Six decisions, 120 s, mean queue 1.083 vehicles. |
| `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -q -ra tests` with loopback access | 102 passed, zero skipped, two protobuf deprecation warnings in 43.22 s. Both profiles validated. |

Smoke training emitted TensorFlow retracing warnings. GPU execution, sustained full-profile throughput and convergence were unverified. No testing scenarios entered training or checkpoint selection. The elevated smoke emergency rate provides mechanism coverage only.

## Phase 08 shared metrics and paired evaluation

Original §§11–12 require the full six-by-ten matrix. The Phase 08 execution limit restricts this verification to smoke runs. Full research acceptance remains open. See the [commands and metric definitions](README.md#paired-testing-and-raw-metrics).

- Linux, Python 3.12, TensorFlow 2.16.1, Keras 3.3.3, SUMO/TraCI 1.25.0, headless with loopback access. Ran `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python main.py --configs configs/smoke_training compare --model results/training/smoke-verified/best --runs 1 --output results/raw/phase08-smoke`. Six paired seeds 200000–200005, 12 runs, six saved route files. Recomputed route hashes and checked matching pair, seed, manifest and configuration fields. Repeating the command reused completed runs.
- Each controller saw 54 scheduled trips, including 19 generated, inserted and cleared emergencies. At 120 s, fixed-time had 1 arrival and 53 unfinished trips, DQN 9 arrivals and 45 unfinished. The short horizon, elevated probability 0.35 and smoke weights support functional checks only.
- Executed the standalone test command in the README. The low symmetric DQN vehicle CSV matched the paired one byte for byte.
- `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -q -ra tests` passed 106 tests with zero skips and two protobuf deprecation warnings in 45.58 s. Following the output lock and seed provenance checks, reran the four metrics and comparison tests, all passing in 1.31 s. The default 120-run scheduling and interruption test uses a stub simulator.
- Full training directory `results/training/full-01` reported partial status without a selected bundle. Full evaluation, GUI testing and Phase 09 statistical analysis were unexecuted.

## Phase 09 offline analysis and visualization

Phase 08 supplied the last verified paired runner and six smoke pairs. Phase 09 adds standalone analysis and plotting of saved data under original §13. The full research matrix remains a separate execution milestone.

- Linux, project Python 3.12 environment, SciPy 1.14.1 and Matplotlib 3.9.2. Ran `.venv/bin/python -m pytest -q tests/test_analysis.py --disable-warnings`. Three tests passed in 2.49 s with 14 Matplotlib/pyparsing deprecation warnings. Synthetic fixtures exercised matched differences, missing values, zero baselines, pooled weights, bootstrap and t intervals, exact sign tests, input mismatch and PNG output.
- Executed both [offline CLI commands](README.md#analyze-saved-results-and-regenerate-figures) against the Phase 07 training CSV and Phase 08 paired CSV. The output contains 312 seed/metric rows, 624 controller summary rows, 312 paired summary rows, six primary tests and the two provenance manifests. Verified all 11 PNG resolutions and matching PDF signatures, and reconciled the six plotted overall wait differences directly to the original run rows.
- Smoke evidence supplies one seed per scenario. Between-seed uncertainty requires additional independent pairs. The full training directory reports partial status. Next research action is completion of training and validation selection, followed by the held-out 60-pair evaluation. Phase 10 clean-checkout validation and release review remain open. This session ran offline analysis only.


## Phase 10 audit and bounded validation · 2026-12-26

Phase 09 was the last verified implementation on entry. Inspected the code, profiles, tests, traceability and local artifacts. All three original intersection files matched reference revision ae185bb byte for byte. Preserved nested changes and previous outputs. Removed the documentation ignore rule so the release documents can be included in source control. The implementation and docs remain local working-tree files pending commit.

- The prior smoke replay had 0/29 emergency-bearing states because policy visibility and mandatory priority shared a boundary. Observation v2 separates upstream visibility (750 m) from priority (150 m). New smoke replay had 19/28 states with nonzero emergency features. Old v1 bundles are incompatible.
- Unified training metrics with evaluation, corrected missing emergency and pending-trip values, updated training plots, checked vehicle manifests and model seed provenance, and made cached summaries verifiable with deterministic checksum ordering.
- Ubuntu x86_64 CPU, Python 3.12.16, TensorFlow 2.16.1, Keras 3.3.3, SUMO/TraCI 1.25.0. Initial sandbox smoke failed port allocation. With loopback, startup completed 70 s. `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -q -ra tests` passed 109 before changes and **113 after changes, zero failed or skipped, 16 deprecation warnings in 45.84 s**. Package compatibility passed for all 52 installed packages.
- Ran the [bounded commands](docs/EXECUTION_GUIDE.md#bounded-smoke-workflow) using the project interpreter. Generated scenario, standalone fixed-time, six training and twelve validation episodes, 18 updates, selected episode 3, reloaded greedy model, six pairs, four analysis tables and eleven PNG/PDF pairs. Checked all 312 differences against raw CSVs. Artifacts are local under `results/{training,raw,summaries,graphs}/phase10`. A temporary clean clone resumed from checkpoint 3 with matching histories. Fresh comparisons matched byte for byte after sorting checksum keys. See [measured evidence](docs/VALIDATION_REPORT.md).
- Updated README, architecture and traceability. Added validation report, experiment protocol, final requirements checklist and execution guide. Windows, GUI, GPU and clean dependency installation were unexecuted. Smoke results do not establish performance.

**Next action:** Review calibration and freeze settings under the [protocol](docs/EXPERIMENT_PROTOCOL.md). Use the [full-v2 commands](docs/EXECUTION_GUIDE.md#research-execution-after-settings-freeze). The older full-01 has six episode directories, partial status and no validation checkpoint. It predates observation v2. Full training, the 60 research pairs (120 runs), their statistical outputs and scientific conclusions remain pending. No lengthy experiment was launched.

## Final submission evidence collection

Reinspected phases 01–10 and both configuration profiles. Production training is configured for 120 episodes, 5,700 simulated seconds per run and p=0.005. The available Phase 10 comparative CSV is smoke evidence. No production checkpoint is present in this workspace. Preparing viewport-only recording and a persistent production workflow.

Preflight on Ubuntu 26.04.1, CPython 3.12.16, SUMO GUI/TraCI 1.25.0, TensorFlow CPU: production configuration validated and all three original intersection hashes matched. The sandbox blocked localhost on the initial test run. With local sockets, `.venv/bin/python -m pytest -q -ra tests` passed 113 tests with 16 deprecation warnings in 45.79 s. A graphical smoke pilot exposed a viewer waiting at shutdown. With --quit-on-end, results/training/verified-smoke completed unattended (6 training, 12 validation runs), selected checkpoint 3, and published final checkpoint 6. Its final weight digest matches the prior Phase 10 smoke digest. PNGs and H.264 MP4s were rendered from the SUMO viewport. The targeted fixed-time trace and smoke demonstrations are excluded from production estimates.

Production launched in detached tmux session `traffic-submission` with the original production INIs, CPU and selected graphical episodes. Episode 1 (low/symmetric, seed 123) completed in 142.57 wall seconds, accumulating 388 replay transitions, reward −1980, 499 normal arrivals and one emergency arrival. Replay warmup requires 600 transitions. The 20 s production clip samples simulation seconds 111–190, before the first scheduled emergency at 720 s. Episode 1 alone cannot estimate a controller effect. The persistent workflow runs paired comparison, release checks, analysis and 320 DPI PNG/PDF generation after training.

## Python 3.11 and SUMO 1.28 compatibility

Verified on Linux x86_64 CPU in a separate CPython 3.11.18 environment. The existing Python 3.12 environment and previous runs were left intact. The packaged simulator, data, TraCI and sumolib are pinned to 1.28.0. The simulator handshake and training, fixed-time and comparison records use one SUMO version. Keep older runs with their original software.

- Installed with `uv pip install -r requirements.txt`. All 11 direct pins matched installed metadata, including TensorFlow 2.16.1 and Keras 3.3.3. `uv pip check` found 55 compatible packages.
- Cleared the inherited `SUMO_HOME` pointing to the older system binary. Both `python main.py validate` and `python main.py --configs configs/smoke_training validate` passed. The sandbox initially blocked TraCI port allocation. With localhost access, `python main.py smoke` reported SUMO 1.28.0, API 22, 20 links, three transitions, 70 s and seed 1433957340.
- `TF_CPP_MIN_LOG_LEVEL=3 python -m pytest -q -ra tests` passed 114 tests with zero skips and 14 Matplotlib dependency deprecation warnings in 51.67 s.
- Checked notebook JSON, compiled its Python cells and ran `bash -n` on its shell cells. Exercised the training and export cells locally with temporary paths and `python -u main.py --configs configs/smoke_training train --device cpu --output RUN`, then repeated with `--resume`. Six training episodes and 12 validation runs produced 18 updates and checkpoints at episodes 3 and 6. TensorFlow logged retracing warnings. Resume preserved the selection report, and the archive contained both model bundles and the report.
- `git check-ignore -v` confirmed the evidence and notebook checkpoint exclusions. No evidence files were tracked. Hosted Colab, Drive mounting, Windows, GUI, GPU and full research training were not exercised in this check.

## Colab training output visibility · 2026-12-26

Replaced the training cell's `%%bash` pipeline with a Python subprocess reader that flushes merged stdout/stderr to the notebook and appends each line to the Drive log. The trainer now logs the starting/resumed episode count, each episode start with epsilon, and each validation scenario, alongside existing episode summaries and checkpoint messages. Simulation and learning settings are unchanged.

- `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -q tests/test_training_pipeline.py`: two passed, two protobuf deprecation warnings on Linux in the existing Python 3.12 environment.
- System Python local harness parsed every Python cell and ran `bash -n` on shell cells. Executed the training cell with temporary paths and a real synthetic child process: output arrived before child completion, logs appended across two invocations, resume was forwarded and exit status 7 raised `CalledProcessError`.
- Hosted Colab, Drive access and full SUMO training were not executed for this output-only change.


## Real-world SUMO view, regenerated evidence and GPU setup · 2026-12-26

The previously launched CPU production run reports 120 completed episodes. Its best/final bundles and selection/configuration were copied atomically into `models/submission`; the final export reloaded with four finite Q-values and 3,808 recorded updates. No CPU run or historical weights were overwritten.

- Added `configs/sumo_view.xml`, loaded by every GUI session, so the toolbar actually selects **real world**. Evidence capture uses a 30 m camera half-height, native viewport PNGs and optional SUMO-only window PNGs. A GUI check verified the visible dropdown, lane arrows, signals and vehicle sizes. Window selection checks the owning process/unique TraCI port and never falls back to the desktop.
- Ran `TF_CPP_MIN_LOG_LEVEL=3 /tmp/traffic-sumo128/bin/python scripts/regenerate_evidence.py --model results/training/submission/best --output results/evidence/clear-view-preflight --evidence /tmp/traffic-clear-preflight --window-screenshots`. Completed 12 demonstrations across all six cells and both controllers, then published 470 PNGs and 12 silent clips into `project_evidence`. Every PNG passed dimensions and sidecar checks; each controller pair shares the same route SHA-256. The 240 s demonstration profile uses 36/54/72 vehicles and p=0.12, excluded from research estimates. Earlier captures were moved into `project_evidence/archive/before-clear-views-20261226/`.
- Added reproducible GPU requirements, a CUDA matrix verification command, memory growth, a persistent train launcher and an atomic full-bundle exporter. The launcher exports completed GPU training into `models/rtx3050-run/{best,final}`. Local exporter checks covered exact copied bytes, repeated export and modified-output rejection. A tmux workflow waits for verified PyPI CUDA wheels, checks the GPU, runs a six-episode GPU smoke test, then starts 120 production episodes with GUI evidence at episodes 1, 60 and 120. GPU execution remains pending CUDA installation at this entry.
- Linux Python 3.11.18, TensorFlow 2.16.1, Keras 3.3.3, SUMO/TraCI 1.28.0: `env -u SUMO_HOME TF_CPP_MIN_LOG_LEVEL=3 /tmp/traffic-sumo128/bin/python -m pytest -q -ra tests` passed **116 tests, zero skips, 14 dependency warnings in 46.19 s**. The first full check inherited SUMO_HOME for system SUMO 1.25 and failed 30 runtime version checks; clearing it resolved those failures. Shell syntax, Python compilation and whitespace checks passed. No full paired research evaluation was launched.


## GitHub evidence curation and storage cleanup · 2026-12-26

Reviewed the full demonstration screenshot batches using contact sheets, sampled every one of the 12 silent clips with Video Understanding, and inspected all ten diagram labels and the CSV/model-selection sources. Published a compact `project_evidence/gallery/` with 15 selected screenshots, 12 H.264 clips, ten SVG diagrams, a 120-episode CPU training figure and its exported CSV/JSON inputs. The root README now explains the system, preview links, six paired demonstration scenarios, a trace-backed emergency sequence, training status, reproduction and local model export. All public links resolve to included files; the full research comparison remains pending.

- Removed the blanket docs exclusion and allowed only curated evidence plus its public Markdown guides through .gitignore. Environments, caches, raw captures, logs, models and run/replay outputs stay ignored. `python3 scripts/check_repository.py` verifies the Git upload candidates, relative Markdown targets, media/source hashes and file sizes. No commit or push was made in this task.
- Found a one-frame lag in application-window captures and deferred them until SUMO repaints, including the last tick. A deterministic regression test reproduces the stale-frame case. Replayed all 12 demonstrations: measurements and all MP4 hashes remained identical; refreshed toolbar PNGs show the correct trigger tick and signal stage. Published phase illustrations use matching viewport frames.
- Removed 964 redundant raw demonstration files/sidecars, superseded poor-quality pilot captures and stale panels after preserving the selected assets and provenance inventory. Kept original model bundles, all run measurements/checkpoints, active GPU captures and the nested reference checkout.
- Recovered approximately 1.66 GiB on the project disk and 2.27 GiB on /tmp by removing verified wheel downloads and unused caches after installation. Environment symlinks were checked first. Both Python environments and installed CUDA libraries remain available.
- The previous background GPU setup had failed while extracting into the quota-limited tmpfs cache. Retried with a disk-backed cache using the SHA-256-verified wheels. Actual CUDA matrix execution succeeded on the RTX 3050 (compute capability 8.6). The six-training/twelve-validation GPU smoke run completed 18 optimizer updates and exported complete best/final bundles into `models/rtx3050-smoke`. The independent 120-episode GPU run was subsequently cancelled and its partial artifacts deleted at the user's request; see the cleanup entry below. It is separate from the completed CPU history and gallery model.
- `env -u SUMO_HOME CUDA_VISIBLE_DEVICES='' TF_CPP_MIN_LOG_LEVEL=3 MPLCONFIGDIR=/tmp/traffic-mpl .venv-gpu/bin/python -m pytest -q -ra tests`: **117 passed, zero skipped or failed, 14 dependency warnings, 47.03 s**, Linux Python 3.11.18, TensorFlow 2.16.1, Keras 3.3.3 and SUMO/TraCI 1.28.0. Shell syntax and whitespace checks passed. See `project_evidence/gallery/data/validation.json`.

Final upload check: 176 eligible files, 5.87 MiB total; largest asset 0.47 MiB. An upload-only copy in a temporary Git repository passed all local Markdown link/hash checks and validated configuration from another working directory. All 27 published PNG/MP4 sidecars matched their media bytes.

## GPU run cancellation and cleanup · 2026-12-26

At the user's request, removed the partial `results/training/rtx3050-run` experiment. A host process inspection found no training process or tmux server before deletion; the remaining status file was stale. The log recorded 61 completed episodes, the start of episode 62, and the last committed checkpoint at episode 60. This was not a completed research run.

Deleted 607 files (116,108,130 logical bytes, approximately 110.73 MiB): the run inputs, measurements and replay/model checkpoints; its episode-1/60 raw training captures; its training/setup logs; and its temporary setup launcher. Retained the reusable GPU environment and tooling, completed GPU smoke artifacts, CPU training/model bundles, curated gallery and share ZIP. SHA-256 comparisons confirmed both CPU model files and the gallery manifest were unchanged. README and gallery status now record cancellation.

Validation: host `ps`/tmux inspection; exact-path absence checks after deletion; protected-file SHA-256 comparisons; `python3 scripts/check_repository.py`; targeted `git diff --check`. No training or simulation tests were run for this artifact-only cleanup.
