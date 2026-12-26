# Requirements traceability

Detailed product requirements are in the [original research brief](ORIGINAL_REQUIREMENTS.md). Phase 01 evidence is in the [audit](REPOSITORY_ANALYSIS.md). Design contracts are in the [architecture](ARCHITECTURE.md). Status “designed” means the contract and future evidence are specified. The [plan](IMPLEMENTATION_PLAN.md) defines phase exit criteria.

| Requirement | Baseline or design decision | Delivery phase | Acceptance evidence | Current status |
|---|---|---|---|---|
| Repository and execution inspection | Outer and nested checkout inventory, source flow, INIs, dependencies, training/test limits and artifacts | 01 | Audit includes file responsibilities, configured values, package metadata and probe outcomes | Documented |
| Intersection, phases, conflicts and action mapping | 16 inbound + 16 outbound lanes, 20 links, 4 protected green groups and corresponding yellows on TL | 01, 04 | Pinned XML and live phase, link and foe checks. All 12 dynamic transfers checked | Verified in 04 |
| Preserve geometry, SUMO/TraCI and Keras DQN | Pin verified asset, keep four requests and neural approximation | 02, 04, 05, 07 | Original asset hashes and live links match; managed SUMO episode uses a Keras model with four requests | Network and actuation verified in 04. DQN core verified in 05. Multi-scenario smoke learning verified in 07 and 10 |
| Saved model compatibility | Two distinct H5s with 80 inputs. Separate legacy encoder and versioned new checkpoint | 01, 02, 05, 07 | Versioned DQN round trip preserves Q-values, target weights and Adam state. Reject legacy files and incompatible metadata or digests | Historical probes passed in 02. Phase 05 bundle verified on CPU |
| Configurable 0.005 EV probability | Per-scheduled-vehicle Bernoulli, class independent of movement/timing | 03 | Validate range, defaults, p=0/p=1, stream independence and empty classes | Verified in 03 |
| Low, moderate, high × symmetric/asymmetric | Three offered counts and two four-arm weight vectors | 03, 07 | Six cells, configured weights and valid class/route counts. Realized demand calibration in training | Generation verified in 03 |
| Deterministic generation | Recorded independent streams, immutable XML and vehicle manifest | 03 | Same seed/config/version yields identical bytes, times and IDs | Verified in 03 |
| Expanded emergency-aware state | 153 ordered features with legacy occupancy, four queues, five features for each of 12 emergency movements and signal timing | 05 | Legacy bin boundaries, separate right/through/left slots, normalization, presence in neural input and SUMO inference | Verified in 05 |
| Configurable multi-component reward | Separate normal/emergency delay increments, average queue exposure and per-second discounted return | 05 | Hand-computed tick penalties, no refund on exit, valid scales, final and interrupted reward intervals | Verified in 05 |
| DQN learning core | Keras Q-values, seeded epsilon-greedy, bounded uniform replay, configurable hard target sync | 05 | Synthetic convergence, replay sampling and eviction, terminal masking, sync checks and learning from SUMO requests | Verified in 05 |
| Shared safety manager | Single actuator enforces min/max green, full yellow and occupied all-red clearance | 04 | All ordered changes and repeated holds, rear-overhang extension and occupied timeout, startup mismatch and clock faults | Verified in 04 |
| Shared emergency preemption | Route-aware detection, deterministic competition, compatible batching, maximum green and ordinary-service reservations | 04, 07 | All 12 movements, arrivals in every signal stage, exceptional outcomes and recovery tested using the shared request interface | Verified in 04 and exercised by the DQN episode in 05. Both controllers verified in 10 |
| Fixed-time baseline | Configured cycle, common safety and preemption, auditable resumption | 06 | Exact 5/6/4/3 s green slots and 2/1 s clearance traces, four emergency clearances, return to all four groups, standalone saved run | Verified headless |
| Multi-scenario DQN training | Seeded six-cell blocks, epsilon-greedy, replay, target net, held-out greedy selection | 07 | Six smoke training runs, twelve validation runs, changed weight digest, best/final reload and checkpoint resume | Pipeline verified on CPU; full research run pending |
| Six scenarios, ten paired seeds each | Identical manifest and SUMO seed per DQN/fixed-time pair | 08 | 60 complete pair keys, 120 runs and matching hashes/settings | Smoke verified, full matrix pending |
| Normal and emergency metrics | Separate delay, throughput, queue burden, completed/censored trips, EV service times | 06, 08 | Class totals reconcile to manifest, zero counts and missing values preserved | Implemented and tested |
| CSV and statistics | Vehicles/events/intervals/runs, then pairs and per-scenario summaries | 08, 09 | Unique keys, paired signs and denominators, reported uncertainty and adjusted primary tests | Raw CSVs and offline analyses smoke verified |
| Publication-quality graphs | Paired effects, class panels, units/sample sizes, vector and raster exports | 09 | Rebuild plotted points and intervals from frozen CSVs | Eleven PNG and PDF figures smoke verified |
| Unit and SUMO integration tests | Pure-function fixtures plus isolated headless sessions against actual network | 02–10 | Test logs with environment, measured results, skipped checks and reasons | 113 passed in 10, including model and real SUMO cases |
| Persistent rules, ten phases and reporting | Root instructions, progress ledger and phase gates | 01, ongoing | Six requested planning files, one status per phase, acceptance evidence linked on closure | Phase 10 audit documented, research evidence pending |

## Coverage of the original brief

| Brief sections | Delivery and verification |
|---|---|
| 1–2, 14 | Phases 01–02 and 07 preserve the intersection, action space, workflow and neural Q model. Phase 02 establishes the project layout and asset availability. |
| 3–4 | Phase 03 fixes vehicle ID, type, route, scheduled time, numeric lane and speed in the paired input. Verify all six demand/distribution combinations. |
| 5–8 | Phases 04–07 test every feature block, conflict and clearance rule, red-wait detection, bounded priority and higher per-second emergency penalty. |
| 9–11 | Phases 07–08 save training history, best/final weights and identical paired manifests, with the same post-demand allowance. |
| 12–13 | Phases 06, 08 and 09 cover class and overall counts, seconds, mean/max waits, per-approach queues, throughput, clearance, SD, intervals, percentage changes and standalone Matplotlib output. |
| 15–18 | Phases 02 and 10 supply pinned requirements, platform setup, GUI/headless commands and README. Validate separate entry points with a short smoke configuration and headless integration suite. |

## Phase 02 foundation evidence

| Original requirements | Implemented foundation | Verification boundary |
|---|---|---|
| §§2, 14–15 · Portable runtime and original input | Root intersection files are exact copies from ae185bb. A checksum and TLS readback guard startup. Python 3.11 and SUMO 1.28.0 dependency pins, Windows/Linux instructions, optional GPU setup, module-relative paths, executable/resource discovery and output directories are present. | Git-object byte comparison for all three files and 70-tick Linux headless run. Windows, GUI and GPU execution remain unverified. |
| §§3–8 · Configuration | Eight typed, validated INIs include emergency probability 0.005, all six scenario profiles, signal and emergency timings, and a higher emergency waiting penalty. | Unit checks cover parsing, probability boundaries, invalid inputs and cross-field constraints. Generation, actuation and rewards are later phases. |
| §§9–11 · Reproducibility | Distinct split seeds and deterministic derivation by scenario/repetition. Process utility seeds Python, NumPy and optionally TensorFlow. Smoke launcher supplies the derived SUMO seed. | Repeatable stream tests and actual seeded startup. Training and paired experiments remain planned. |
| §§15–18 · Usability and validation | CLI validation/smoke, phase-labelled future commands, automated foundation checks, model I/O probes and README. | Command evidence and outstanding platform coverage are recorded in the root progress ledger. |

The seven workflow stages in §18 group work across the ten delivery phases. Phase 01 supplied the system design. Phase 02 establishes its environment and configuration prerequisites. The authoritative project outcomes continue to apply in later phases.

Phase 02 closure: 20 tests passed on Linux with the pinned Python 3.12 environment, including the real TraCI session, per-run seed checks, CPU model round trip and legacy inference on both saved models. Two protobuf deprecation warnings were observed. See [the command ledger](../PROGRESS.md) for package versions, invocations and platform coverage.

## Phase 03 generation evidence

| Original requirements | Acceptance evidence |
|---|---|
| §§2–4 · Legal, configurable traffic | Network and original route snapshot digests match Phase 02. Generator resolves all 12 original two-edge routes and checks numeric departure lanes against the network. Tests cover demand across all six cells, Weibull/uniform arrivals, configured approach, destination and movement weights, and pinned departure speeds. |
| §§3–4, 16 · Emergency classification | Independent per-vehicle draw with default p=0.005. Tests exercise 0, 0.005, 0.5 and 1, including valid zero-emergency runs, unchanged non-class inputs and distributions across all approaches. Short TraCI runs confirmed both type IDs and passenger permissions in all six cells. |
| §§4, 9, 11 · Reusable paired inputs | Disjoint configured seed ranges, deterministic XML and JSON bytes, manifest/route consistency, saved-route reuse without regeneration, checksum validation and corruption rejection. Controller execution and paired outcome comparison remain in Phases 07–09. |
| §§15–17 · Usability and validation | README documents the CLI, weighting and seed mapping. The final Linux suite ran 49 tests, with two protobuf deprecation warnings. The [progress ledger](../PROGRESS.md) records the executed commands and verification limits. |

## Phase 04 signal and emergency evidence

| Original requirements | Acceptance evidence |
|---|---|
| §§2, 6, 16 · Original network and compatible four-action control | The live startup checks the original program and masks; all four green sets and 12 ordered changes were exercised. An injected link mismatch stopped startup before any write, and an outside clock step stopped the managed run. |
| §§6–7, 16 · Configurable and safe transition timings | Unit tests cover exact boundaries. Headless traces verify minimum green, maximum green during a compatible grant, repeat requests, full yellow and all-red, occupied-exit extension and timeout without leaving all-red. |
| §§7, 12, 16 · Emergency detection, arbitration and lifecycle | TraCI cases cover all route movements, arrival in green/red/yellow/all-red, compatible cohorts, competing requests and recovery. Unit fixtures cover tie order, late compatible joins sharing the hold deadline, invalid readings, disappearance, teleport and horizon censoring. Events distinguish a priority grant, a verified crossing and a reported arrival without verified clearance. |
| §§7, 10 · Shared mechanism and starvation protection | The same controller-request interface handles both repeated and sequenced requests. Red-age and consecutive-batch integration cases demonstrate ordinary service with clearance. Full fixed-time and DQN execution, trip-level metrics and paired experiments remain in their scheduled phases. |
| §§15–18 · Executed verification and scope | The full headless Linux suite passed 82 tests with no skips. CLI smoke verified 20 links and completed 70 s with three managed transitions. The [progress ledger](../PROGRESS.md#phase-04-shared-signal-safety-and-emergency-preemption) records commands, environment and unexecuted validation. |

## Phase 05 state, reward and DQN evidence

| Original requirements | Acceptance evidence |
|---|---|
| §§2, 5–6, 16 · Real state and four neural actions | Tests preserve the 80 occupancy cells at the original distance boundaries and validate 153 normalized values, the 12 intended movements, queues and signal timing. Changing only emergency inputs changes Keras Q-values. In the live smoke a west-left EV feature reached the inference callback. The original network and verified action order are preserved. |
| §§7–8 · Safe policy integration and reward | The shared signal manager records requests and actual green or clearance separately, with 14 west-left priority-target ticks in the 33-second case. Replay retains the original request. Unit tests reproduce default incremental penalties, queue exposure and exit accounting by hand. The episode test reconciles its discounted total from the forced prefix and all policy intervals. |
| §§2, 9, 16 · Replay, targets and model compatibility | Tested FIFO eviction, seeded epsilon-greedy, uniform sampling without replacement, variable-duration discount, no terminal bootstrap and configured target synchronization. CPU training improved the synthetic Q-value toward its known target. The checkpoint round trip preserves Q-values, target and optimizer state; legacy input and incompatible metadata or hashes are rejected. |
| §§9–13, 15–18 · Delivery boundaries and verification | The final regression suite ran 97 tests with zero skips. The [progress ledger](../PROGRESS.md#phase-05-emergency-aware-state-reward-and-dqn) records commands, environment and measured results. Trip analytics, the fixed-time baseline, full training and paired comparison remain scheduled. |

## Phase 06 fixed-time baseline evidence

Original §§6–7, 10–11 and 15–16 are covered by the cyclic request controller, the common saved-scenario runner, and the CLI. The schedule takes only its configuration and delivered signal ticks. It consults neither vehicle observations nor model predictions. Both controller paths consumed one saved zero-emergency bundle through the common runner. A second generated bundle exercised four emergency trips. Timing, resumption and CLI output assertions passed in the [full regression run](../PROGRESS.md#phase-06-fixed-time-baseline). Full paired experiments remain pending.

## Phase 07 training evidence

| Original requirement | Delivered and verified |
|---|---|
| §§3–4, 9 · Configurable emergency traffic and balanced learning | Separate full and smoke profiles, cyclic or shuffled six-cell blocks, distinct training visits and fixed validation seeds. The six training smoke runs saw emergencies on four approaches. Full probability remains 0.005. |
| §§5–9 · Integrated learning and safe priority | The common runner produced 153-feature policy inputs and 29 legitimate replay transitions. Eighteen minibatch updates changed weights; priority grants and overrides were observed in SUMO. Validation consumed no replay samples and performed no updates. |
| §§9, 12–13 · Training history and performance | Saved episode reward, epsilon, loss per update, seed/hash, class counts, stopped time, queues by class and approach, completion, censoring, emergency clearance, per-vehicle CSVs and priority events. Comparative aggregation and plots remain later deliverables. |
| §§9, 15–18 · Checkpoints, reproducibility and execution | Independent train/test commands, effective configuration, model and replay checkpoints, selection metadata and portable best/final bundles. Resume reproduced the uninterrupted smoke weights and histories; frozen inference on a validation bundle succeeded. See the [command ledger](../PROGRESS.md#phase-07-multi-scenario-training-pipeline). |

## Phase 08 evidence

| Original sections | Implementation and verification |
|---|---|
| §§4, 9–11, 15 | `traffic_control/comparison.py` schedules held-out scenarios and runs fixed-time then frozen DQN against the same saved route via `episode.py`. Configuration and model snapshots, controller checksums, pair IDs, locks and partial status support resume. `tests/test_comparison.py` covers the default plan with mocked episodes, interrupted retries, duplicate prevention and route tampering. |
| §§7, 12 | `metrics.py` joins the shared waiting ledger, trip timestamps and priority events to each scheduled ID. `tests/test_metrics.py` verifies class separation, queue exposure, unfinished and pending trips, missing emergency data, clearance censoring and throughput versus arrivals. |
| §§13–18 | [Execution evidence](../PROGRESS.md#phase-08-shared-metrics-and-paired-evaluation) covers six real smoke pairs, standalone greedy replay and raw CSVs. [Reproduction commands](../README.md#paired-testing-and-raw-metrics) cover the full experiment. Research weights, 60 observed pairs and statistical summaries and figures remain pending. |

## Phase 09 evidence

Original §§12–13 and 15–18 are implemented by the independent `analyze` and `visualize` commands. Seed-matched estimates retain eligibility, censoring counts in the raw inputs, percentage direction, sample sizes and uncertainty. The standalone plotter reads analysis tables and training history. Synthetic calculation tests and saved smoke CSV integration cover the computations and eleven required figure categories. See the [Phase 09 results and remaining research milestones](../PROGRESS.md#phase-09-offline-analysis-and-visualization).


## Phase 10 evidence

The [30-item audit](FINAL_REQUIREMENTS_CHECKLIST.md) and [validation report](VALIDATION_REPORT.md) cover original §§1–18. Observation v2 separates the 750 m policy range from 150 m preemption. The smoke replay contained 19 emergency-bearing observations among 28 requests. Training, validation and evaluation now share missing-value and journey handling. Model split provenance, vehicle-manifest checks and completion-record validation strengthen paired retries. The Linux suite passed 113 tests with zero skips. Clean source reruns reproduced controller exports exactly.

The [protocol](EXPERIMENT_PROTOCOL.md) and [commands](EXECUTION_GUIDE.md) cover remaining research acceptance for §§9, 11–13 and 18. Full training, 120 observed research runs, research summaries and conclusions are pending. Windows, GUI and GPU remain unexecuted.

## Submission evidence collection

The 113-test localhost run and completed six-episode graphical smoke exercise verify GUI/headless continuity, the existing learning pipeline and viewport capture on Ubuntu. See project_evidence/EVIDENCE_INDEX.md and results/training/verified-smoke/selection.json. Official performance remains pending the full training and 60-pair release check.

## Runtime compatibility

Original §§2 and 14–15 are covered by the [Python 3.11 and SUMO 1.28 verification](../PROGRESS.md#python-311-and-sumo-128-compatibility). Linux CPU verification passed all 114 tests and the headless startup check. The [Colab notebook](../train_colab.ipynb) uses the project requirements and a separate Drive directory. Training, resume and model export passed a local smoke exercise. Hosted Colab and Drive access remain unverified.

Training output visibility (§§9, 12, 15): the notebook streams and flushes child output to the cell and log; the trainer reports episode starts and validation scenarios. Local real-subprocess checks covered delivery before exit, appended logs, resume forwarding and failure propagation; two training tests passed. See the [output verification ledger](../PROGRESS.md#colab-training-output-visibility--2026-12-26). Hosted Colab remains unexecuted.


## Clear simulation evidence and GPU execution preparation

Original §§12–15: GUI startup now loads the real world scheme; a close camera and optional process-scoped application captures produce readable junction evidence. Twelve completed six-cell controller demonstrations yielded 470 PNGs and 12 silent clips, with dimensions, sidecars and paired route hashes verified. They use a labelled demonstration profile, not research estimates. The completed CPU model was exported and reloaded. The full pinned-environment suite passed 116 tests. GPU requirements, verification, memory growth, persistent launching and automatic complete model export are implemented; actual CUDA training acceptance remains pending the installation at this entry. See the [ledger](../PROGRESS.md#real-world-sumo-view-regenerated-evidence-and-gpu-setup--2026-12-26).


## GitHub-ready evidence and CUDA verification

Original §§12–15: the [public evidence gallery](../project_evidence/README.md) contains 15 reviewed screenshots, all 12 demonstration clips, diagrams, the complete CPU training chart and source CSVs. Source/capture hashes and the event trace support the captions. Toolbar repaint timing now has a regression test and a verified replay. The [latest check record](../project_evidence/gallery/data/validation.json) records 117 passing tests. Actual RTX 3050 computation and a six-episode GPU training/export check completed; a separate full GPU run is active. Full held-out research results remain pending. Upload checks exclude environments, caches, model binaries, raw captures and large run artifacts while including all linked documentation. See the [curation ledger](../PROGRESS.md#github-evidence-curation-and-storage-cleanup--2026-12-26).
