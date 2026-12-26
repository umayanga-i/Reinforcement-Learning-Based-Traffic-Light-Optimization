# Emergency-aware DQN system design

**Status:** Phase 05 adds the observation, reward, Keras DQN and managed policy episode to the implemented scenario and signal components. Phase 06 adds the fixed-time baseline. Phase 07 implements the multi-scenario training pipeline. Phases 08–10 added paired evaluation, offline analysis and smoke validation. See the [validation report](VALIDATION_REPORT.md) for implemented scope. Full research execution remains pending. Observed network IDs, link tables, signal strings, original DQN and environment evidence are in the [repository analysis](REPOSITORY_ANALYSIS.md). The [original research brief](ORIGINAL_REQUIREMENTS.md) supplies the detailed feature and measurement requirements. Demand counts, splits, feature scales, timing thresholds and reward weights below are design choices to validate and freeze before evaluation.

## Components and ownership

| Component | Accepts | Produces or owns |
|---|---|---|
| Configuration and network loader | Typed INI sections, XML and live TraCI program | Validated immutable settings, input hashes, external lane lengths, route-to-link-to-action map, phase pairs and foe sets |
| Scenario generator | Scenario spec, scenario seed, network inventory | Immutable route XML plus ordered vehicle manifest with class, movement and scheduled departure |
| Episode runner | Closed scenario, controller, preemption policy, safety manager | One isolated headless SUMO process, clock, snapshots, lifecycle and event stream |
| Observation/reward/metrics | The same time-stamped snapshots and events | Versioned float vector, interval reward components and class-specific measurements |
| DQN or fixed-time controller | Eligible decision and controller state | One requested member of the same four-action space |
| Emergency arbiter | Inbound emergency movements and active service record | Hold, serve or release request with reason and target vehicle |
| Signal safety manager | Current phase, normal/priority request, timers, junction occupancy | Sole writer of signal commands and timestamped actual-phase transitions |
| Training and evaluation runners | Manifests, versioned model and run settings | Replay/checkpoint history or paired immutable run directories |
| Analysis | Validated CSVs plus pair manifests | Per-seed differences, uncertainty, figures and reproducible report |

Keep recognizable training/testing entry points and INI configuration. Provide separate CLI commands for training, greedy testing, fixed-time, paired runs and offline plotting. Support GUI and headless modes and document installation on Windows and Linux with CPU as the reproducible default. Move shared episode behavior behind them. Use a thin TraCI adapter to snapshot the simulator once per tick. Keep feature encoding, priority arbitration, replay targets and metric aggregation callable with plain Python/NumPy inputs. Store research code and reproducible asset references in the outer project. Phase 02 resolves how a fresh clone obtains the verified assets and records their provenance. Never depend on the nested virtual environment.

## Scenarios and reproducibility

Phase 03 implements this input contract in `traffic_control/scenario_generator.py`. The [README](../README.md) documents the command and file layout.

A scenario is one demand level crossed with one approach distribution. Proposed counts per 5,400 scheduled seconds are **500 / 1,000 / 1,500** for low / moderate / high. Moderate anchors the legacy case. Proposed approach weights in **N, E, S, W** order are **(0.25, 0.25, 0.25, 0.25)** for symmetric and **(0.40, 0.10, 0.40, 0.10)** for asymmetric. Labels describe offered demand. Use training/pilot seeds to assess realized queues, insertion delays and starvation before freezing counts. Default right/through/left probabilities are 0.125/0.75/0.125. For each origin, multiply those probabilities by its destination weights and normalize over its three legal exits. Resolve the original two-edge route IDs from the route snapshot and verify connections and departure lanes in the network.

For each scheduled vehicle sample one independent emergency indicator with configurable probability **0.005**, inclusive allowed range [0,1]. Emit distinct type IDs and a stable manifest ID. Use the same physical and car-following parameters and signal obedience for both types in the main comparison. Both types use passenger class, the same original physical and car-following parameters, and a unit speed factor with zero deviation. Priority comes from signal control. Preserve all draws including zero-emergency episodes. A 500-vehicle scenario expects 2.5 emergency vehicles, not a fixed quota.

Use local NumPy generators split from a recorded SeedSequence with stable numeric substream IDs for arrivals, origins, turns, departure lanes and class. Generator v1 supports uniform draws on [0,1) and defaults to Weibull shape 2. For Weibull, divide draws by the larger of 1 and the ceiling of the sample maximum (0 for an empty sample). Multiply the resulting fractions by demand window D, floor and cap at D−1 to obtain integer scheduled seconds in [0,D). Use stable sort by departure then generated index, stable XML encoding and deterministic IDs. Repeating the same configuration, generator version and seed must reproduce the same bytes. A change to emergency probability must leave scheduled IDs, timing and movements stable. Precompute a numeric departure lane from the legal lanes for the movement (right 0, through 0–2, left 3). Write that lane and the same configured departure speed (initially 10 m/s) into both the manifest and XML. Allocate disjoint scenario seeds via validated split ranges and use the scenario seed explicitly for SUMO's subsequent vehicle dynamics. Pair on exactly the same demand file and SUMO seed, allowing downstream trajectories to depend on the controller.

The scenario manifest records effective scenario configuration, generator version, counts, route and network hashes, scenario/SUMO seeds and Python/NumPy versions. Training and paired configuration snapshots record versions and settings. Archive the source revision and working-tree changes separately. Derive separate seed streams for training scenario order, model initialization, exploration, replay and fitting. Use deterministic TensorFlow operations where supported and record device/backend. Pause on failed validation of negative counts, malformed splits, unknown movements, impossible time intervals or incompatible schema. Publish each route file and its JSON manifest together by an atomic directory rename. Load and checksum the same input before either paired run. Keep controller output paths and partial/failed run status separate from the saved demand.

## Signal control and emergency service

**Verified intersection.** The manager starts at t=0 with a one-second SUMO step and action 0 already green in the supplied static program `0`. Startup compares the pinned network checksum, active TLS, phase strings and durations, 20 controlled-link tuples, inbound lane lengths and live internal-lane conflicts to the XML. The live conflict API also returns four pairs of mutually exclusive right/through connections sharing an incoming lane. The startup check verifies those pairs separately from the XML conflict mask. All four XML green sets are internally free of junction foes, and every pair of distinct groups has at least one foe. The validated order remains N/S through-right, N/S left, E/W through-right, E/W left. See the [audit tables](REPOSITORY_ANALYSIS.md#signal-plan-and-conflicts).

**Single writer.** `SignalManager.step(action)` is the shared entry point for ordinary requests, including the last held request between policy decisions. It reads timestamped TraCI observations, arbitrates emergency and ordinary demand, computes the transition, applies a verified signal string if needed and advances SUMO by one second. The manager adopts the initial green in TraCI's `online` mode, which disables autonomous cycling. Each change is one write of the verified green, its verified yellow, or one red per controlled link. The manager verifies the state, program and clock before and after every step. The smoke command and DQN episode exercise this same path. The Phase 06 fixed-time runner uses it for every tick.

**Transition timers.** Green holds for the configured minimum before an incompatible request can trigger yellow. Repeated requests leave the timer running. Maximum green is a hard limit, including during emergency service. At that boundary the manager starts yellow, ends any active granted emergency batch and makes the next green a different group. When the ordinary and emergency requests both yield the outgoing group as target, the oldest waiting ordinary group takes the next green, with action index breaking ties. Cyclic order supplies the fallback when no other ordinary group is waiting. Every change completes the outgoing group's full yellow and the configured all-red minimum. No target can cancel or shorten clearance. After the minimum, all internal lanes must be empty and no outgoing vehicle's rear may still span the junction. Occupancy extends all-red up to the configured timeout. If it remains occupied at the timeout, the run fails with all-red still displayed.

**Detection and arbitration.** The shared TraCI adapter identifies `emergency_vehicle`, uses the inbound and next route edge to find the intended group, and subtracts the current lane position from its verified length to measure distance to the stop line. Requests become eligible within the configured zone. The oldest valid detection goes first. Among simultaneous detections, compatible green takes precedence, followed by shortest distance and vehicle ID. The chosen request stays latched through clearance while eligible. An already-compatible vehicle can be served on the existing green. A batch can grant any detected, eligible EV in that same action; conflicting groups wait. If one member clears, previously granted members keep the remainder of the same hold budget.

**Hold and fairness.** A batch's hold clock starts with its first actual green grant. Late compatible arrivals share that deadline. On expiration the manager releases the batch and gives its action a cooldown before another priority grant. A maximum-green cutoff, ordinary-demand reservation or other release also gives interrupted vehicles a per-vehicle cooldown. Ordinary red age measures uninterrupted demand for a group while it lacks green. At the red-age threshold the oldest waiting ordinary group reserves the next safe green. The consecutive-batch cap also reserves ordinary service once the current batch ends if ordinary demand is waiting. A reserved group receives at least a full minimum green before priority decisions resume. The red-age threshold triggers service at a safe opportunity, so yellow, occupied clearance and earlier reservations may add delay. This is a bound on priority interference and a guarantee of a green opportunity under clearable conditions. Vehicle discharge also depends on queues and downstream capacity.

**Event and horizon contract.** The manager exposes records with `time_s` and `event`, including detection distance in metres, compatible status, priority requests, actual grants, overrides, transition durations, red-age reservations, junction entry and verified exit. Clearance time runs from detection until the vehicle's front is observed on its intended outgoing edge. Clearance used to admit the next signal group also accounts for the vehicle's rear. A missing, teleported or invalid observation closes the active record with that outcome. An ID that SUMO reports as arrived without an observed crossing is logged separately, since SUMO can report a manual removal that way. `finish()` consumes the final snapshot and records every open detection as unfinished. The shared metrics reconcile these records with scheduled, inserted and trip-arrival counts so vehicles outside the detection zone or still outbound at the horizon can be accounted for.

**Pilot values.** The INIs set 10 s minimum green, 60 s maximum green, 4 s yellow, 2 s minimum all-red, a 120 s occupancy timeout beyond that minimum, 150 m detection, 45 s priority hold, 10 s cooldown, two consecutive batches and a 180 s ordinary red-age threshold. The deterministic tests use shorter settings where needed to exercise boundaries. Demand-level calibration and the experiment freeze remain later-phase work.

## Observation, reward and learning

### Observation v2

The Keras input has **153 float32 features**. The shared TraCI adapter captures inbound position, speed and type and resolves the next route edge once per tick. The encoder and reward ledger consume that snapshot. A vehicle is stopped when its speed is below 0.1 m/s. Scale and clip continuous values to [0, 1]. The model bundle records every feature name in order.

| Indices | Features and normalization |
|---|---|
| 0–9, 10–19 | W general, W left binary occupancy |
| 20–29, 30–39 | N general, N left binary occupancy |
| 40–49, 50–59 | E general, E left binary occupancy |
| 60–69, 70–79 | S general, S left binary occupancy |
| 80, 81, 82, 83 | Stopped inbound counts for N, E, S, W, divided by `queue_scale_vehicles` (30 by default) |
| 84–98 | W right, W through, W left emergency features, with five values per movement |
| 99–113 | N right, N through, N left emergency features, with five values per movement |
| 114–128 | E right, E through, E left emergency features, with five values per movement |
| 129–143 | S right, S through, S left emergency features, with five values per movement |
| 144–147 | Green one-hot in action order N/S through-right, N/S left, E/W through-right, E/W left |
| 148 | Elapsed green seconds divided by maximum green seconds (60 by default) |
| 149–152 | Seconds since each group's green ended, in action order, divided by `max_red_seconds` (180 by default). The currently green group has age zero. Groups awaiting their first green count from t=0. |

Occupancy uses the physical lane. Lanes 0–2 form each general group and lane 3 forms the left group. The legacy distance boundaries are 7, 14, 21, 28, 40, 60, 100, 160 and 400 m from the stop line. At a boundary, use the farther cell. The last cell includes the lane start. A cell is 1 when at least one inbound vehicle of either type occupies it. Distance uses the lane length read from the verified network.

Emergency groups use the intended route movement. They encode vehicles through the policy observation range (`emergency_range_metres`, 750 m by default). The priority arbiter still uses 150 m. The earlier v1 encoder shared that shorter boundary and ordinarily hid approaching emergencies during policy decisions. The v2 loader rejects v1 feature semantics. For a movement's five consecutive indices, the fields are as follows.

| Offset | Feature | Normalization |
|---|---|---|
| 0 | At least one inbound EV in the zone | Binary |
| 1 | Number of inbound EVs in the zone | Divide by `emergency_count_scale` (4 by default) |
| 2 | Proximity of the nearest EV | 1 − distance in metres / policy observation range in metres |
| 3 | Greatest cumulative inbound stopped time among those EVs | Divide by `emergency_wait_scale_seconds` (60 s by default) |
| 4 | At least one of those EVs is stopped facing red for its intended movement | Binary |

An empty emergency group has five zeros. An inbound EV outside the policy range can still contribute to occupancy, queue and stopped time. If encoding a clearance snapshot for inspection, green indicators and elapsed green are zero. Movements in the outgoing yellow group do not set the red indicator while yellow is displayed. Policy decisions use green snapshots.

### Reward v1

Each one-second tick samples the inbound lanes at the beginning of the interval. A stopped vehicle contributes one vehicle-second to its class's cumulative wait and one vehicle-second to queue exposure. This discrete-time estimate covers observed inbound wait. The per-vehicle ledger retains accrued wait on exit or disappearance, with no subtraction or artificial positive reward. Reporting tracks insertion delay separately. Downstream waiting is outside the measured stop window.

Let ΔWₙ and ΔWₑ be the incremental normal and emergency stopped vehicle-seconds during a tick, and Q be the total stopped inbound count. Tick utility is

```text
u = −wₙ ΔWₙ / S_W − wₑ ΔWₑ / S_W − w_q Q Δt / S_Q, with Δt = 1 s
```

The queue component uses the interval's mean queue and its duration. Before discounting, the interval queue penalty is `w_q × mean_queue_vehicles × elapsed_s / S_Q`. The runner stores the queue exposure and exposes that time-weighted mean. Discounted replay sums the per-second terms in order so the same seconds receive the same discount if decision boundaries shift.

The pilot INI uses wₙ = 1, wₑ = 5 and w_q = 1, with S_W = 10 vehicle-seconds and S_Q = 100 vehicle-seconds. A stopped second contributes 0.1 normal or 0.5 emergency units from its wait term. The shared queue term adds 0.01 per stopped vehicle-second. With these scales, the class-specific wait drives the reward while the queue term adds a traffic-wide cost. Validation on mixed demand will determine the final scales. The configuration enforces finite nonnegative weights, positive scales and strictly greater emergency wait weight.

### Decision attribution and DQN

`run_dqn_episode` runs the same signal manager as the signal smoke, on an explicitly bounded episode. On an ordinary green after minimum green, the manager can accept a new request if at least `decision_seconds` (10 s by default) has elapsed since the last request. During an emergency or reserved ordinary service, during clearance, or before minimum green, the previous ordinary request remains in effect as input to the manager. Maximum green can force a departure even when a fresh ordinary request repeats the group. The time until the next policy decision can exceed the configured decision spacing.

The runner exposes a per-tick record of fresh policy action, held ordinary request, emergency target, selected target, actual green or clearance stage, and arbitration reason. An interval begins at a real policy request and extends to the next such decision, including preemption and clearance. It stores the **requested** action and the observed reward under the shared manager. The initial mandatory interval contributes to episode totals, with no replay row. At the finite horizon the runner closes any open decision as terminal after charging the final simulated tick. A horizon during yellow or all-red does not truncate the reward interval early or admit a new green.

For elapsed duration T and per-second discount γ, replay stores `R = Σₖ γᵏ uₖ` for k = 0 through T − 1. A nonterminal target is `R + γᵀ max Q_target(next_state)`. Terminal samples use R and no next state. Other outputs keep their pre-update online predictions. The default discount is 0.98 per second, a pilot value to check during training.

The online model preserves the reference five 400-unit ReLU dense layers by default and has four linear outputs. Hidden widths, Adam learning rate, uniform FIFO replay capacity, warmup, batch size, epsilon endpoints and hard target sync interval are configurable in `training.ini`. The target starts with the online weights and hard-copies every 100 updates by default, keeping the bootstrap estimates stable between syncs. Exploration, replay sampling and initial weights use separate seeded streams.

A versioned model bundle stores the Keras online model and optimizer, target weights, update count, seeds and SHA-256 checksums. The loader checks state version and feature order, input dimension, action order and version, reward version and settings, time and signal contracts, runtime versions and file hashes. It also checks the loaded network dimensions and architecture. Legacy 80-input H5 files belong to the historical inference probes. A loaded bundle restores model and optimizer state with fresh replay and random streams. Exact training resumption uses the surrounding validation checkpoint described below. Model metadata also records the original scenario seed ranges for paired evaluation.

## Controllers and experimental unit

**Fixed-time baseline (implemented in Phase 06).** The schedule consumes only delivered signal ticks. Each slot names a verified action and a green duration within the shared limits. The cycle covers all four actions and may repeat an action in nonadjacent slots. If the first slot differs from the initial physical green, the shared manager clears the initial group safely before serving it. Emergency service or a fairness reservation ends a partially served slot. On release the next planned slot gets its ordinary green budget. A pending slot with zero delivered seconds stays pending throughout the interruption. Clearance consumes no slot time. This avoids repeatedly servicing the same interrupted slot and keeps the ordinary plan independent of traffic observations. The manager retains authority over every transition, including maximum green.

Both controllers enter through `episode.run_scenario`, which verifies the scenario bundle, launches the original network with its saved SUMO seed, enforces the manager's one-second step, and uses the saved demand-plus-clearance horizon. Supplying a policy callable selects the Phase 05 DQN decision path. Both paths use the same clock, vehicle snapshot, arbiter, reward ledger and signal trace. The standalone command records the inputs and trace for later analysis.

**Training.** Shuffle balanced blocks containing all six scenarios. Vary scenario seeds on each revisit, share replay and one model across cases, and log occupancy of each scenario in training. Persist episode reward, class waits, queues, scenario and epsilon. Keep the final checkpoint as well as the best validation checkpoint. Use an independent validation split with greedy policy for checkpoint selection against a prespecified aggregate metric. Reserve evaluation seeds entirely. Freeze selected weights, reward/configuration and baseline timing before the paired runs. A single trained checkpoint yields inference conditional on that checkpoint. Generalization across training initializations requires a separate experiment.

**Paired evaluation.** Cross low/moderate/high with symmetric/asymmetric. Pre-register ten distinct held-out seeds for each of the six cells (prefer distinct seed sets across cells). The unit is one (scenario, seed) manifest. Run frozen greedy DQN and fixed-time for each, giving **60 pairs, 120 controller runs**. Make repeats configurable with ten per cell for the primary comparison. Match route bytes, SUMO seed, H, delta-t, clearance, preemption, metrics and vehicle dynamics. Isolate run outputs, use a frozen pair order or recorded randomized run order, and verify both sides and their provenance before aggregation. Retry failures against the original manifest. Report incomplete pairs and reasons.

## Metrics, exports and analysis

Stop admissions from the demand schedule at D (previously scheduled vehicles may still insert). Run both controllers to H = D + a shared configurable post-demand clearance allowance. Record D, H and the same observation window on both sides. Track scheduled, inserted, stop-line approach, detected, granted, cleared, arrived, teleported/removed and pending IDs with timestamps as applicable. Join on vehicle ID within pair. Capture insertion wait separately from in-network stopped time. Report the same base measures by **normal** and **emergency** class: counts scheduled/inserted/cleared/arrived, inbound stopped vehicle-seconds, average delay, throughput (clearances/hour), travel time for completed trips, and numbers still waiting for insertion, inbound, in junction or outbound at H. Record anomalous disappearances and keep failed runs visible.

Export class and overall total/mean recorded waiting seconds, maximum emergency wait, and time-average stopped counts per approach, per class and for the full intersection. Count completed journeys and report arrivals/hour separately from junction clearances/hour. Derive overall means from summed numerators and denominators. Report emergency generated and measured counts with every emergency estimate.

Primary proposed emergency outcome is mean **observed insertion delay plus inbound stopped time per scheduled emergency by H** (seconds). For a pending insertion use H minus scheduled departure. Use observed-to-H values for unfinished vehicles. Report the identical normal outcome alongside it. Also report emergency detection-to-grant and detection-to-clear durations with censoring counts. Durations requiring an endpoint use completed-event denominators and state those denominators. Zero denominator gives a missing value with count zero. Include throughput and residual queues to expose horizon effects.

The following design table describes logical joins. The implementation uses the controller directory for run identity and file order for event index. Interval end is start plus elapsed seconds. Derive actual transitions from signals and events. Trip locations and grant times are in vehicles.csv. The [execution guide](EXECUTION_GUIDE.md) describes the released workflow.

| Export | Logical contents |
|---|---|
| scenario manifest / vehicles.csv | Scenario, seed, ID, class, route, numeric departure lane, departure speed and planned departure. Per-controller vehicle export adds actual timestamps, accumulated times and final status. |
| events.csv | Run ID, monotonic event index, simulation time, ID or TLS, reason, old/new phase, requested action, priority target, observed crossing/removal. |
| intervals.csv | Run ID, decision/interval index, start/end, elapsed s, requested action, actual switch count, reward components, terminal. |
| runs.csv | Pair key, controller, class, status, hashes, seed, H, class denominators, raw totals, class means, throughput, residuals and override statistics. |
| pairs.csv and summary.csv | Scenario, seed, metric, units, matched controller values and DQN minus baseline difference. Summary by case/class/metric includes eligible pairs, effect, interval and test details. |

Compute controller differences **within seed**, then summarize within scenario. Report individual points, paired mean difference in physical units, median and a 95% interval by resampling complete seed pairs with a recorded bootstrap seed. With only ten pairs, show all differences and interval limitations. Pre-register a two-sided paired sign test for the primary outcome per scenario, excluding ties from its test denominator and reporting them. Adjust the six primary p-values with Holm. Show insufficient/undefined cells explicitly. Keep seeds with no emergencies in all applicable normal/count summaries. Exclude only undefined emergency means from the corresponding paired metric, with denominators. Count-weighted pooled vehicle summaries answer a different question and must be labelled separately.

Report controller-specific means and sample standard deviations, as well as paired effects. For a cost, report 100 × (baseline − DQN)/baseline, reversing the numerator for a benefit. State the aggregation level and mark zero/missing baseline percentages undefined.

Build figures in Matplotlib from the exported data. Include overall, normal and emergency mean waits, intersection and approach queues, normal throughput, emergency detection-to-clear time, training reward and mean waiting time by episode, and comparisons by demand level and distribution. Use paired points or difference plots by scenario, emergency and normal panels with units and sample sizes, throughput/residual queues and training/validation trajectories. Use consistent axes where units match, colorblind-safe shapes/colors, explicit uncertainty labels, vector PDF/SVG and high-resolution PNG. Record the plotting command, config and hashes of source tables. Produce performance claims only from completed measured runs.

## Phase 07 training execution

The trainer owns one persistent DQN and launches a fresh managed SUMO session for each episode. Learning consumes the Phase 05 request-labelled intervals after the session closes. Validation invokes the same runner greedily with replay and optimizer untouched. The default training schedule permutes each six-cell block from a separate deterministic stream. Validation fixes repetition zero in its own seed range for each cell. The CLI's testing command loads a frozen bundle independently of training.

Each published checkpoint directory contains a portable model, replay arrays in physical ring order, the next-write cursor, exploration and replay RNG states, and the block's numeric histories. The directory rename commits one validation boundary. Resume rebuilds the deterministic schedule and exports from committed history. Standalone model loading retains the fresh-stream semantics documented in Phase 05. See the [training commands and selection criterion](../README.md#train-the-dqn).
