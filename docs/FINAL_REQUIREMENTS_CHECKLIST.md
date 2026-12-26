# Final requirements checklist

The [validation report](VALIDATION_REPORT.md) records commands and measured outcomes. Paths below are relative to `traffic_control/` for modules and `tests/` for tests. “Smoke” denotes bounded functional execution. The [original brief](ORIGINAL_REQUIREMENTS.md) and [traceability](REQUIREMENTS_TRACEABILITY.md) define scope.

| # | Audit item | Evidence and status |
|---|---|---|
| 1 | Network geometry | Verified all three original blobs, pinned network digest and live 20-link topology in signal_plan.py. |
| 2 | Routes and lanes | Verified 12 edge pairs and numeric movement-compatible lanes in test_scenario_generation.py. Six live cases in test_scenario_sumo.py. |
| 3 | Emergency probability | Verified 0.005 default, configurable endpoints and independent class draws. Smoke deliberately uses 0.35. |
| 4 | Determinism | Verified independent seeded streams, identical XML/JSON on regeneration, route reuse and corruption rejection. |
| 5 | TraCI classification | Verified getTypeID and passenger permissions, route-based movement and distance in emergency_priority.py and live cases. |
| 6 | Expanded dimensions | Verified 153 float32 inputs and four linear outputs in test_observation_reward.py and test_dqn.py. |
| 7 | Neural EV features | Verified Q-value response, live inference and upstream features in 19/28 final smoke replay states. |
| 8 | Reward and scales | Verified incremental class penalties, queue exposure, discount and no refund. Independently reconciled episode totals. |
| 9 | Replay and targets | Verified FIFO wrap, sampling, warmup, hard synchronization, elapsed discount and terminal mask in test_dqn.py and test_training_pipeline.py. |
| 10 | Attribution | Verified actual request, priority target, green and forced prefix separately in test_managed_sumo.py and exported intervals. |
| 11 | Save and reload | Verified Keras, Adam, target, version and digest checks. Greedy reload and checkpoint resume exercised. |
| 12 | Green bounds | Verified minimum, repeated holds and forced maximum rollover during priority. |
| 13 | Clearance | Verified full yellow, all-red, rear overhang extension and occupied timeout. |
| 14 | Conflicts | Verified reversed foe masks, startup mismatch rejection and all 12 ordered transfers. Applies to the supplied simulation. |
| 15 | Multiple emergencies | Verified deterministic ordering, latching, compatible cohorts, shared deadline and conflicting turns. |
| 16 | EV clearance | Verified intended outgoing edge, internal movement, exceptional exits and horizon censoring. |
| 17 | Ordinary service | Verified demand-age and consecutive-batch reservations. A green opportunity cannot guarantee physical discharge. |
| 18 | Shared priority and safety | Inspected episode.py and signal_safety.py. Both paths use one manager and verified signal writes. Exercised live. |
| 19 | Baseline independence | Verified fixed_time.py consumes schedule and delivered ticks. Standalone execution needs no learned model. |
| 20 | Split isolation | Verified split ranges, shuffled visits, validation reuse and copied-model overlap rejection. |
| 21 | Paired inputs | Six smoke pairs matched hashes, timing and seed. Default 60-pair scheduling tested with a stub. Research runs pending. |
| 22 | Class metrics | Verified shared metrics.py, separate denominators and observed totals across training and paired outputs. |
| 23 | Missing EVs | Verified numeric counts, blank estimates without exposure, no false zero clearance and plot handling. |
| 24 | Unfinished trips | Verified scheduled minus arrived, pending insertion delay and observed wait through horizon. |
| 25 | CSV exports | Verified per-run and consolidated rows, time units, interval joins, retries and cache tamper detection. |
| 26 | Statistics | Synthetic fixtures cover means, sample SD, paired bootstrap, t intervals, missingness, percentage signs and sign tests. Reviewed Holm adjustment. Reconciled smoke differences. Full estimates pending. |
| 27 | Figures | Verified eleven PNG/PDF pairs and offline regeneration from exported tables. |
| 28 | Dependencies | Verified all direct pins and 52 installed packages in existing Linux environment. |
| 29 | Portability | Linux verified including alternate working directory and clean source clone. Windows paths reviewed only. GUI and GPU untested. |
| 30 | CLI | Exercised help, validate, smoke, generate, fixed-time, train, resume, test, compare, analyze and visualize headlessly. |

## Remaining acceptance gates

- [ ] Calibrate on training inputs and record a research configuration and source freeze.
- [ ] Complete full training and validation selection. Archive model, history, exposure and diagnostics.
- [ ] Execute and reconcile all 60 independent research pairs, 120 controller simulations.
- [ ] Regenerate full summaries and figures, validate estimates against immutable raw data and report limitations.
- [ ] Exercise native Windows CPU before claiming runtime portability. Record GUI and GPU coverage separately.
