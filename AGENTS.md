# Implementation requirements

This project studies single-intersection, emergency-aware deep Q-learning in SUMO. Start with [PROGRESS.md](PROGRESS.md) for the active phase, the [repository audit](docs/REPOSITORY_ANALYSIS.md) for observed facts, the [architecture](docs/ARCHITECTURE.md) for proposed contracts, and the [implementation plan](docs/IMPLEMENTATION_PLAN.md) for acceptance evidence. Deliver the requested phase only.

## Code and simulation

- Preserve the supplied network geometry and use SUMO/TraCI and TensorFlow/Keras deep Q-learning with four discrete signal requests. Keep the observed action order and verify controlled links, program, state strings and conflicts against the network. Preserve legacy artifacts and local changes in the nested reference checkout.
- Training, greedy evaluation and fixed-time evaluation share scenario input, runner, vehicle classification, measurements, signal safety and emergency arbitration. Controllers return requests. Only the safety manager writes signal commands. Priority requests follow the same minimum/maximum green, yellow and all-red clearance rules as ordinary requests.
- Put physical quantities and units in names and exported headers. Keep paths independent of current working directory. Parse and validate settings once at entry. Keep pure calculations separate from TraCI I/O. Use readable Python functions, descriptive names, type annotations for public interfaces, and the smallest change that fulfills the phase.
- Make demand, approach weights, emergency probability (default 0.005), timings, feature scales, reward weights and learning settings configurable. Map each emergency's intended route movement to a verified group. Record overrides, actual service and exceptional exits.
- Version observation, reward, action order and model serialization together. Validate them when loading. Handle the final decision interval and distinguish mandatory service from a policy decision. Use a neural network and replay for learned action values.

## Reproducible research

- Generate deterministic run inputs from explicit seeds, including numeric departure lanes and speeds. Record effective settings, input/weight hashes, software versions and seeds. Isolate generated routes, SUMO processes and outputs by run. Close connections on failure. Mark partial runs and make retries idempotent.
- Train across all six demand/distribution cells. Keep training, validation and evaluation seeds disjoint. Pair fixed-time and frozen DQN on each of six scenarios × ten held-out seeds, with identical route files, SUMO seeds, preemption and clearance settings.
- Report normal and emergency metrics separately with units, exposure, denominators, missing values and censored counts. Give an emergency stopped second a greater reward penalty than a normal stopped second. Keep per-seed pairing in analysis and generate figures from exported CSVs.
- Test pure logic with deterministic unit tests and signal/vehicle behavior with headless SUMO integration tests. Record the command, environment, measured outcome and outstanding blockers. Label skipped or unexecuted checks explicitly.
- Update [traceability](docs/REQUIREMENTS_TRACEABILITY.md) and the progress ledger as acceptance evidence becomes available. Distinguish historical artifacts, static analysis, runtime observations and proposed settings. A design entry alone cannot mark implementation complete.
