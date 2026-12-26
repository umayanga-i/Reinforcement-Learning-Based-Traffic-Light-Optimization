# Phase 10 validation report

**26 December 2026 · Linux CPU · bounded verification passed.** The research study remains open. The last verified phase on entry was Phase 09, offline analysis of smoke results. The existing `results/training/full-01/status.json` says partial. Six episode folders exist, with no validation checkpoint, selected model or final model. No full research matrix was found or launched.

## Scope and environment

Reviewed the original brief, ledger, plan, architecture, historical audit, traceability, CLI, Python package, profiles, test suite, supplied XML and relevant run artifacts. The outer HEAD was `96eeb41` with a modified README and untracked implementation. The prior ignore file hid docs. The nested reference at `ae185bb` had local cache and model 3 changes and was left intact. Documentation is now visible to Git. The working tree must be committed to make an ordinary remote clone reproduce this version.

Ubuntu 26.04.1 LTS x86_64, CPython 3.12.16, TensorFlow 2.16.1, Keras 3.3.3, NumPy 1.26.4, h5py 3.11.0, SUMO/TraCI/sumolib 1.25.0, SciPy 1.14.1, Matplotlib 3.9.2 and pytest 8.3.4. Matched all nine direct pins against installed distribution metadata. `UV_CACHE_DIR=/tmp/traffic-uv uv pip check --python .venv` reported all 52 installed packages compatible. Used the existing environment throughout.

Compared all three files with `git -C reference show ae185bb:intersection/<file>` via `cmp` and calculated `sha256sum intersection/*`. All matched byte for byte.

| File | SHA-256 |
|---|---|
| environment.net.xml | `5bea84bff0fc693bce6de329d42b5778100464ca5a9a85a847015a21243a75f4` |
| episode_routes.rou.xml | `01ff706ce9c6778cee7fb6e4ceb183e7fbe03c7a9593697e1f220d901506f9c1` |
| sumo_config.sumocfg | `6676438cd878dc59bb3f3140c37816a2680d72230738d0b36b939871e1649bce` |

## Findings and changes

1. The earlier smoke checkpoint contained **zero of 29** replay states with any nonzero value in columns 84–143. Priority normally suppresses ordinary decisions within 150 m. Observation v2 separates policy visibility (750 m by default) from that unchanged service boundary. V1 checkpoints fail the compatibility check. In the new final smoke replay, 19 of 28 states contained emergency information. This measures availability to learning, not learned behavior.
2. Training duplicated metric aggregation, recorded zero wait for pending trips and returned emergency zeros in empty classes. Training now uses the same collector as evaluation. The standalone baseline also preserves missing emergency totals. Training plots omit empty classes from pooled totals. Tests include blank emergency exposure and incomplete journeys.
3. A valid XML digest did not detect a sidecar change to a vehicle's class or departure. Loading now checks route attributes and class counts. Copied model bundles now carry their original split ranges. Paired evaluation rejects missing provenance and overlapping seeds.
4. An initial clean rerun matched every CSV. A recursive byte comparison flagged JSON checksum key order in the twelve controller completion files. Parsed values matched. Sorted checksum entries now make fresh outputs stable. Resume also checks the cached summary against its run CSV before consolidation.

## Executed checks

| Command or procedure | Observed outcome |
|---|---|
| `.venv/bin/python main.py smoke` | First attempt failed because the sandbox blocked local port allocation. Retry with loopback access succeeded, API 22, 20 links, 3 transitions, 70 s, seed 1433957340. |
| `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -q -ra tests` | Before changes 109 passed in 47.82 s. Intermediate suite 112 passed in 48.03 s. Final **113 passed, 0 failed, 0 skipped** in 45.84 s. Sixteen Matplotlib/pyparsing and protobuf deprecation warnings. Includes both optional legacy H5 probes and live headless SUMO. |
| `TF_CPP_MIN_LOG_LEVEL=3 .venv/bin/python -m pytest -q tests/test_comparison.py --disable-warnings` | Four passed in 1.44 s after the completion-record fix. The 120-run scheduling test uses mocked episodes. |
| [CLI sequence](EXECUTION_GUIDE.md#bounded-smoke-workflow) with `.venv/bin/python` | Help and both config validations passed. Generated seed 200000 with six trips including three emergencies. Fixed-time, training, best-model reload, single greedy test, six paired runs per controller, analysis and PNG/PDF generation exited successfully. TensorFlow emitted retracing warnings. |
| Temporary Git checkout and resume | Exported nonignored tracked and untracked source into a temporary Git repository, committed that snapshot there and cloned it without reference or prior results. Used the same interpreter. Copied only training configuration and checkpoint 3 to resume. Episode and loss CSVs and selection JSON matched uninterrupted training byte for byte. |
| Repeatability after sorting | Compared one fresh workspace evaluation against another from a clean temporary clone using the independently republished best bundle. `diff -qr` found no differences across either evaluation tree. `cmp` matched the original smoke runs CSV. Repeating the original compare command reused records and preserved that CSV. |

## Measured smoke artifacts

All paths are local under `results/`. Artifact counts below refer to the primary smoke workflow, excluding repeatability runs.

- `training/phase10/` has six training rows (123–128), twelve greedy validation rows (100000–100005 twice), 23 scheduled training emergencies, 18 loss rows and two checkpoints. The earliest best score was at episode 3. Final online weights changed from `f922b253…` to `5915fc94…`. Recomputed all 18 episode rewards from class wait totals and the default queue term.
- `raw/phase10/` has six route files and twelve unique runs at 120 s each, seeds 200000–200005. The selected online weight digest is `e2640df241b7376ad8031ba6f2f799d03e6fdf7b22226b6831a9bbfd2d8e5dfb`. The SHA-256 of `runs.csv` is `7605549a4968a7a28d3bf4b3d5b258225df038247858b149d4ffd167e82820ca`.
- Independently checked route, network, manifest and configuration hashes against the files. Compared every controller run row to the consolidated CSV, class counts and waits to vehicle records, and decision interval starts/actions to the 120 signal rows per controller. The standalone fixed-time metrics and greedy vehicle CSV matched the corresponding low-symmetric pair.
- `summaries/phase10/` contains 312 pairs-table rows, 624 controller summary rows, 312 comparison rows and six primary tests. Recomputed all 312 DQN minus fixed-time differences directly from raw runs. Verified eleven PNGs at approximately 320 DPI with Pillow and eleven corresponding PDF signatures in `graphs/phase10/`.

| Smoke controller | Scheduled | Emergencies scheduled / inserted / cleared | Arrived | Unfinished | Teleported |
|---|---:|---:|---:|---:|---:|
| Fixed-time | 54 | 19 / 19 / 19 | 1 | 53 | 0 |
| Greedy DQN | 54 | 19 / 19 / 19 | 6 | 48 | 0 |

The horizon ends soon after vehicles cross the junction. An exit differs from a completed journey. With one pair per scenario, elevated emergency probability and heavy censoring, these counts support accounting checks only. No between-seed precision, convergence or controller advantage is established.

## Open verification

Windows, GUI and GPU execution, a new dependency installation, calibration at research demand, full 120-episode training and the 60 held-out research pairs remain unexecuted in this audit. The [checklist](FINAL_REQUIREMENTS_CHECKLIST.md) distinguishes code coverage from research evidence. Follow the [protocol](EXPERIMENT_PROTOCOL.md) before the [remaining commands](EXECUTION_GUIDE.md#research-execution-after-settings-freeze).


## Gallery release check · 2026-12-26

The earlier phase records above remain historical. The current pinned Python 3.11.18 / TensorFlow 2.16.1 / Keras 3.3.3 / SUMO 1.28.0 environment passed **117 tests, no skips or failures, 14 dependency warnings in 47.03 s** with GPU hidden for the suite. The command and media checks are in the [published validation record](../project_evidence/gallery/data/validation.json). An actual CUDA matrix check and six-episode GPU smoke run with 18 optimizer updates also succeeded. The independent full GPU run remains active.

A new test verifies that application screenshots wait for SUMO's repaint and flush the final requested tick. Replaying the 12 visual demonstrations preserved all exported controller measurements and all MP4 bytes. The curated gallery is a functional demonstration, separate from the still-pending held-out controller comparison. `python3 scripts/check_repository.py` checks upload eligibility, Markdown links, manifest hashes and large files before publishing.
