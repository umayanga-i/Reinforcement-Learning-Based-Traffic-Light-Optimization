# Execution guide

Follow [installation](../README.md#install) for Python 3.11 and SUMO 1.28.0. Run from the repository root. Activate the environment with `source .venv/bin/activate` in Bash or `.\.venv\Scripts\Activate.ps1` in PowerShell. Alternatively replace `python` with `.venv/bin/python` or `.\.venv\Scripts\python.exe`. Use a short writable checkout path on Windows. All supplied paths are relative to your shell. Default assets and INIs resolve relative to the code.

## Preflight

```sh
python --version
sumo --version
python main.py --help
python main.py validate
python main.py --configs configs/smoke_training validate
python main.py smoke
python -m pytest -q -ra tests
```

TraCI needs local TCP sockets. A port of None indicates that port allocation failed. Check localhost permissions and SUMO discovery. The tests include optional historical H5 probes that skip if the nested reference is absent. Check the skip report for missing SUMO. The original route snapshot is used only for startup and as the scenario generator's template.

## Bounded smoke workflow

Use a fresh run name in place of `phase10` throughout when that output already exists. Stop if any command fails. Keep global options before the subcommand. The tiny profile uses 20 s of demand plus 100 s clearance, 6/9/12 trips, emergency probability 0.35, two 16-unit layers, batch and warmup 4, capacity 128, three updates per episode and target synchronization every two updates.

```sh
python main.py --configs configs/smoke_training generate --demand low --distribution symmetric --split testing --output results/scenarios/phase10
```

Set the scenario variable to the directory containing the printed route file. On Bash use

```bash
BUNDLE=$(echo results/scenarios/phase10/testing/low-symmetric/200000-*)
```

On PowerShell use

```powershell
$BUNDLE = (Get-Item results/scenarios/phase10/testing/low-symmetric/200000-*).FullName
```

With exactly one matching input, continue in either shell.

```sh
python main.py --configs configs/smoke_training fixed-time --scenario "$BUNDLE" --no-gui --output results/raw/phase10-fixed
python main.py --configs configs/smoke_training train --device cpu --output results/training/phase10
python main.py --configs configs/smoke_training test --model results/training/phase10/best --scenario "$BUNDLE" --output results/raw/phase10-single
python main.py --configs configs/smoke_training compare --model results/training/phase10/best --runs 1 --output results/raw/phase10
python main.py analyze --runs results/raw/phase10/runs.csv --output results/summaries/phase10 --label "Phase 10 smoke"
python main.py visualize --analysis results/summaries/phase10 --training results/training/phase10/episodes.csv --output results/graphs/phase10 --pdf
```

The fixed-time JSON and greedy single-run directory are independent checks. The paired runner owns its own six inputs. Verify the low-symmetric route digest matches across these three outputs. Expect six training and twelve validation rows, two checkpoints, best/final bundles, twelve paired controller rows, four analysis CSVs and eleven PNG/PDF pairs. Inspect `status.json` in each training or evaluation directory. The last two commands work offline.

For interactive inspection replace `--no-gui` with `--gui`. For the other modes set `gui = true` in the corresponding smoke, training or testing INI in a separate configuration directory. Validation follows testing GUI settings. Restore headless settings for research. For GPU training select `--device gpu` after checking device visibility. Use the same device on resume.

## Research execution after settings freeze

These commands are deliberately separate from smoke validation. Follow the [protocol](EXPERIMENT_PROTOCOL.md) and review each gate before proceeding. The prior local `full-01` directory has no checkpoint and uses older settings. Keep it for provenance. Use a fresh output for observation v2.

```sh
python main.py --configs configs validate
python main.py --configs configs train --device cpu --output results/training/full-v2
```

Confirm 120 training rows, 60 validation rows, completed status, finite losses and selection of the best validation checkpoint. Then run

```sh
python main.py --configs configs compare --model results/training/full-v2/best --runs 10 --output results/raw/full-v2
```

Verify 60 distinct complete pairs and 120 unique controller runs. After validating the raw data, run

```sh
python main.py analyze --runs results/raw/full-v2/runs.csv --output results/summaries/full-v2 --label "Held-out evaluation"
python main.py visualize --analysis results/summaries/full-v2 --training results/training/full-v2/episodes.csv --output results/graphs/full-v2 --pdf
```

## Recovery

- For an interrupted v2 run use `python main.py --configs configs train --device cpu --output results/training/full-v2 --resume`. The latest published validation boundary provides optimizer, target, replay, RNG states and history. Before the first boundary, resume repeats from episode one.
- Repeat the identical comparison command to verify and reuse completed records. Inspect partial status and `failures.jsonl`. A hard kill can leave a lock. Confirm the recorded PID has exited before removing a stale lock.
- Use new directories for changed settings or weights. Preserve failed outputs. A v1 compatibility error requires a v2 training run for current evaluation. Avoid editing model metadata or combining CSVs across runs.
