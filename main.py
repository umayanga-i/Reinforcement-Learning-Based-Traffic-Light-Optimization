"""Command line interface for the emergency-aware traffic research project."""
import argparse
import logging
from configparser import Error as ConfigurationError
from pathlib import Path

from traffic_control.config import DEMAND_LEVELS, DISTRIBUTIONS, ROOT, SEED_SPLITS, load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=ROOT / "configs")
    parser.add_argument("--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="check all configuration files")
    commands.add_parser("smoke", help="exercise shared signal safety on the original SUMO network")
    generate = commands.add_parser("generate", help="save or reuse a deterministic traffic scenario")
    generate.add_argument("--demand", choices=DEMAND_LEVELS, required=True)
    generate.add_argument("--distribution", choices=DISTRIBUTIONS, required=True)
    generate.add_argument("--split", choices=SEED_SPLITS, required=True)
    generate.add_argument("--repetition", type=int, default=0, help="zero-based index within the split and cell")
    generate.add_argument("--output", type=Path, default=ROOT / "results" / "scenarios")
    fixed = commands.add_parser("fixed-time", help="run the fixed schedule on a saved scenario bundle")
    fixed.add_argument("--scenario", required=True, type=Path, help="generated scenario directory")
    fixed.add_argument("--output", type=Path, default=ROOT / "results" / "raw", help="run record directory")
    fixed.add_argument("--gui", action=argparse.BooleanOptionalAction, default=None)
    train = commands.add_parser("train", help="train and validate the emergency-aware DQN")
    train.add_argument("--output", type=Path, required=True)
    from traffic_control.evidence import ViewOptions, add_options
    train.add_argument("--gui", action=argparse.BooleanOptionalAction, default=None)
    add_options(train)
    demo = commands.add_parser("demo", help="record a saved scenario in SUMO GUI")
    demo.add_argument("--scenario", type=Path, required=True)
    demo.add_argument("--model", type=Path, help="greedy DQN bundle, omit for fixed-time")
    demo.set_defaults(gui=True)
    add_options(demo)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    test = commands.add_parser("test", help="run frozen greedy inference on one saved scenario")
    test.add_argument("--model", required=True, type=Path)
    test.add_argument("--scenario", required=True, type=Path)
    test.add_argument("--output", type=Path)
    compare = commands.add_parser("compare", help="run or resume sequential paired testing")
    compare.add_argument("--model", required=True, type=Path)
    compare.add_argument("--output", required=True, type=Path)
    compare.add_argument("--runs", type=int, help="testing seeds per scenario")
    analyze = commands.add_parser("analyze", help="summarize a saved paired runs.csv")
    analyze.add_argument("--runs", type=Path, required=True)
    analyze.add_argument("--output", type=Path, required=True)
    analyze.add_argument("--label", required=True, help="dataset description printed on tables and figures")
    plots = commands.add_parser("visualize", help="render figures from analysis and episode CSVs")
    plots.add_argument("--analysis", type=Path, required=True)
    plots.add_argument("--training", type=Path, required=True)
    plots.add_argument("--output", type=Path, required=True)
    plots.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")
    try:
        if args.command == "analyze":
            from traffic_control.analysis import analyze
            analyze(args.runs, args.output, args.label)
            return 0
        if args.command == "visualize":
            from traffic_control.visualization import visualize
            visualize(args.analysis, args.training, args.output, args.pdf)
            return 0
        settings = load_settings(args.configs)
        if args.command == "smoke":
            from traffic_control.simulator import startup_smoke
            startup_smoke(settings.smoke, settings.signal, settings.emergency)
        elif args.command in ("test", "compare"):
            from traffic_control.comparison import evaluate
            scenario = args.scenario if args.command == "test" else None
            output = args.output or ROOT / "results/raw/test" / args.scenario.resolve().name
            path = evaluate(settings, args.model, output.resolve(), getattr(args, "runs", None), scenario)
            logging.info("Completed evaluation: %s", path)
        elif args.command == "demo":
            from traffic_control.episode import run_scenario
            policy = None
            if args.model:
                from traffic_control.dqn import DQN
                agent = DQN.load(args.model, settings)
                policy = lambda state: agent.choose_action(state, 0)
            run_scenario(args.scenario, settings, gui=True, policy=policy, view=ViewOptions.from_args(args))
        elif args.command == "train":
            from traffic_control.training import train_pipeline
            train_pipeline(settings, args.output.resolve(), args.resume, args.device, ViewOptions.from_args(args))
        elif args.command == "fixed-time":
            from traffic_control.baseline_run import run_baseline
            path = run_baseline(args.scenario, settings, args.gui, args.output)
            logging.info("Completed fixed-time run: %s", path)
        elif args.command == "generate":
            from traffic_control.scenario_generator import prepare_scenario
            artifact = prepare_scenario(
                settings.scenario, settings.seeds, args.split, args.demand, args.distribution,
                args.repetition, args.output,
            )
            counts = artifact.metadata["counts"]
            logging.info("Seed %d, %d vehicles (%d emergency). Route file %s",
                         artifact.metadata["seed"], counts["total"], counts["emergency"], artifact.route_file)
        else:
            logging.info("Validated settings from %s", args.configs.resolve())
    except (OSError, ConfigurationError, ValueError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
