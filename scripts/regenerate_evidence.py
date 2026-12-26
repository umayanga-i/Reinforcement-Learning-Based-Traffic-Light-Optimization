"""Capture clear, bounded SUMO demonstrations with the same routes for both controllers."""
import argparse
from dataclasses import asdict, replace
import hashlib
import logging
import os
from pathlib import Path
import sys

os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic_control.config import SCENARIO_CELLS, load_settings
from traffic_control.dqn import DQN
from traffic_control.episode import run_scenario
from traffic_control.evidence import ViewOptions
from traffic_control.metrics import collect
from traffic_control.scenario_generator import prepare_scenario
from traffic_control.training import write_csv, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/evidence/clear-views')
    parser.add_argument('--evidence', type=Path, default=ROOT / 'project_evidence')
    parser.add_argument('--window-screenshots', action='store_true')
    args = parser.parse_args()
    os.environ.pop('SUMO_HOME', None)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    settings = load_settings()
    # A bounded demonstration profile, separate from research demand and estimates.
    settings = replace(settings, scenario=replace(settings.scenario, demand_seconds=90,
                       clearance_seconds=150, low=36, moderate=54, high=72,
                       emergency_probability=0.12))
    agent = DQN.load(args.model.resolve(), settings)
    options = ViewOptions(args.evidence.resolve(), 0, 28, 20, 100,
                          frozenset('intersection,movement,queue,approach,detected,yellow,all_red,grant,entered_junction,cleared,resumed,multiple'.split(',')),
                          frozenset(), True, 30.0, args.window_screenshots)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'configuration.json', {
        'purpose': 'visual demonstration; excluded from research comparisons',
        'settings': asdict(settings), 'model': str(args.model.resolve()),
        'model_sha256': hashlib.sha256((args.model / 'online.keras').read_bytes()).hexdigest(),
        'view_half_extent_metres': options.half_extent_metres,
    })
    summaries = []
    for demand, distribution in SCENARIO_CELLS:
        scenario = prepare_scenario(settings.scenario, settings.seeds, 'validation', demand,
                                    distribution, 0, output / 'inputs')
        for controller in ('fixed-time', 'greedy-dqn'):
            logging.info('Capturing %s %s %s', controller, demand, distribution)
            policy = None if controller == 'fixed-time' else lambda state: agent.choose_action(state, 0)
            result = run_scenario(scenario.directory, settings, policy=policy, gui=True, view=options,
                                  purpose='clear-view-demonstration')
            metrics, vehicles = collect(scenario.metadata, result)
            records = output / f'{demand}-{distribution}' / controller
            records.mkdir(parents=True, exist_ok=True)
            write_csv(records / 'vehicles.csv', vehicles, list(vehicles[0]))
            write_json(records / 'events.json', result.events)
            write_json(records / 'summary.json', metrics)
            summaries.append(dict(scenario=f'{demand}-{distribution}', controller=controller,
                                  seed=scenario.metadata['seed'], route_sha256=scenario.metadata['route_sha256'],
                                  **metrics))
            write_csv(output / 'runs.csv', summaries, list(summaries[0]))
    write_json(output / 'status.json', {'status': 'complete', 'demonstrations': len(summaries)})
    logging.info('Saved %d demonstration runs to %s', len(summaries), output)


if __name__ == '__main__':
    main()
