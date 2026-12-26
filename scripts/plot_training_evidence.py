"""Render the completed CPU training history from the published CSV exports."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
GALLERY = ROOT / 'project_evidence/gallery'


def main() -> None:
    with (GALLERY / 'data/training-episodes.csv').open() as stream:
        all_rows = list(csv.DictReader(stream))
    with (GALLERY / 'data/training-loss.csv').open() as stream:
        losses = list(csv.DictReader(stream))
    training = [row for row in all_rows if row['split'] == 'training']
    validation = {}
    for row in all_rows:
        if row['split'] == 'validation':
            validation.setdefault(int(row['episode']), []).append(float(row['reward']) / float(row['horizon_s']))
    selection = json.loads((GALLERY / 'data/model-selection.json').read_text())
    selected = int(selection['best'].split('-')[-1])
    episodes = [int(row['episode']) for row in training]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout='constrained')
    axes[0, 0].plot(episodes, [float(row['reward']) for row in training], color='#007f80', linewidth=1)
    axes[0, 0].set(title='Training reward', ylabel='Undiscounted reward', xlabel='Training episode')
    waits = [float(row['overall_mean_wait_s_per_inserted']) for row in training]
    axes[0, 1].plot(episodes, waits, color='#455a9c', linewidth=1)
    axes[0, 1].set(title='Observed inbound stopped time', ylabel='Seconds / inserted vehicle', xlabel='Training episode')
    axes[1, 0].plot([int(row['update']) for row in losses], [float(row['batch_mse']) for row in losses], color='#a94d38', linewidth=.8)
    axes[1, 0].set(title='Replay training loss', ylabel='Minibatch mean squared error', xlabel='Optimizer update')
    boundaries = sorted(validation)
    scores = [sum(validation[n]) / len(validation[n]) for n in boundaries]
    axes[1, 1].plot(boundaries, scores, 'o-', color='#007f80', markersize=4)
    axes[1, 1].axvline(selected, color='#a94d38', linestyle='--', label=f'Selected episode {selected}')
    axes[1, 1].set(title='Greedy validation across six scenarios', ylabel='Mean reward / simulated second', xlabel='Completed training episode')
    axes[1, 1].legend(frameon=False)
    for ax in axes.flat:
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'Completed CPU training: {len(training)} episodes, {len(losses):,} updates', fontsize=16)
    fig.supxlabel('Training and validation observations; scenarios vary. Held-out controller comparison remains pending.', fontsize=9)
    output = GALLERY / 'figures/training-history.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    main()
