"""Plot losses, replay rewards and evaluated returns for saved experiments."""

import argparse
import hashlib
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiments', nargs='+', type=Path)
    parser.add_argument(
        '--output', type=Path,
        help='Override the default plots directory inside the first experiment.',
    )
    args = parser.parse_args(argv)
    import matplotlib.pyplot as plt

    output = args.output
    if output is None:
        output = args.experiments[0] / 'plots'
        if len(args.experiments) > 1:
            paths = [str(path.resolve()) for path in args.experiments]
            digest = hashlib.sha256(json.dumps(paths).encode()).hexdigest()[:12]
            output = output / f'comparison-{digest}'

    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif']})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    names = ('model_losses', 'critic_losses', 'actor_losses', 'alpha_losses', 'average_rewards')
    titles = (
        'Total model loss',
        'Critic loss',
        'Actor loss',
        'Temperature loss',
        'Replay mean reward',
    )
    for path in args.experiments:
        metrics = json.loads((path / 'metrics.json').read_text())
        config = json.loads((path / 'config.json').read_text())
        label = f'{config["kernel"]}, seed={config["seed"]}, {path.name.split(",")[-1]}'
        for ax, name, title in zip(axes.flat, names, titles):
            ax.plot(metrics[name], label=label, linewidth=0.8)
            ax.set(title=title, xlabel='Online update')
            ax.grid(alpha=0.2)
        evaluations = [
            json.loads(file.read_text()) for file in sorted(path.glob('evaluation,*.json'))
        ]
        evaluations = sorted(
            (x for x in evaluations if x['policy'] == 'stochastic'),
            key=lambda x: x['training_steps'],
        )
        if evaluations:
            axes[1, 2].errorbar(
                [x['environment_steps'] for x in evaluations],
                [x['mean_return'] for x in evaluations],
                yerr=[x['std_return'] for x in evaluations],
                marker='o',
                label=label,
            )
    axes[1, 2].set(title='Stochastic evaluation return', xlabel='Environment steps')
    axes[0, 0].legend(fontsize=8)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'training.pdf')
    fig.savefig(output / 'training.png', dpi=180)
    plt.close(fig)
    print(f'Saved plots to {output.resolve()}')


if __name__ == '__main__':
    main()
