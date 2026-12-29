"""Compare stochastic Cheetah evaluations with the authors' ten trials."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

from experiments.deepmind.utils import run_configuration


def comparison_settings(config):
    """Separate architecture and training changes from seed-specific bookkeeping."""
    settings = run_configuration(argparse.Namespace(**config))
    settings.pop('seed', None)
    # Calibration may use different reference files per training seed.
    settings.pop('loss_ratio_file', None)
    settings['uses_reference'] = settings.pop('loss_ratio_reference', None) is not None
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Root containing cheetah_run/')
    args = parser.parse_args()
    with Path(__file__).with_name('cheetah_reference.csv').open() as f:
        reference = {int(r['environment_steps']): r for r in csv.DictReader(f)}
    runs = defaultdict(dict)
    settings = {}
    for folder in sorted((args.directory / 'cheetah_run').glob('*/config.json')):
        config = json.loads(folder.read_text())
        if config['backend'] != 'dm-control':
            continue
        for file in folder.parent.glob('evaluation,*.json'):
            data = json.loads(file.read_text())
            step = data['environment_steps']
            if data['policy'] != 'stochastic' or step not in reference:
                continue
            kernel = config['kernel']
            current = comparison_settings(config)
            previous = settings.setdefault(kernel, current)
            if previous != current:
                changed = sorted(k for k in previous.keys() | current.keys()
                                 if previous.get(k) != current.get(k))
                raise ValueError(
                    f"Cannot pool {kernel} runs with different settings ({', '.join(changed)}). "
                    "Use a separate output root for each configuration."
                )
            key = (kernel, step)
            if config['seed'] in runs[key]:
                raise ValueError(
                    f'Duplicate evaluation for {key}, seed {config["seed"]}. Use a clean output root.'
                )
            runs[key][config['seed']] = data['mean_return']
    if not runs:
        parser.error('No stochastic evaluations at matching steps in completed checkpoints.')
    with (args.directory / 'comparison.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                'kernel',
                'environment_steps',
                'seeds',
                'mean',
                'sd',
                'reference_mean',
                'reference_sd',
                'difference',
            ]
        )
        for (kernel, step), results in sorted(runs.items()):
            v = list(results.values())
            ref = float(reference[step]['mean'])
            writer.writerow(
                [
                    kernel,
                    step,
                    len(v),
                    mean(v),
                    stdev(v) if len(v) > 1 else '',
                    ref,
                    reference[step]['sd'],
                    mean(v) - ref,
                ]
            )
            if step % 500000 == 0 or step == max(s for k, s in runs if k == kernel):
                print(
                    f'{kernel} at {step:,}: {mean(v):.2f} ({len(v)} seeds), published SLAC {ref:.2f}, difference {mean(v) - ref:+.2f}'
                )


if __name__ == '__main__':
    main()
