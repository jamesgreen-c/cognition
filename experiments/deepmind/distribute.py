"""Deploy kernel/seed/task sweeps with one worker per selected device."""

import argparse
import itertools
import json
import os
import queue
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--kernels',
        nargs='+',
        choices=('rpssm', 'ramp', 'ramp-lstm', 'svae', 'slac'),
        default=['rpssm', 'ramp', 'ramp-lstm', 'svae'],
    )
    parser.add_argument('--tasks', nargs='+', default=['cheetah:run'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[1234, 1235, 1236])
    parser.add_argument('--gpus', nargs='+', default=['0'])
    parser.add_argument('--workers', type=int)
    parser.add_argument('--platform', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument(
        '--backend', choices=('dm-control', 'mjx', 'synthetic'), default='dm-control'
    )
    parser.add_argument('--D', type=int, default=32)
    parser.add_argument('--D2', type=int, default=256)
    parser.add_argument('--N', type=int, default=1)
    parser.add_argument('--T', type=int, default=8)
    parser.add_argument('--actor-history', type=int, default=8)
    parser.add_argument('--actor-state', choices=('observation', 'latent'), default='observation')
    parser.add_argument('--latent-history', type=int)
    parser.add_argument(
        '--critic-memory',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Enable forward LSTM memory for RAMP-LSTM jobs only.',
    )
    parser.add_argument(
        '--reward-memory',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Enable forward RAMP-LSTM memory for reward prediction in RAMP-LSTM jobs only.',
    )
    parser.add_argument('--latent-mode', choices=('mean', 'independent', 'conditioned', 'sample'))
    parser.add_argument('--conditioning-variance', type=float, default=0.05)
    parser.add_argument('--initial-collection', type=int)
    parser.add_argument('--pretrain-iter', type=int, default=50000)
    parser.add_argument('--num-iter', type=int)
    parser.add_argument('--decoder-variance', type=float)
    parser.add_argument('--checkpoint-interval', type=int, default=10000)
    parser.add_argument('--eval-episodes', type=int, default=10)
    parser.add_argument('--model-batch-size', type=int, default=32)
    parser.add_argument('--sac-batch-size', type=int, default=256)
    parser.add_argument('--capacity', type=int, default=100000)
    parser.add_argument('--action-repeat', type=int)
    parser.add_argument('--episode-length', type=int, default=1000)
    parser.add_argument('--pixels', type=int, default=64)
    parser.add_argument('--rgb', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--model-lr', type=float)
    parser.add_argument(
        '--model-grad-clip',
        type=float,
        help='Optional common model gradient norm limit (default: disabled)',
    )
    parser.add_argument('--sac-lr', type=float, default=3e-4)
    parser.add_argument('--reward-weight', type=float)
    parser.add_argument(
        '--calculate-loss-ratio', action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument('--loss-ratio-file', type=Path)
    parser.add_argument('--loss-ratio-batches', type=int, default=16)
    parser.add_argument('--constant-cov', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        '--message-network',
        choices=('tanh', 'mlp', 'residual'),
        help='Defaults to residual for RAMP/RAMP-LSTM.',
    )
    parser.add_argument('--hidden-dims', type=int, nargs='+', default=[256, 256])
    parser.add_argument('--message-dims', type=int, nargs='+', default=[256, 256, 256, 256])
    parser.add_argument('--lstm-hidden', type=int, default=256)
    parser.add_argument('--base-depth', type=int, default=32)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--continue', dest='continue_run', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.critic_memory and 'ramp-lstm' not in args.kernels:
        parser.error('--critic-memory requires ramp-lstm among the kernels.')
    if args.reward_memory and 'ramp-lstm' not in args.kernels:
        parser.error('--reward-memory requires ramp-lstm among the kernels.')
    if args.reward_memory and not (args.calculate_loss_ratio or args.loss_ratio_file is not None):
        if args.reward_weight is None or not (0 < args.reward_weight < float('inf')):
            parser.error(
                '--reward-memory requires positive --reward-weight or loss-ratio calibration.'
            )
    if args.workers is not None and args.workers < 1:
        parser.error('workers must be positive.')
    if any(len(task.split(':')) != 2 for task in args.tasks):
        parser.error('Specify tasks as domain:task, such as cheetah:run.')
    if args.workers is None:
        args.workers = len(args.gpus) if args.platform == 'cuda' else 1
    if args.loss_ratio_file is not None:
        args.loss_ratio_file = args.loss_ratio_file.resolve()
        if 'slac' in args.kernels:
            parser.error('Run SLAC separately to calculate the reference ratio.')
    if args.loss_ratio_batches < 1:
        parser.error('loss-ratio-batches must be positive.')
    return args


def commands(args):
    root = Path(__file__).resolve().parents[2]
    options = (
        'checkpoint_interval',
        'eval_episodes',
        'decoder_variance',
        'backend',
        'platform',
        'D',
        'D2',
        'N',
        'T',
        'actor_history',
        'actor_state',
        'latent_history',
        'latent_mode',
        'conditioning_variance',
        'initial_collection',
        'pretrain_iter',
        'num_iter',
        'model_batch_size',
        'sac_batch_size',
        'capacity',
        'action_repeat',
        'episode_length',
        'pixels',
        'model_lr',
        'model_grad_clip',
        'sac_lr',
        'reward_weight',
        'message_network',
        'lstm_hidden',
        'base_depth',
        'loss_ratio_file',
        'loss_ratio_batches',
    )
    jobs = []
    for kernel, task, seed in itertools.product(args.kernels, args.tasks, args.seeds):
        domain, task_name = task.split(':')
        command = [
            sys.executable,
            '-u',
            '-m',
            'experiments.deepmind.experiment',
            '--kernel',
            kernel,
            '--domain',
            domain,
            '--task',
            task_name,
            '--seed',
            str(seed),
            '--output',
            str(args.output.resolve()),
        ]
        if args.workers > 1:
            command.append("--no-pbar")
        for name in options:
            value = getattr(args, name)
            if name == 'message_network' and value is None:
                value = 'residual' if kernel in ('ramp', 'ramp-lstm') else 'tanh'
            if value is not None:
                command.extend(('--' + name.replace('_', '-'), str(value)))
        for name in ('hidden_dims', 'message_dims'):
            command.append('--' + name.replace('_', '-'))
            command.extend(map(str, getattr(args, name)))
        command.append('--rgb' if args.rgb else '--no-rgb')
        command.append('--constant-cov' if args.constant_cov else '--no-constant-cov')
        if args.critic_memory and kernel == 'ramp-lstm':
            command.append('--critic-memory')
        if args.reward_memory and kernel == 'ramp-lstm':
            command.append('--reward-memory')
        if args.calculate_loss_ratio:
            command.append('--calculate-loss-ratio')
        if args.continue_run:
            command.append('--continue')
        if args.debug:
            command.append('--debug')
        jobs.append((f'{domain}_{task_name},{kernel},seed={seed}', command))
    return root, jobs


def main(argv=None):
    args = parse_args(argv)
    root, jobs = commands(args)
    if args.dry_run:
        for name, command in jobs:
            print(shlex.join(command))
        return
    log_dir = args.output.resolve() / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / 'sweep.json').write_text(json.dumps(jobs, indent=2))
    pending = queue.Queue()
    for job in jobs:
        pending.put(job)
    workers = args.workers

    def worker(index):
        failures = []
        env = os.environ.copy()
        if args.platform == 'cuda':
            env['CUDA_VISIBLE_DEVICES'] = args.gpus[index % len(args.gpus)]
        while True:
            try:
                name, command = pending.get_nowait()
            except queue.Empty:
                return failures

            print(f'Starting {name}', flush=True)
            if workers == 1:
                result = subprocess.run(command, cwd=root, env=env)
            else:
                with (log_dir / f'{name}.log').open('w') as log:
                    result = subprocess.run(
                        command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT
                    )

            if result.returncode:
                failures.append(name)
            print(f'Finished {name}: exit {result.returncode}', flush=True)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(worker, range(workers)))
    failures = [name for result in results for name in result]
    if failures:
        raise RuntimeError(f'Failed experiments: {failures}. See {log_dir}.')


if __name__ == '__main__':
    main()
