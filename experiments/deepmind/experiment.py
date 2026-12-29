"""Train cognition with one inference kernel. Run as a module from the root."""

import argparse
import math
import os
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--kernel', choices=('rpssm', 'ramp', 'ramp-lstm', 'svae', 'slac'), default='ramp'
    )
    parser.add_argument(
        '--backend', choices=('dm-control', 'mjx', 'synthetic'), default='dm-control'
    )
    parser.add_argument('--domain', default='cheetah')
    parser.add_argument('--task', default='run')
    parser.add_argument('--initial-collection', type=int)
    parser.add_argument('--action-repeat', type=int)
    parser.add_argument('--episode-length', type=int, default=1000)
    parser.add_argument('--actor-history', type=int, default=8)
    parser.add_argument('--actor-state', choices=('observation', 'latent'), default='observation')
    parser.add_argument('--latent-history', type=int)
    parser.add_argument(
        '--critic-memory',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Append forward RAMP-LSTM hidden state to critic inputs only.',
    )
    parser.add_argument(
        '--reward-memory',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Append forward RAMP-LSTM hidden states to reward prediction inputs.',
    )
    parser.add_argument('--latent-mode', choices=('mean', 'independent', 'conditioned', 'sample'))
    parser.add_argument('--conditioning-variance', type=float, default=0.05)
    parser.add_argument('--N', type=int, default=1)
    parser.add_argument('--D', type=int, default=32)
    parser.add_argument('--D2', type=int, default=256)
    parser.add_argument('--T', type=int, default=8)
    parser.add_argument('--pixels', type=int, default=64)
    parser.add_argument('--rgb', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--camera-id', type=int, default=0)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--pretrain-iter', type=int, default=50000)
    parser.add_argument('--num-iter', type=int)
    parser.add_argument('--decoder-variance', type=float)
    parser.add_argument('--eval-episodes', type=int, default=10)
    parser.add_argument('--model-batch-size', type=int, default=32)
    parser.add_argument('--sac-batch-size', type=int, default=256)
    parser.add_argument('--capacity', type=int, default=100000)
    parser.add_argument('--model-lr', type=float)
    parser.add_argument(
        '--model-grad-clip',
        type=float,
        help='Optional common model gradient norm limit (default: disabled)',
    )
    parser.add_argument('--sac-lr', type=float, default=3e-4)
    parser.add_argument('--reward-weight', type=float)
    parser.add_argument(
        '--calculate-loss-ratio',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Measure and freeze encoder gradient ratio before pretraining updates.',
    )
    parser.add_argument(
        '--loss-ratio-file',
        type=Path,
        help='SLAC loss_ratio.json reference; enables calibration for variants.',
    )
    parser.add_argument('--loss-ratio-batches', type=int, default=16)
    parser.add_argument('--constant-cov', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--hidden-dims', type=int, nargs='+', default=[256, 256])
    parser.add_argument('--message-dims', type=int, nargs='+', default=[256, 256, 256, 256])
    parser.add_argument(
        '--message-network',
        choices=('tanh', 'mlp', 'residual'),
        help='Defaults to residual for RAMP/RAMP-LSTM.',
    )
    parser.add_argument('--lstm-hidden', type=int, default=256)
    parser.add_argument('--base-depth', type=int, default=32)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--continue', dest='continue_run', action='store_true')
    parser.add_argument('--checkpoint-interval', type=int, default=10000)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--no-pbar', action='store_true')
    parser.add_argument('--platform', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args(argv)
    if args.critic_memory and args.kernel != 'ramp-lstm':
        parser.error('--critic-memory requires --kernel ramp-lstm.')
    if args.reward_memory and args.kernel != 'ramp-lstm':
        parser.error('--reward-memory requires --kernel ramp-lstm.')
    if args.message_network is None:
        args.message_network = 'residual' if args.kernel in ('ramp', 'ramp-lstm') else 'tanh'
    if args.latent_mode == 'conditioned' and not 0 < args.conditioning_variance < 1:
        parser.error('conditioning-variance must lie strictly between zero and one.')
    task = (args.domain, args.task)
    repeat, variance, budget = {
        ('cheetah', 'run'): (4, 0.1, 2000000),
        ('walker', 'walk'): (2, 0.4, 1000000),
        ('ball_in_cup', 'catch'): (4, 0.04, 500000),
        ('finger', 'spin'): (1, 0.1, 500000),
    }.get(task, (4, 0.1, 1000000))
    if args.action_repeat is None:
        args.action_repeat = repeat
    if args.backend == 'synthetic':
        args.action_repeat = 1
    if args.decoder_variance is None:
        args.decoder_variance = variance
    if (
        min(args.action_repeat, args.episode_length, args.N, args.eval_episodes) < 1
        or args.decoder_variance <= 0
    ):
        parser.error('Invalid episode, evaluation or decoder settings.')
    decisions = (args.episode_length + args.action_repeat - 1) // args.action_repeat
    if args.initial_collection is None:
        args.initial_collection = 10 * decisions
    if args.num_iter is None:
        args.num_iter = max(0, budget // (args.action_repeat * args.N) - args.initial_collection)
    args.output = str(args.output.resolve())
    if args.model_grad_clip is not None and args.model_grad_clip <= 0:
        parser.error('model-grad-clip must be positive.')
    if args.checkpoint_interval < 0:
        parser.error('checkpoint-interval cannot be negative.')
    args.loss_ratio_reference = None
    if args.loss_ratio_file is not None:
        if args.kernel == 'slac':
            parser.error('SLAC is the reference; do not supply a loss-ratio file to SLAC.')
        from experiments.deepmind.utils import read_loss_ratio

        args.loss_ratio_file = str(args.loss_ratio_file.resolve())
        try:
            args.loss_ratio_reference = read_loss_ratio(args.loss_ratio_file, args)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        args.calculate_loss_ratio = True
    if args.calculate_loss_ratio:
        if args.pretrain_iter < 1 or args.loss_ratio_batches < 1:
            parser.error('Loss-ratio calibration requires positive pretraining and batch counts.')
        if args.reward_weight is None:
            args.reward_weight = 1.0
        if not math.isfinite(args.reward_weight) or args.reward_weight <= 0:
            parser.error('Loss-ratio calibration requires a positive reward weight.')
        if (
            args.kernel == 'slac' or args.loss_ratio_reference is not None
        ) and args.reward_weight != 1.0:
            parser.error('Use reward weight 1 for SLAC reference or calibrated variants.')
    if args.reward_memory and (
        args.reward_weight is None
        or not math.isfinite(args.reward_weight)
        or args.reward_weight <= 0
    ):
        parser.error('--reward-memory requires positive --reward-weight or loss-ratio calibration.')
    return args


def configure_runtime(args):
    # Select the platform before importing JAX or any project model modules.
    os.environ['JAX_PLATFORMS'] = args.platform
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    os.environ.setdefault('MUJOCO_GL', 'egl')


def main(argv=None):
    args = parse_args(argv)
    configure_runtime(args)
    from experiments.deepmind.utils import (
        experiment_name,
        make_environment,
        make_trainer,
        save_checkpoint,
        load_checkpoint,
    )

    path = Path(args.output) / experiment_name(args)
    if (path / 'checkpoint.pkl').exists() and not args.continue_run:
        raise FileExistsError(f'Experiment exists at {path}; use --continue to extend it.')
    if args.continue_run and not (path / 'checkpoint.pkl').is_file():
        raise FileNotFoundError(
            f'No resumable checkpoint at {path}. Check the original flags and output root.'
        )
    if not args.continue_run and (
        any(path.glob('evaluation,*.json'))
        or any((path / 'policies').glob('step=*.pkl'))
        or (path / 'metrics.json').exists()
    ):
        raise FileExistsError(
            f'Historical results already exist at {path}. Choose a fresh --output.'
        )
    print(f'Executing: {path.name}', flush=True)
    env = make_environment(args)
    trainer = make_trainer(args, env)

    from experiments.deepmind.evaluate import Evaluator

    evaluate = Evaluator(trainer, args)

    def checkpoint_callback(trainer, replay, carry, key, completed):
        interval = args.checkpoint_interval
        if (
            completed == final_step
            or (interval and completed % interval == 0)
            or (completed == 0 and trainer.calculate_loss_ratio)
        ):
            save_checkpoint(path, trainer, replay, carry, key, completed, args)
            evaluate(
                path, trainer.params, completed, args.eval_episodes, args.seed + 1000000 + completed
            )

    final_step = args.num_iter
    trainer.logger = checkpoint_callback
    try:
        if args.continue_run:
            saved = load_checkpoint(trainer, path, args)
            final_step = saved['completed'] + args.num_iter
            print(
                f"Resuming from {saved['completed']:,} to {final_step:,} online updates.",
                flush=True,
            )
            _, replay, carry, key = trainer.train_continue(
                saved['replay'],
                saved['carry'],
                saved['params'],
                trainer.opts,
                saved['completed'],
                saved['opt_states'],
                saved['key'],
                not args.no_pbar,
            )
        else:
            _, replay, carry, key = trainer.fit(use_pbar=not args.no_pbar)
    finally:
        if hasattr(env, 'close'):
            env.close()
    print(f'Saved results to: {path}', flush=True)
    return path


if __name__ == '__main__':
    main()
