"""Evaluate a saved policy using its saved architecture and preprocessing."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'checkpoint', type=Path, help='Experiment directory containing checkpoint.pkl'
    )
    parser.add_argument('--step', type=int, help='Saved online update (default: latest)')
    parser.add_argument('--episodes', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--platform', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--stochastic', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.episodes is not None and args.episodes < 1:
        parser.error('episodes must be positive.')
    from experiments.deepmind.utils import read_checkpoint, make_environment, make_trainer
    from experiments.deepmind.experiment import configure_runtime

    saved = read_checkpoint(args.checkpoint, args.step)
    config = argparse.Namespace(**saved['config'])
    config.platform = args.platform
    if args.seed is None:
        args.seed = config.seed + 1000000 + saved["completed"]
    if args.episodes is None:
        args.episodes = config.eval_episodes
    configure_runtime(config)

    env = make_environment(config)
    try:
        trainer = make_trainer(config, env)
        trainer.model.configure(trainer.config)
        trainer.control.configure(trainer.config)
        if args.step is None:
            trainer.validate_checkpoint(saved['params'])
        return Evaluator(trainer, config, args.stochastic)(
            args.checkpoint / 'reevaluations',
            saved['params'],
            saved['completed'],
            args.episodes,
            args.seed,
        )
    finally:
        if hasattr(env, 'close'):
            env.close()


class Evaluator:
    def __init__(self, trainer, config, stochastic=True):
        import jax

        self.config = config
        self.stochastic = stochastic
        self.mode = trainer.config.latent_mode

        def policy(key, params, history):
            return trainer.apply(key, params, history, deterministic=not stochastic)

        self.policy = jax.jit(policy) if trainer.config.jit else policy

    def __call__(self, path, params, step, episodes, seed):
        import jax
        import jax.random as jr
        import numpy as np
        from experiments.deepmind.utils import make_environment

        config = argparse.Namespace(**vars(self.config))
        config.seed = seed
        env = make_environment(config)
        collect = (
            jax.jit(env.collect_step)
            if env.jax_compatible and not config.debug
            else env.collect_step
        )
        key, reset_key = jr.split(jr.PRNGKey(seed))
        returns = np.zeros(config.N)
        completed = []
        try:
            carry = env.initial_carry(reset_key, config.N)
            while len(completed) < episodes:
                key, policy_key, env_key = jr.split(key, 3)
                result = self.policy(policy_key, params, env.actor_history_data(carry))
                actions = result[0] if self.stochastic else result
                carry, _, rewards, flags = collect(env_key, carry, actions)
                returns += np.asarray(rewards)
                ends = np.asarray(flags) == 0
                completed.extend(returns[ends].tolist())
                returns[ends] = 0
        finally:
            if hasattr(env, 'close'):
                env.close()
        values = np.asarray(completed[:episodes])
        policy = 'stochastic' if self.stochastic else 'mean_action'
        length, repeat = config.episode_length, config.action_repeat
        full, partial = divmod(config.initial_collection + step, (length + repeat - 1) // repeat)
        results = dict(
            checkpoint=f'policies/step={step}.pkl',
            episodes=episodes,
            kernel=config.kernel,
            training_steps=step,
            seed=seed,
            environment_steps=config.N * (full * length + partial * repeat),
            episode_returns=values.tolist(),
            mean_return=float(values.mean()),
            std_return=float(values.std()),
            policy=policy,
            latent_mode=self.mode,
        )
        path.mkdir(parents=True, exist_ok=True)
        output = (
            path / f'evaluation,step={step},seed={seed},policy={policy},episodes={episodes}.json'
        )
        output.write_text(json.dumps(results, indent=2, allow_nan=False))
        print(
            f'Evaluation at {step} updates: {values.mean():.2f} +/- {values.std():.2f}', flush=True
        )
        return results


if __name__ == '__main__':
    main()
