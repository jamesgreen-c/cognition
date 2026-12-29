"""Experiment construction and atomic, resumable checkpoints."""

import hashlib
import json
import math
import os
import pickle
import tempfile
from pathlib import Path


CHECKPOINT_VERSION = 3


def run_configuration(args):
    ignored = {
        'num_iter',
        'continue_run',
        'output',
        'checkpoint_interval',
        'platform',
        'debug',
        'no_pbar',
        'eval_episodes',
        'eval_interval',
    }
    # Preserve directory hashes and compatibility of all uncalibrated runs.
    if not getattr(args, 'calculate_loss_ratio', False):
        ignored.update(
            (
                'calculate_loss_ratio',
                'loss_ratio_file',
                'loss_ratio_batches',
                'loss_ratio_reference',
            )
        )
    # Leave existing non-memory experiment hashes and checkpoints compatible.
    if not getattr(args, 'critic_memory', False):
        ignored.add('critic_memory')
    if not getattr(args, 'reward_memory', False):
        ignored.add('reward_memory')
    return {name: value for name, value in vars(args).items() if name not in ignored}


def experiment_name(args):
    config = json.dumps(
        {
            **run_configuration(args),
            "protocol_version": CHECKPOINT_VERSION,
            "initialisation": "paired-v1",
        },
        sort_keys=True,
    ).encode()
    digest = hashlib.sha256(config).hexdigest()[:10]
    return f'{args.domain}_{args.task}/{args.kernel},D={args.D},seed={args.seed},{digest}'


def read_loss_ratio(path, args):
    """Load only a frozen, original-weight SLAC reference for this task."""
    with Path(path).open() as file:
        reference = json.load(file)
    if not isinstance(reference, dict):
        raise ValueError('Invalid loss-ratio reference.')
    if (
        reference.get('kernel') != 'slac'
        or reference.get('reward_weight') != 1.0
        or reference.get('calibration_stage') != 'before_pretraining_updates'
        or reference.get('checkpoint_step') != 0
    ):
        raise ValueError('Expected a checkpoint-0 SLAC loss_ratio.json at reward weight 1.')
    rho = reference.get('rho')
    if not isinstance(rho, (int, float)) or not math.isfinite(rho) or rho <= 0:
        raise ValueError('Reference rho must be finite and positive.')
    for name in ('domain', 'task', 'backend', 'T', 'pixels', 'rgb', 'action_repeat'):
        if reference.get(name) != getattr(args, name):
            raise ValueError(f'Loss-ratio reference differs in {name}.')
    return float(rho)


def make_environment(args):
    if args.backend == 'synthetic':
        from experiments.deepmind.synthetic import LinearControlEnvironment

        return LinearControlEnvironment(args.actor_history, args.episode_length)
    if args.backend == 'mjx':
        from experiments.deepmind.playground import DmControlEnvironment

        return DmControlEnvironment(
            args.domain,
            args.task,
            args.N,
            args.actor_history,
            args.action_repeat,
            args.episode_length,
            args.pixels,
            args.pixels,
            args.rgb,
        )
    from experiments.deepmind.data import DmControlEnvironment

    return DmControlEnvironment(
        args.domain,
        args.task,
        args.N,
        args.actor_history,
        args.action_repeat,
        args.episode_length,
        args.pixels,
        args.pixels,
        args.rgb,
        args.camera_id,
        args.seed,
    )


def make_trainer(args, environment):
    from experiments.deepmind.setup import setup
    from rp_slac.training import RPSLAC

    config, model, control = setup(
        sequence_length=args.T,
        initial_steps=args.initial_collection,
        latent_dim=args.D,
        second_latent_dim=args.D2,
        actor_history=args.actor_history,
        latent_history=args.latent_history,
        latent_mode=args.latent_mode,
        critic_memory=getattr(args, 'critic_memory', False),
        reward_memory=getattr(args, 'reward_memory', False),
        actor_state=args.actor_state,
        action_dim=environment.action_lower.size,
        action_low=environment.action_lower,
        action_high=environment.action_upper,
        model_batch_size=args.model_batch_size,
        sac_batch_size=args.sac_batch_size,
        pixels=args.pixels,
        rgb=args.rgb,
        num_buffers=args.N,
        pretrain_iter=args.pretrain_iter,
        num_iter=args.num_iter,
        capacity=args.capacity,
        gamma=args.gamma,
        seed=args.seed,
        kernel=args.kernel,
        model_lr=args.model_lr,
        sac_lr=args.sac_lr,
        reward_weight=args.reward_weight,
        model_grad_clip=args.model_grad_clip,
        hidden_dims=tuple(args.hidden_dims),
        message_dims=tuple(args.message_dims),
        lstm_hidden=args.lstm_hidden,
        message_network=args.message_network,
        observation_shape=(3,) if args.backend == 'synthetic' else None,
        base_depth=args.base_depth,
        jit=not args.debug,
        conditioning_variance=args.conditioning_variance,
        constant_cov=args.constant_cov,
        decoder_variance=args.decoder_variance,
        policy_scale=1.0 if args.backend == "synthetic" else 2.0,
    )
    return RPSLAC(
        model,
        control,
        environment,
        config,
        calculate_loss_ratio=getattr(args, 'calculate_loss_ratio', False),
        reference_loss_ratio=getattr(args, 'loss_ratio_reference', None),
        loss_ratio_batches=getattr(args, 'loss_ratio_batches', 16),
    )


def save_checkpoint(path, trainer, replay, carry, key, completed, args):
    import jax

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    names = (
        'pretraining_losses',
        'model_losses',
        'critic_losses',
        'actor_losses',
        'alpha_losses',
        'average_rewards',
        'actor_stats',
        'alpha_hist',
        'model_stats',
    )
    checkpoint = {
        'version': CHECKPOINT_VERSION,
        'config': vars(args).copy(),
        'completed': completed,
        'params': jax.device_get(trainer.params),
        'opt_states': jax.device_get(trainer.opt_states),
        'key': jax.device_get(key),
        'replay': replay,
        'carry': jax.device_get(carry),
        'environment': trainer.env.state_dict() if hasattr(trainer.env, 'state_dict') else None,
        'history': {name: getattr(trainer, name, []) for name in names},
    }
    if trainer.loss_ratio is not None:
        checkpoint['loss_ratio'] = dict(trainer.loss_ratio)
        record = {
            **trainer.loss_ratio,
            'checkpoint_step': 0,
            **{
                name: getattr(args, name)
                for name in (
                    'kernel',
                    'seed',
                    'domain',
                    'task',
                    'backend',
                    'T',
                    'pixels',
                    'rgb',
                    'action_repeat',
                )
            },
        }
        ratio_path = path / 'loss_ratio.json'
        if ratio_path.exists():
            if json.loads(ratio_path.read_text()) != record:
                raise ValueError('Existing frozen loss-ratio file differs from checkpoint.')
        elif completed != 0:
            raise FileNotFoundError(f'Missing frozen loss-ratio file: {ratio_path}')
        else:
            # Exclusive creation: never replace an existing calibration.
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode='w', dir=path, delete=False) as file:
                    temporary = Path(file.name)
                    json.dump(record, file, indent=2, allow_nan=False)
                    file.flush()
                    os.fsync(file.fileno())
                os.link(temporary, ratio_path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
    snapshot = path / 'policies' / f'step={completed}.pkl'
    snapshot.parent.mkdir(exist_ok=True)
    groups = ('actor', 'rpm', 'prior') if args.actor_state == 'latent' else ('actor', 'rpm')
    policy = {k: checkpoint[k] for k in ('version', 'config', 'completed')}
    policy['params'] = {k: checkpoint['params'][k] for k in groups}
    if 'loss_ratio' in checkpoint:
        policy['loss_ratio'] = checkpoint['loss_ratio']
    _atomic_save(snapshot, policy)
    _atomic_save(path / 'checkpoint.pkl', checkpoint)
    metrics = {
        name: values for name, values in checkpoint['history'].items() if name != 'actor_stats'
    }
    (path / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    (path / 'config.json').write_text(json.dumps(checkpoint['config'], indent=2))


def _atomic_save(destination, checkpoint):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as file:
            temporary = Path(file.name)
            pickle.dump(checkpoint, file, protocol=pickle.HIGHEST_PROTOCOL)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_checkpoint(path, step=None):
    path = Path(path)
    source = path / 'checkpoint.pkl' if step is None else path / 'policies' / f'step={step}.pkl'
    with source.open('rb') as file:
        checkpoint = pickle.load(file)
    if checkpoint.get('version') != CHECKPOINT_VERSION:
        raise ValueError('Checkpoint schema does not match this project version.')
    if step is not None and checkpoint["completed"] != step:
        raise ValueError("Policy step mismatch.")
    return checkpoint


def load_checkpoint(trainer, path, args):
    from argparse import Namespace
    import jax
    import jax.random as jr

    saved = read_checkpoint(path)
    if run_configuration(Namespace(**saved['config'])) != run_configuration(args):
        raise ValueError('Checkpoint settings differ from this experiment.')
    initial_batch = trainer._get_batch(jr.PRNGKey(0), saved['replay'], 2)
    template, _, trainer.opts = trainer.init(jr.PRNGKey(0), initial_batch)
    shapes = lambda tree: jax.tree_util.tree_map(lambda x: x.shape, tree)
    if shapes(template) != shapes(saved['params']):
        raise ValueError('Checkpoint parameter shapes differ from the reconstructed model.')
    trainer.validate_checkpoint(saved['params'])
    if getattr(args, 'calculate_loss_ratio', False):
        ratio = saved.get('loss_ratio')
        if ratio is None:
            raise ValueError('Checkpoint is missing its frozen loss ratio.')
        weight = ratio.get('reward_weight')
        if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError('Checkpoint reward weight must be finite and positive.')
        ratio_path = Path(path) / 'loss_ratio.json'
        with ratio_path.open() as file:
            record = json.load(file)
        if any(record.get(name) != value for name, value in ratio.items()):
            raise ValueError('Frozen loss-ratio file differs from checkpoint.')
        trainer.loss_ratio = ratio
        trainer.config.reward_weight = weight
    for name, values in saved['history'].items():
        setattr(trainer, name, values)
    if saved['environment'] is not None:
        trainer.env.load_state_dict(saved['environment'])
    return saved
