"""Construct each inference kernel around the same SLAC actor and critic."""

import flax.linen as nn
import jax.numpy as jnp
import jax.random as jr

from rp_slac.actor import Actor, ActorNetwork
from rp_slac.critic import Critic, CriticNetwork
from rp_slac.config import Config
from rp_slac.distributions import LGStationaryParam
from rp_slac.free_energy import rpm_fe, ramp_fe, svae_fe, slac_fe
from rp_slac.free_energy.control_fe import ControlFreeEnergy
from rp_slac.recognition import networks, distmaps
from rp_slac.recognition.rpm import GaussianRecognition, RPSSM
from rp_slac.recognition.ramp import RAMPSSM
from rp_slac.recognition.ramp_lstm import RAMPLSTM, LSTMGaussianRecognition
from rp_slac.recognition.svae import SVAE
from rp_slac.recognition.slac import SLACSSM
from rp_slac.recognition.generation import GaussianDecoder, VectorDecoder


KERNELS = ('rpssm', 'ramp', 'ramp-lstm', 'svae', 'slac')


def setup(
        sequence_length=8,
        initial_steps=2500,
        latent_dim=32,
        actor_history=8,
        action_dim=1,
        action_low=None,
        action_high=None,
        model_batch_size=32,
        sac_batch_size=256,
        pixels=64,
        num_buffers=1,
        pretrain_iter=50000,
        num_iter=497500,
        capacity=100000,
        gamma=0.99,
        seed=1234,
        kernel='ramp',
        rgb=True,
        latent_history=None,
        latent_mode=None,
        actor_state='observation',
        model_lr=None,
        sac_lr=3e-4,
        reward_weight=None,
        hidden_dims=(256, 256),
        message_dims=(256, 256, 256, 256),
        lstm_hidden=256,
        message_network=None,
        second_latent_dim=256,
        observation_shape=None,
        base_depth=32,
        jit=True,
        conditioning_variance=0.05,
        constant_cov=True,
        decoder_variance=0.1,
        policy_scale=2.0,
        model_grad_clip=None,
        critic_memory=False,
        reward_memory=False,
    ):
    if model_grad_clip is not None and model_grad_clip <= 0:
        raise ValueError('model_grad_clip must be positive.')
    kernel = kernel.lower().replace('_', '-')
    if kernel == 'ramplstm':
        kernel = 'ramp-lstm'
    if kernel not in KERNELS:
        raise ValueError(f'Unknown kernel {kernel}; choose from {KERNELS}.')
    if critic_memory and kernel != 'ramp-lstm':
        raise ValueError('critic_memory is only available for ramp-lstm.')
    if reward_memory and kernel != 'ramp-lstm':
        raise ValueError('reward_memory is only available for ramp-lstm.')
    if message_network is None:
        message_network = 'residual' if kernel in ('ramp', 'ramp-lstm') else 'tanh'
    if kernel in ('rpssm', 'ramp', 'ramp-lstm') and model_batch_size * num_buffers < 2:
        raise ValueError('RPM learning requires at least two replay sequences per update.')
    baseline = kernel in ('svae', 'slac')
    if latent_history is None:
        latent_history = 1 if kernel == 'slac' else 4
    if latent_mode is None:
        latent_mode = 'sample' if kernel == 'slac' else 'mean'
    if kernel == 'slac' and latent_mode != 'sample':
        raise ValueError('Original SLAC uses latent_mode=sample.')
    if kernel != 'slac' and latent_mode == 'sample':
        raise ValueError('Use mean, independent or conditioned for Gaussian inference kernels.')
    if reward_weight is None:
        reward_weight = 1.0 if baseline else 0.0
    if model_lr is None:
        model_lr = 1e-4 if kernel == 'slac' else 1e-3 if kernel == 'svae' else 5e-5
    config = Config(
        sequence_length=sequence_length,
        initial_steps=initial_steps,
        model_batch_size=model_batch_size,
        sac_batch_size=sac_batch_size,
        num_buffers=num_buffers,
        num_pretrain=pretrain_iter,
        num_iter=num_iter,
        capacity=capacity,
        actor_history=actor_history,
        latent_history=latent_history,
        latent_mode=latent_mode,
        actor_state=actor_state,
        gamma=gamma,
        seed=seed,
        critic_memory=critic_memory,
        reward_memory=reward_memory,
        reward_weight=reward_weight,
        jit=jit,
        conditioning_variance=conditioning_variance,
        stabilise_A='scale' if kernel in ('rpssm', 'svae') else None,
    )
    if actor_state == 'latent' and latent_history > actor_history:
        raise ValueError('Latent policies require actor_history >= latent_history.')
    for optimizer in (config.prior, config.recognition, config.generation):
        optimizer.lr = model_lr
    for optimizer in (config.actor, config.critic, config.alpha):
        optimizer.lr = sac_lr

    for opt in (config.prior, config.recognition, config.generation):
        opt.max_grad_norm = model_grad_clip
    config.actor.max_grad_norm = config.critic.max_grad_norm = None
    glorot = nn.initializers.glorot_uniform()
    shape = observation_shape or (pixels, pixels, 3 if rgb else 1)
    image = len(shape) == 3
    if image:
        compressor = networks.SLACCompressor(base_depth)
        decoder_network = networks.ImageDecoder(tuple(shape), base_depth)
    else:
        compressor = None
        decoder_network = VectorDecoder(int(jnp.prod(jnp.asarray(shape))), tuple(hidden_dims))

    recognition = GaussianRecognition(
        compressor=compressor,
        network=networks.LeakyMLP(hidden_dims),
        dist_map=distmaps.MeanStdDiag(latent_dim)
        if kernel == 'slac'
        else distmaps.MVNCholeskySoftplus(latent_dim),
        **({'kernel_init': glorot} if kernel == 'slac' else {}),
        constant_cov=False if kernel == 'slac' else constant_cov,
    )
    if kernel == 'svae':
        # Preserve RP-SLAM's decoder and learned, data-independent covariance.
        obs_dim = int(jnp.prod(jnp.asarray(shape)))
        decoder = GaussianRecognition(
            network=networks.MLP(tuple(hidden_dims) + (hidden_dims[-1],), glorot=True),
            dist_map=distmaps.MVNDiagVector(obs_dim)
            if image
            else distmaps.MVNCholeskySoftplus(obs_dim),
            constant_cov=True,
        )
    else:
        decoder = GaussianDecoder(decoder_network, std=decoder_variance**0.5)
    reward_network = None
    if reward_weight > 0:
        reward_network = GaussianRecognition(
            kernel_init=glorot,
            network=networks.LeakyMLP(hidden_dims),
            dist_map=distmaps.MeanStdDiag(1),
        )

    if kernel in ('rpssm', 'svae'):
        prior = LGStationaryParam(
            stationary=True,
            action_conditioned=True,
            A=0.9 * jnp.eye(latent_dim),
            B=0.05 * jr.normal(jr.PRNGKey(seed), (latent_dim, action_dim)),
        )
        if kernel == 'rpssm':
            model = RPSSM(prior, (recognition,))
            model_fe = rpm_fe.ConstrainedIVFreeEnergy(model, reward_network)
        else:
            model = SVAE(prior, (recognition,), (decoder,))
            model_fe = svae_fe.FreeEnergy(model, reward_network)
    elif kernel in ('ramp', 'ramp-lstm'):
        if message_network == 'residual':
            message_mlp = networks.ResidualMLP(message_dims)
        elif message_network == 'mlp':
            message_mlp = networks.MLP(message_dims, glorot=True)
        elif message_network == 'tanh':
            message_mlp = networks.TanhMLP(message_dims)
        else:
            raise ValueError('Choose tanh, mlp or residual message networks.')
        if kernel == 'ramp':
            message = GaussianRecognition(
                message_mlp, distmaps.MVNCholeskySoftplus(latent_dim), constant_cov=constant_cov
            )
            model = RAMPSSM(latent_dim, (recognition,), message, action_conditioned=True)
        else:
            message = LSTMGaussianRecognition(
                network=nn.LSTMCell(features=lstm_hidden),
                post_network=message_mlp,
                dist_map=distmaps.MVNCholeskySoftplus(latent_dim),
                constant_cov=constant_cov,
            )
            model = RAMPLSTM(latent_dim, (recognition,), message, action_conditioned=True)
        model_fe = ramp_fe.ConstrainedIVFreeEnergy(model, reward_network)
    else:
        model = SLACSSM(
            (latent_dim, second_latent_dim),
            (recognition,),
            (decoder,),
            action_dim,
            tuple(hidden_dims),
        )
        model_fe = slac_fe.FreeEnergy(model, reward_network)

    lower = -jnp.ones(action_dim) if action_low is None else jnp.asarray(action_low)
    upper = jnp.ones(action_dim) if action_high is None else jnp.asarray(action_high)
    policy = Actor(
        ActorNetwork(
            networks.MLP(hidden_dims, glorot=True),
            distmaps.SLACMVNDiag(action_dim, scale=policy_scale),
            kernel_init=glorot,
        ),
        lower,
        upper,
    )
    critic = Critic(CriticNetwork(networks.MLP(hidden_dims, glorot=True), kernel_init=glorot))
    control = ControlFreeEnergy(policy, critic, model)
    return config, model_fe, control
