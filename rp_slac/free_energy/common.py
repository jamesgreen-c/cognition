"""Shared model initialisation and optional reward likelihood."""

import jax.numpy as jnp
import jax.random as jr
from jax import vmap
from rp_slac.utils.window import causal_windows


class ModelFreeEnergy:
    parameter_groups = ('prior', 'rpm')
    use_reward_history = False

    def configure(self, config):
        self.config = config
        self.batch_size = config.model_batch_size
        self.reward_history = config.latent_history if self.use_reward_history else 1
        self.reward_memory_dim = 0
        if config.reward_memory:
            from rp_slac.recognition.ramp_lstm import RAMPLSTM

            if not isinstance(self.model, RAMPLSTM) or self.reward_network is None:
                raise ValueError('reward_memory requires RAMP-LSTM and a reward network.')
            self.reward_memory_dim = self.model.message_network.network.features

    def init(self, key, data, config):
        self.configure(config)
        model_key, reward_key = jr.split(key)

        # A dedicated key keeps observation weights paired across model families.
        encoder_key = jr.fold_in(model_key, 0x454E43)
        params = self.model.init(
            model_key, data[0], config, actions=data[1], encoder_key=encoder_key
        )

        if self.reward_network is not None:
            state_dim = self.model.latent_dim * self.reward_history + self.reward_memory_dim
            size = 2 * state_dim + data[1].shape[-1]
            params['prior']['reward'] = self.reward_network.init(reward_key, jnp.zeros(size))

        opts = {'prior': config.prior.build(), 'rpm': config.recognition.build()}
        if 'gen' in self.parameter_groups:
            opts['gen'] = config.generation.build()

        states = {name: opt.init(params[name]) for name, opt in opts.items()}
        return params, states, opts

    def reward_loss_multiplier(self, actions):
        """Convert mean transition reward NLL to this model’s reduction."""
        return 1

    def reward_terms(self, params, latents, actions, rewards, memory=None):
        zero = jnp.asarray(0.0)
        if self.reward_network is None or self.config.reward_weight == 0:
            return zero, zero
        if rewards is None or rewards.shape != actions.shape[:2]:
            raise ValueError('Supply one reward per transition.')

        latents = causal_windows(latents, self.reward_history)
        if self.reward_memory_dim:
            if memory is None or memory.shape != (*latents.shape[:2], self.reward_memory_dim):
                raise ValueError('Expected aligned forward LSTM memory for reward prediction.')
            # Keep reward gradients into the message network, unlike the SAC readout.
            latents = jnp.concatenate((latents, memory), axis=-1)
        inputs = jnp.concatenate((latents[:, :-1], actions, latents[:, 1:]), axis=-1)
        predictions = vmap(vmap(lambda x: self.reward_network.apply(params['prior']['reward'], x)))(
            inputs
        ).dist_param

        log_prob = vmap(vmap(lambda p, y: p.log_prob(y)))(predictions, rewards[..., None])
        residual = rewards - predictions.params['mean'][..., 0]
        return -log_prob.mean(), jnp.square(residual).mean()

    def infer(self, params, observations, actions, key=None, mode='mean'):
        """Return causal latent inputs and shared observation features."""
        _, filtered, features = self.apply(params['prior'], params['rpm'], observations, actions)
        if mode == 'mean':
            return filtered.params['mean'], features
        if key is None:
            raise ValueError('Sampling requires a PRNG key.')
        if mode == 'independent':
            return filtered.sample(key), features
        if mode == 'conditioned':
            return self.sample_causal(key, params, observations, actions), features
        raise ValueError(f'Unknown latent mode: {mode}')
