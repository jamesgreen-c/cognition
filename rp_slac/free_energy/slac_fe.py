"""Original nonlinear SLAC ELBO, expressed with Gaussian NatParam KLs."""

import jax.numpy as jnp
import jax.random as jr
from jax import vmap

from rp_slac.free_energy.common import ModelFreeEnergy


class FreeEnergy(ModelFreeEnergy):
    parameter_groups = ('prior', 'rpm', 'gen')

    def __init__(self, model, reward_network=None):
        self.model = model
        self.reward_network = reward_network

    def reward_loss_multiplier(self, actions):
        return actions.shape[1]

    def loss(
            self,
            params,
            observations,
            actions=None,
            beta=1.0,
            em=False,
            rewards=None,
            discounts=None,
            key=None,
        ):
        if key is None or em:
            raise ValueError('SLAC requires a sampling key and em=False.')
        samples, stats, p1, q1, features = self.model.draw(
            key, params['prior'], params['rpm'], observations, actions
        )

        # q2=p2 by construction. Its conditional KL is exactly zero.
        kl_qp = vmap(vmap(lambda q, p: q.kl(p)))(q1, p1).sum()
        gen = self.model.get_gen_factors(params['gen'], samples)[0]
        batch, times = samples.shape[:2]
        obs = self.model._data(observations).reshape(batch, times, -1)
        log_likelihood = vmap(vmap(lambda f, x: f.dist_param.log_prob(x)))(gen, obs).sum()
        reward_nll, reward_mse = self.reward_terms(params, samples, actions, rewards)

        # Original SLAC sums over time and pixels and averages over sequences.
        model_loss = (beta * kl_qp - log_likelihood) / batch
        loss = (
            model_loss
            + self.config.reward_weight * self.reward_loss_multiplier(actions) * reward_nll
        )

        return loss, {
            'filter_posterior': stats,
            'features': features,
            'kl_qp': kl_qp / batch,
            'kl_qf': jnp.asarray(0.0),
            'log_Gamma': jnp.asarray(0.0),
            'log_likelihood': log_likelihood / batch,
            'representation_loss': model_loss,
            'reward_nll': reward_nll,
            'reward_mse': reward_mse,
        }

    def infer(self, params, observations, actions, key=None, mode='sample'):
        if mode != 'sample':
            raise ValueError(
                'Original SLAC uses sequential trajectory samples; select latent_mode=sample.'
            )
        if key is None:
            raise ValueError('Original SLAC inference requires a PRNG key.')

        samples, _, _, _, features = self.model.draw(
            key, params['prior'], params['rpm'], observations, actions
        )
        return samples, features

    def apply(self, prior_params, rec_params, observations, actions=None):
        result = self.model.draw(
            jr.PRNGKey(0), prior_params, rec_params, observations, actions, deterministic=True
        )
        return result[1], result[1], result[4]
