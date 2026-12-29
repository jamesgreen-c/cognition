"""Structured SVAE negative ELBO using the Gaussian parameter KL API."""

import jax.numpy as jnp
import jax.random as jr
from jax import vmap

from rp_slac.free_energy.rpm_fe import ConstrainedIVFreeEnergy


class FreeEnergy(ConstrainedIVFreeEnergy):
    parameter_groups = ('prior', 'rpm', 'gen')
    use_reward_history = False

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
        if em:
            raise ValueError('SVAE recognition training requires em=False.')
        if key is None:
            raise ValueError('Supply a latent trajectory sampling key.')

        observations = self.model._data(observations)
        prior, factors, posterior, filtered, features = self.get_posterior(
            params['prior'], params['rpm'], observations, actions
        )

        latents = posterior.sample(key)
        gen_factors = self.model.get_gen_factors(params['gen'], latents)
        batch, times = latents.shape[:2]

        log_likelihood = sum(
            vmap(vmap(lambda f, x: f.dist_param.log_prob(x)))(
                likelihood, obs.reshape(batch, times, -1)
            ).sum()
            for likelihood, obs in zip(gen_factors, observations)
        )
        kl_qp = vmap(lambda q, p: q.kl(p))(posterior, prior).sum()

        Z = batch * times
        model_loss = (beta * kl_qp - log_likelihood) / Z
        reward_nll, reward_mse = self.reward_terms(params, latents, actions, rewards)

        return model_loss + self.config.reward_weight * reward_nll, {
            'posterior': posterior,
            'filter_posterior': filtered,
            'features': features,
            'kl_qp': kl_qp / Z,
            'kl_qf': jnp.asarray(0.0),
            'log_Gamma': jnp.asarray(0.0),
            'log_likelihood': log_likelihood / Z,
            'representation_loss': model_loss,
            'reward_nll': reward_nll,
            'reward_mse': reward_mse,
        }
