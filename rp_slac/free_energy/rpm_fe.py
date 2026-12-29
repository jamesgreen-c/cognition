"""RP-SLAM interior free energy with exact Gaussian chain inference."""

from typing import Any

import jax.numpy as jnp
from jax import Array, lax, vmap
from jax.scipy.special import logsumexp

from rp_slac.distributions import AllParam
from rp_slac.free_energy.common import ModelFreeEnergy
from rp_slac.utils.kalman import filter_and_smoother, sample_causal


class ConstrainedIVFreeEnergy(ModelFreeEnergy):
    use_reward_history = True

    def __init__(self, model, reward_network=None):
        self.model = model
        self.reward_network = reward_network

    def get_posterior(self, prior_params, rec_params, observations, actions=None):
        observations = self.model._data(observations)
        actions = self.model._actions(actions, observations)
        factors_nat, features = self.model.get_factors(
            rec_params, observations, return_features=True
        )
        factors = factors_nat.sum(axis=0).dist_param
        prior = self.model.get_prior(prior_params)
        batch, times = factors.params['mean'].shape[:2]
        if prior.action_conditioned:
            prior_chains = vmap(lambda a: prior.to_chain(times, a))(actions)
            posterior, filtered = vmap(lambda f, a: filter_and_smoother(prior, f, a))(
                factors, actions
            )
        else:
            prior_chains = vmap(lambda _: prior.to_chain(times))(jnp.arange(batch))
            posterior, filtered = vmap(lambda f: filter_and_smoother(prior, f))(factors)
        return prior_chains, factors_nat, posterior, filtered, features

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
        prior, factors, posterior, filtered, features = self.get_posterior(
            params['prior'], params['rpm'], observations, actions
        )
        posterior = lax.cond(em, lax.stop_gradient, lambda q: q, posterior)
        kl_qf, log_Gamma, kl_qp = self.get_loss_terms(prior, factors, posterior)
        batch, times = posterior.params['means'].shape[:2]
        Z = batch * times
        model_loss = (kl_qf + beta * kl_qp - log_Gamma) / Z
        reward_nll, reward_mse = self.reward_terms(
            params, filtered.params['mean'], actions, rewards
        )
        loss = model_loss + self.config.reward_weight * reward_nll
        return loss, {
            'posterior': posterior,
            'filter_posterior': filtered,
            'features': features,
            'kl_qp': kl_qp / Z,
            'kl_qf': kl_qf / Z,
            'log_Gamma': log_Gamma / Z,
            'representation_loss': model_loss,
            'reward_nll': reward_nll,
            'reward_mse': reward_mse,
        }

    def get_loss_terms(self, prior_chains, factors_nat, posterior):
        """Sum recognition and prior KL terms and empirical normalisers.

        Chains carry batch/time axes (B,T); factors carry (J,B,T).
        Return scalar sums (kl_qf, log_Gamma, kl_qp).
        """
        kl_qp = vmap(lambda qtk, ptk: qtk.kl(ptk))(posterior, prior_chains)  # B

        prior_chains = prior_chains.all_param
        posterior = posterior.all_param

        kl_qf = vmap(
            lambda fntk: vmap(vmap(lambda qtk, ftk: qtk.kl(qtk + ftk)))(posterior.nat_param, fntk)
        )(factors_nat)  # JxBxT
        log_gammas = vmap(
            lambda fntk: vmap(
                lambda qnk, fnk, pnk: vmap(
                    lambda qk, pk: vmap(
                        lambda fk: (fk + qk).lognormalizer - (fk + pk).lognormalizer
                    )(fnk)
                )(qnk, pnk),
                in_axes=(1, 1, 1),
            )(posterior.nat_param, fntk, prior_chains.nat_param)
        )(factors_nat)  # JxTxBxB

        log_Gamma = vmap(vmap(lambda G: jnp.diag(G) - logsumexp(G, axis=1) + jnp.log(G.shape[1])))(
            log_gammas
        )  # JxTxB
        return kl_qf.sum(), log_Gamma.sum(), kl_qp.sum()

    def apply(self, prior_params, rec_params, observations, actions=None):
        result = self.get_posterior(prior_params, rec_params, observations, actions)
        return result[2], result[3], result[4]

    def sample_causal(self, key, params, observations, actions):
        factors = self.model.get_factors(params['rpm'], observations).sum(axis=0).dist_param
        prior = self.model.get_prior(params['prior'])
        import jax.random as jr

        keys = jr.split(key, factors.params['mean'].shape[0])
        if prior.action_conditioned:
            return vmap(lambda k, f, a: sample_causal(k, prior, f, a))(keys, factors, actions)
        return vmap(lambda k, f: sample_causal(k, prior, f))(keys, factors)
