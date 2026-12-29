"""RP-SLAM RAMP interior free energy and causal Gaussian node beliefs."""

import jax
import jax.numpy as jnp
from jax import lax, vmap
from jax.scipy.special import logsumexp
from jax.tree_util import tree_map

from rp_slac.distributions import AllParam
from rp_slac.free_energy.common import ModelFreeEnergy
from rp_slac.recognition.sampling import point_conditioned_sample


class ConstrainedIVFreeEnergy(ModelFreeEnergy):
    use_reward_history = True

    def __init__(self, model, reward_network=None):
        self.model = model
        self.reward_network = reward_network

    def get_posterior(
            self, prior_params, rec_params, observations, actions=None, return_memory=False
        ):
        """Form smoothed and filtered node beliefs for representation learning.

        Returns the reference prior, all incoming messages, smoothed beliefs,
        filtered beliefs and encoder features. Optionally also returns the
        forward hidden states aligned with their destination observations.
        """
        observations = self.model._data(observations)
        actions = self.model._actions(actions, observations)
        factors, features = self.model.get_factors(rec_params, observations, return_features=True)
        result = self.model.get_messages(
            prior_params, factors, actions, return_memory=return_memory
        )
        if return_memory:
            messages, memory = result
        else:
            messages = result
        prior = self.model.prior
        posterior = (prior + messages.sum(axis=0)).dist_param
        # Last branch contains messages from the future. Excluding it makes
        # filtering independent of all later observations and actions.
        causal = tree_map(lambda x: x[:-1], messages)
        filtered = (prior + causal.sum(axis=0)).dist_param
        result = (prior, messages, posterior, filtered, features)
        return (*result, memory) if return_memory else result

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
        """Optimise the node bound and optional causal reward likelihood.

        The reward head uses filtering means in every control sampling mode.
        It never sees the backward messages used to smooth the node beliefs.
        """
        result = self.get_posterior(
            params['prior'],
            params['rpm'],
            observations,
            actions,
            return_memory=self.config.reward_memory,
        )
        prior, messages, posterior, filtered, features = result[:5]
        memory = result[5] if self.config.reward_memory else None
        posterior = lax.cond(em, lax.stop_gradient, lambda q: q, posterior)
        kl_qf, log_Gamma, kl_qp = self.get_loss_terms(prior, messages, posterior)
        batch, times = posterior.params['mean'].shape[:2]
        Z = batch * times
        model_loss = (kl_qf + beta * kl_qp - log_Gamma) / Z
        reward_nll, reward_mse = self.reward_terms(
            params, filtered.params['mean'], actions, rewards, memory=memory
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

    def get_loss_terms(self, prior, messages, posterior):
        """
        Return scalar sums (KL_qf, log_Gamma, KL_qp), as in model_fe.py.

        Parameters
        ----------
        prior:        GaussianNatParam. Fixed node prior with pwm=(N,), p=(N,N).
        messages:     GaussianNatParam. All incoming ratios with pwm=(K,B,T,N), p=(K,B,T,N,N).
        posterior:    GaussianDistParam
                        Node beliefs with mean=(B,T,N), cov=(B,T,N,N). B must be at least two.

        Returns
        -------
        output: tuple (kl_qf, log_Gamma, kl_qp)
            Three scalar arrays ().
            kl_qf and log_Gamma sum over branches, sequences and times.
            kl_qp sums over sequences and times only.
        """
        q = AllParam(posterior).nat_param
        if q.params['pwm'].shape[0] < 2:
            raise ValueError('RAMP learning needs at least two observation sequences.')
        messages_by_time = tree_map(lambda x: jnp.moveaxis(x, 2, 0), messages)
        q_by_time = tree_map(lambda x: jnp.swapaxes(x, 0, 1), q)

        # evaluate pairwise Gaussian products separately at each time node.
        def node_terms(inputs):
            messages, node_q = inputs
            return self._node_loss_terms(prior, messages, node_q)

        terms = jax.vmap(node_terms)((messages_by_time, q_by_time))
        return tuple(term.sum() for term in terms)

    @staticmethod
    def _node_loss_terms(prior, messages, q):
        """
        Evaluate all incoming branches at one time node using unbatched KL APIs.

        The batch indices n and m select sequences, not time nodes.
        Each auxiliary Gaussian q_n+r_jn is used only to evaluate the bound.

        Parameters
        ----------
        prior:     GaussianNatParam. Fixed node prior with pwm=(N,), p=(N,N).
        messages:  GaussianNatParam. Incoming ratios at this time, pwm=(K,B,N), p=(K,B,N,N).
        q:         GaussianNatParam. Node beliefs at this time, pwm=(B,N), p=(B,N,N).

        Returns
        -------
        output: tuple (kl_qf, log_Gamma, kl_qp)
            Three scalar arrays ().
            kl_qf and log_Gamma sum over K branches and B sequences.
            kl_qp sums over B sequences once.
        """
        kl_qp = vmap(lambda qn: qn.kl(prior))(q)
        batch_size = q.params['pwm'].shape[0]

        def factor_terms(ratios):
            kl_qf = vmap(lambda qn, rn: qn.kl(qn + rn))(q, ratios)
            phi_f = vmap(lambda rm: (prior + rm).lognormalizer)(ratios)
            # G[n,m]: query belief n, candidate subtree m, at this time/branch.
            G = vmap(lambda qn: vmap(lambda rm: (qn + rm).lognormalizer)(ratios))(q) - phi_f[None]
            # Phi(q_n) cancels between the diagonal and its row normaliser.
            # +log(B) retains the empirical mixture's 1/B. model_fe.py omits
            # this constant; retaining it makes a zero boundary message neutral.
            log_Gamma = jnp.diag(G) - logsumexp(G, axis=1) + jnp.log(batch_size)
            return kl_qf.sum(), log_Gamma.sum()

        kl_qf, log_Gamma = vmap(factor_terms)(messages)
        return kl_qf.sum(), log_Gamma.sum(), kl_qp.sum()

    def apply(self, prior_params, rec_params, observations, actions=None):
        result = self.get_posterior(prior_params, rec_params, observations, actions)
        return result[2], result[3], result[4]

    def infer(self, params, observations, actions, key=None, mode='mean'):
        """Return causal control inputs without running the backward pass."""
        latents, features, _ = self._infer_causal(
            params, observations, actions, key, mode, return_memory=False
        )
        return latents, features

    def infer_with_memory(self, params, observations, actions, key=None, mode='mean'):
        """Return the forward hidden state from the same path as each latent."""
        return self._infer_causal(params, observations, actions, key, mode, return_memory=True)

    def _infer_causal(
            self,
            params,
            observations,
            actions,
            key,
            mode,
            return_memory,
        ):
        """Encode observations once and scan the forward messages only."""
        observations = self.model._data(observations)
        actions = self.model._actions(actions, observations)
        factors, features = self.model.get_factors(
            params['rpm'], observations, return_features=True
        )
        if mode not in ('mean', 'independent', 'conditioned'):
            raise ValueError(f'Unknown latent mode: {mode}')
        if mode != 'mean' and key is None:
            raise ValueError('Sampling requires a PRNG key.')

        if mode == 'conditioned':
            result = point_conditioned_sample(
                key,
                self.model,
                params['prior'],
                factors,
                actions,
                variance=self.config.conditioning_variance,
                return_memory=return_memory,
            )
            latents, memory = result if return_memory else (result, None)
            return latents, features, memory

        local = factors.sum(axis=0)
        forward = params['prior']['forward']
        if return_memory:
            left, memory = self.model._pass(forward, local, actions=actions, return_memory=True)
        else:
            left = self.model._pass(forward, local, actions=actions)
            memory = None

        causal = tree_map(
            lambda obs, past: jnp.concatenate((obs, past[None]), axis=0),
            factors,
            left,
        )
        filtered = (self.model.prior + causal.sum(axis=0)).dist_param
        latents = filtered.params['mean'] if mode == 'mean' else filtered.sample(key)
        return latents, features, memory

    def sample_causal(self, key, params, observations, actions):
        factors = self.model.get_factors(params['rpm'], observations)
        return point_conditioned_sample(
            key,
            self.model,
            params['prior'],
            factors,
            actions,
            variance=self.config.conditioning_variance,
        )
