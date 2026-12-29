import optax

import jax
import jax.random as jr
import jax.numpy as jnp
import numpy as np

from tqdm import tqdm
from typing import Callable

from jax import Array, vmap
from jax.random import PRNGKey
from jax.tree_util import tree_map, tree_leaves

from rp_slac.environment import JAXEnvironment, MuJoCoSimulationEnvironment
from rp_slac.replay import ReplayBuffer
from rp_slac.utils.window import causal_windows
from rp_slac.free_energy.common import ModelFreeEnergy
from rp_slac.free_energy.control_fe import ControlFreeEnergy

from rp_slac.config import Config
from rp_slac.distributions import AllParams
from rp_slac.utils.math import scale_sv, clip_sv


EPS = 1e-3


def _all_finite(tree):
    leaves = tree_leaves(tree)
    if leaves:
        return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in leaves]))
    return jnp.asarray(True)


def _finite_gradients(grads):
    return _all_finite(grads) & jnp.isfinite(optax.global_norm(grads))


class RPSLAC:
    params: AllParams
    opt_states: list[optax.OptState]
    opts: list[optax.GradientTransformation]
    itr: int

    def __init__(
            self,
            model: ModelFreeEnergy,
            control: ControlFreeEnergy,
            environment: JAXEnvironment | MuJoCoSimulationEnvironment,
            config: Config,
            logger: Callable = lambda *x: {},
            calculate_loss_ratio: bool = False,
            reference_loss_ratio: float | None = None,
            loss_ratio_batches: int = 16,
        ):

        self.model = model
        self.control = control
        self.env = environment
        self.config = config
        self.logger = logger
        self.itr = 0

        self.calculate_loss_ratio = calculate_loss_ratio or reference_loss_ratio is not None
        self.reference_loss_ratio = reference_loss_ratio
        self.loss_ratio_batches = loss_ratio_batches
        self.loss_ratio = None

        if self.calculate_loss_ratio:
            if not np.isfinite(config.reward_weight) or config.reward_weight <= 0:
                raise ValueError("Loss-ratio calibration requires a positive reward weight.")
            if loss_ratio_batches < 1 or config.num_pretrain < 1:
                raise ValueError(
                    "Loss-ratio calibration requires pretraining and positive batch count."
                )
            if reference_loss_ratio is not None and (
                not np.isfinite(reference_loss_ratio) or reference_loss_ratio <= 0
            ):
                raise ValueError("Reference loss ratio must be finite and positive.")

        assert self.config.actor_state in ("observation", "latent")

        if (
            self.config.actor_state == "observation"
            and self.config.actor_history != self.env.actor_history
        ):
            raise ValueError(
                "config.actor_history must match environment.actor_history "
                f"({self.config.actor_history} != {self.env.actor_history})."
            )
        if self.config.initial_steps < 1:
            raise ValueError("initial_steps must be positive.")
        if self.config.initial_steps < self.config.sequence_length:
            raise ValueError("initial_steps must be at least sequence_length.")
        if self.config.initial_steps > self.config.capacity:
            raise ValueError("initial_steps cannot exceed replay capacity.")

    def pretrain_step(self, key, itr, params, opt_states, data):

        # run model update
        model_params, model_opt_states, model_loss, model_aux = self._update_model(
            key, itr, params, opt_states, data
        )
        new_params = {**params, **model_params}
        new_opt_states = {**opt_states, **model_opt_states}

        # construct aux
        aux = {}
        aux["model"] = self._model_statistics(model_aux)
        aux["finite"] = model_aux['grad_finite'] & _all_finite(
            (model_loss, model_params, model_opt_states)
        )

        return new_params, new_opt_states, model_loss, aux

    def train_step(
            self,
            key: PRNGKey,
            itr: int,
            params: AllParams,
            opt_states: dict[optax.OptState],
            data: tuple[Array],
        ) -> tuple[dict, dict[optax.OptState], dict[float]]:
        model_key, actor_key, critic_key, sampling_key = jr.split(key, 4)

        # calculate all updates from the previous step parameters
        model_data = self._model_batch(data)
        model_params, model_opt_states, model_loss, model_aux = self._update_model(
            model_key, itr, params, opt_states, model_data
        )

        # Control receives causal representations; model smoothing is used only
        # inside the representation objective.
        if self.config.critic_memory:
            latents, features, memory = self.model.infer_with_memory(
                params, data[0], data[1], sampling_key, self.config.latent_mode
            )
        else:
            latents, features = self.model.infer(
                params, data[0], data[1], sampling_key, self.config.latent_mode
            )
            memory = None
        latents = causal_windows(latents, self.config.latent_history)

        # update SAC
        critic_params, critic_opt_state, critic_loss, critic_finite = self._update_critic(
            critic_key, params, opt_states, latents, data, features, memory
        )
        actor_params, actor_opt_state, actor_loss, aux = self._update_actor(
            actor_key, params, opt_states, latents, data, features, memory
        )
        log_alpha, alpha_opt_state, alpha_loss, entropy_gap, alpha_finite = self._update_alpha(
            params, opt_states, aux["log_probs"]
        )

        # combine the independently updated parameter subsets
        new_params = {
            **params,
            **model_params,
            "critic": critic_params,
            "actor": actor_params,
            "log_alpha": log_alpha,
        }
        new_opt_states = {
            **opt_states,
            **model_opt_states,
            "critic": critic_opt_state,
            "actor": actor_opt_state,
            "alpha": alpha_opt_state,
        }

        # pack diagnostics
        losses = {
            "model": model_loss,
            "critic": critic_loss,
            "actor": actor_loss,
            "alpha": alpha_loss,
        }
        finite = (
            model_aux['grad_finite']
            & critic_finite
            & aux['grad_finite']
            & alpha_finite
            & _all_finite((new_params, new_opt_states, losses))
        )

        aux = {
            **aux,
            'entropy_gap': entropy_gap,
            'finite': finite,
            'model': self._model_statistics(model_aux),
        }
        return new_params, new_opt_states, losses, aux

    def _model_batch(self, data):
        """Take model_batch_size windows from each independent replay stream."""
        N = self.config.num_buffers
        B = self.config.sac_batch_size
        model_batch = self.config.model_batch_size
        return tuple(
            x.reshape((N, B) + x.shape[1:])[:, :model_batch].reshape(
                (N * model_batch,) + x.shape[1:]
            )
            for x in data
        )

    def _loss_ratio_norms(self, key, params, data):
        """Unweighted component gradient norms on the shared image compressor."""
        obs, actions, rewards, discounts = data[:4]

        def components(rpm):
            model_params = {name: params[name] for name in self.model.parameter_groups}
            model_params['rpm'] = rpm
            _, aux = self.model.loss(
                model_params,
                obs,
                actions,
                self.config.beta_schedule(0),
                self.config.em,
                rewards,
                discounts,
                key,
            )
            return (
                aux['representation_loss'],
                self.model.reward_loss_multiplier(actions) * aux['reward_nll'],
            )

        values, pullback = jax.vjp(components, params['rpm'])
        one, zero = jnp.ones_like(values[0]), jnp.zeros_like(values[0])
        (rep_grad,) = pullback((one, zero))
        (reward_grad,) = pullback((zero, one))

        def encoder(grad):
            # All image kernels use the same compressor in the first recogniser.
            # Vector-only synthetic experiments have no compressor.
            first = grad[0]['params']
            if self.model.model.recognition[0].compressor is None:
                return first
            return first['compressor']

        return optax.global_norm(encoder(rep_grad)), optax.global_norm(encoder(reward_grad))

    def _calibrate_loss_ratio(self, key, replay, use_pbar):
        """Measure once before pretraining updates; never change the weight again."""

        if self.loss_ratio is not None:
            raise RuntimeError("Loss ratio has already been frozen.")

        measure = jax.jit(self._loss_ratio_norms) if self.config.jit else self._loss_ratio_norms
        measurements = []

        for _ in tqdm(
            range(self.loss_ratio_batches), desc="Calibrating reward weight", disable=not use_pbar
        ):
            key, batch_key, model_key = jr.split(key, 3)
            batch = self._get_batch(batch_key, replay, self.config.model_batch_size)
            measurements.append(jax.device_get(measure(model_key, self.params, batch)))

        norms = np.asarray(measurements, dtype=np.float64)

        if not np.isfinite(norms).all():
            raise FloatingPointError(
                "Non-finite component gradients during loss-ratio calibration."
            )

        rep_norm, reward_norm = norms.mean(axis=0)
        if min(rep_norm, reward_norm) <= 0:
            raise ValueError("Cannot calibrate a zero component gradient norm.")

        initial_weight = float(self.config.reward_weight)
        raw_ratio = float(reward_norm / rep_norm)
        if not np.isfinite(raw_ratio) or raw_ratio <= 0:
            raise ValueError("Component gradient ratio is not finite and positive.")

        weight = (
            initial_weight
            if self.reference_loss_ratio is None
            else float(self.reference_loss_ratio / raw_ratio)
        )
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("Calibrated reward weight is not finite and positive.")

        rho = float(weight * raw_ratio)
        if not np.isfinite(rho) or rho <= 0:
            raise ValueError("Effective gradient ratio is not finite and positive.")

        self.config.reward_weight = weight
        self.loss_ratio = {
            'rho': rho,
            'unweighted_rho': raw_ratio,
            'representation_grad_norm': float(rep_norm),
            'reward_grad_norm': float(reward_norm),
            'initial_reward_weight': initial_weight,
            'reward_weight': weight,
            'reference_rho': self.reference_loss_ratio,
            'batches': self.loss_ratio_batches,
            'gradient_scope': (
                'recognition'
                if self.model.model.recognition[0].compressor is None
                else 'compressor'
            ),
            'calibration_stage': 'before_pretraining_updates',
        }
        print(
            f"Raw rho: {raw_ratio:.6g}; "
            f"Frozen reward weight: {weight:.6g}; "
            f"Calibrated rho: {self.loss_ratio['rho']:.6g}",
            flush=True,
        )

    def fit(self, use_pbar: bool = True):
        """Collect random experience, pretrain the model, then train online."""
        key, buffer_key, init_batch_key, init_key = jr.split(jr.PRNGKey(self.config.seed), 4)

        replay_buffer, env_states = self._init_replay_buffer(buffer_key, use_pbar)
        init_batch = self._get_batch(init_batch_key, replay_buffer, batch_size=4)
        self.params, self.opt_states, self.opts = self.init(init_key, init_batch)

        if self.calculate_loss_ratio:
            # Independent diagnostic RNG leaves the training random stream unchanged.
            self._calibrate_loss_ratio(jr.fold_in(key, 0x52415449), replay_buffer, use_pbar)

        pretrain_step = jax.jit(self.pretrain_step) if self.config.jit else self.pretrain_step

        # run model pretraining
        self.pretraining_losses = []

        pbar = tqdm(range(self.config.num_pretrain), disable=not (use_pbar), desc="Pretraining")
        for self.pretrain_itr in pbar:
            key, batch_key, model_key = jr.split(key, 3)
            batch = self._get_batch(batch_key, replay_buffer, self.config.model_batch_size)

            result = pretrain_step(
                model_key, self.pretrain_itr, self.params, self.opt_states, batch
            )
            self.params, self.opt_states, loss, aux = result

            self._check_numerics({'model': loss}, aux, self.pretrain_itr)
            self._stabilise_params()

            self.pretraining_losses.append(float(loss))
            pbar.set_postfix(
                refresh=False,
                avg_reward=f'{replay_buffer.mean_reward:.4f}',
                loss=float(loss),
                reward_loss=float(aux['model']['reward_nll']),
            )

        # run training
        self.model_losses = []
        self.critic_losses = []
        self.actor_losses = []
        self.alpha_losses = []

        self.average_rewards = []
        self.actor_stats = []
        self.alpha_hist = []
        self.model_stats = {}

        self.logger(self, replay_buffer, env_states, key, 0)
        return self._train_online(replay_buffer, env_states, key, 0, use_pbar)

    def train_continue(
            self,
            replay_buffer: ReplayBuffer,
            env_states,
            params: AllParams,
            opts: dict,
            start_itr: int,
            opt_states: dict,
            key: PRNGKey,
            use_pbar: bool = True,
        ):
        """Run config.num_iter further online training steps from a checkpoint."""
        if start_itr < 0 or self.config.num_iter < 1:
            raise ValueError("start_itr must be nonnegative and num_iter must be positive.")

        if self.calculate_loss_ratio and self.loss_ratio is None:
            raise ValueError("Restore the frozen loss ratio before continuing training.")

        self.model.configure(self.config)
        self.control.configure(self.config)
        self.validate_checkpoint(params)

        self.params = params
        self.opt_states = opt_states
        self.opts = opts

        if not hasattr(self, 'model_stats'):
            self.model_stats = {}
        for name in (
            "model_losses",
            "critic_losses",
            "actor_losses",
            "alpha_losses",
            "average_rewards",
            "actor_stats",
            "alpha_hist",
        ):
            if not hasattr(self, name):
                setattr(self, name, [])

        return self._train_online(replay_buffer, env_states, key, start_itr, use_pbar)

    def _train_online(self, replay_buffer, env_states, key, start_itr, use_pbar):
        """Use the same online updates and cumulative checkpoint indices on resume."""
        compile_environment = self.config.jit and self.env.jax_compatible
        policy_step = jax.jit(self.policy_step) if self.config.jit else self.policy_step
        collect_step = (
            jax.jit(self.env.collect_transition)
            if compile_environment
            else self.env.collect_transition
        )
        train_step = jax.jit(self.train_step) if self.config.jit else self.train_step

        end_itr = start_itr + self.config.num_iter
        pbar = tqdm(
            range(start_itr, end_itr),
            initial=start_itr,
            total=end_itr,
            disable=not use_pbar,
            desc="Training",
        )
        for self.itr in pbar:
            key, policy_key, env_key, batch_key, train_key = jr.split(key, 5)

            actor_observation = self.env.actor_history_data(env_states)
            actions, log_probs = policy_step(policy_key, self.params, actor_observation)
            env_states, new_obs, rewards, discounts, ends = collect_step(
                env_key, env_states, actions
            )
            replay_buffer = self._append_experience(
                replay_buffer, new_obs, actions, rewards, discounts, log_probs, ends, env_states
            )
            batch = self._get_batch(batch_key, replay_buffer, self.config.sac_batch_size)

            self.params, self.opt_states, losses, aux = train_step(
                train_key, self.itr, self.params, self.opt_states, batch
            )

            self._check_numerics(losses, aux, self.itr)
            self._stabilise_params()

            average_reward = replay_buffer.mean_reward

            self.model_losses.append(float(losses["model"]))
            self.critic_losses.append(float(losses["critic"]))
            self.actor_losses.append(float(losses["actor"]))
            self.alpha_losses.append(float(losses["alpha"]))

            self.average_rewards.append(average_reward)
            self.actor_stats.append(
                jax.device_get({'mean': aux['mean'].mean(axis=0), 'std': aux['std'].mean(axis=0)})
            )
            self.alpha_hist.append(float(self.params["log_alpha"]))
            self._record_model_statistics(aux['model'])
            self.logger(self, replay_buffer, env_states, key, self.itr + 1)

            recent = (
                replay_buffer.write - np.arange(1, min(1000, replay_buffer.size) + 1)
            ) % replay_buffer.capacity
            pbar.set_postfix(
                ordered_dict={'reward_1k': f'{replay_buffer.rewards[:, recent].mean():.4f}'},
                # avg_reward=f'{average_reward:.4f}',
                model="{:.3f}".format(float(losses["model"])),
                critic="{:.3f}".format(float(losses["critic"])),
                actor="{:.3f}".format(float(losses["actor"])),
                alpha="{:.3f}".format(float(losses["alpha"])),
                refresh=False,
                rwd_loss="{:.3f}".format(float(aux['model']['reward_nll'])),
            )

        self.itr = end_itr
        return self.params, replay_buffer, env_states, key

    def init(self, key: PRNGKey, initial_batch: tuple[Array]):
        """initialise all agent parameters"""
        model_key, control_key = jr.split(key)

        # initialise RPM encoder before using its features for the actor initialisation
        model_params, model_opt_states, model_opts = self.model.init(
            model_key, initial_batch, self.config
        )

        # control initialisation
        control_params, control_opt_states, control_opts = self.control.init(
            control_key,
            initial_batch,
            self.config,
            self.model.model.latent_dim,
            model_params=model_params,
        )

        params = {**control_params, **model_params}
        opt_states = {**control_opt_states, **model_opt_states}
        opts = {**control_opts, **model_opts}

        return params, opt_states, opts

    def _init_replay_buffer(self, key, use_pbar):
        N = self.config.num_buffers
        compile_environment = self.config.jit and self.env.jax_compatible
        collect = (
            jax.jit(self.env.collect_transition)
            if compile_environment
            else self.env.collect_transition
        )
        initial = (
            jax.jit(lambda k: self.env.initial_carry(k, N))
            if compile_environment
            else lambda k: self.env.initial_carry(k, N)
        )
        key, initial_key, action_key = jr.split(key, 3)
        carry = initial(initial_key)
        observations = self.env.current_observation(carry)
        example_actions, _ = self.random_policy_step(action_key, observations)
        replay = ReplayBuffer(
            jax.device_get(observations), jax.device_get(example_actions), self.config.capacity
        )
        pbar = tqdm(
            range(self.config.initial_steps), disable=not use_pbar, desc='Getting random experience'
        )
        for _ in pbar:
            key, action_key, env_key = jr.split(key, 3)
            actions, log_probs = self.random_policy_step(
                action_key, self.env.current_observation(carry)
            )
            carry, observations, rewards, discounts, ends = collect(env_key, carry, actions)
            self._append_experience(
                replay, observations, actions, rewards, discounts, log_probs, ends, carry
            )
        return replay, carry

    def _get_batch(self, key, replay, batch_size):
        batch = replay.sample(key, batch_size, self.config.sequence_length)
        return (self.env.preprocess_observation(batch[0]), *batch[1:])

    def _append_experience(
            self, replay, observations, actions, rewards, discounts, log_probs, ends, carry
        ):
        replay.append(
            observations,
            actions,
            rewards,
            discounts,
            log_probs,
            ends,
            self.env.current_observation(carry),
        )
        return replay

    def _update_model(self, key, itr: int, params, opt_states, data):
        """Train recognition/messages and the causal reward head together."""

        beta = self.config.beta_schedule(itr)
        em = self.config.em

        obs = data[0]
        actions = data[1]
        rewards = data[2]
        discounts = data[3]

        # Differentiate the model objective only over its own parameter groups.
        _params = {name: params[name] for name in self.model.parameter_groups}
        loss_fn = jax.value_and_grad(self.model.loss, has_aux=True)
        (loss, aux), grads = loss_fn(_params, obs, actions, beta, em, rewards, discounts, key)

        # update parameters
        new_params = {}
        new_opt_states = {}
        for name in self.model.parameter_groups:
            updates, new_opt_states[name] = self.opts[name].update(
                grads[name], opt_states[name], params[name]
            )
            new_params[name] = optax.apply_updates(params[name], updates)

        # construct auxiliary diagnostics
        aux = {
            **aux,
            'grad_finite': _finite_gradients(grads),
            'grad_norm': optax.global_norm(grads),
        }
        return new_params, new_opt_states, loss, aux

    def _update_critic(self, key, params, opt_states, latents, data, features=None, memory=None):
        """Update soft critic parameters"""
        rho = self.config.target_update_rate

        # differentiate only online critic weights; target/policy are fixed.
        def loss_fn(latest):
            control_params = {**params, 'critic': {**params['critic'], 'latest': latest}}
            return self.control.critic_loss(key, control_params, latents, data, features, memory)

        loss, grads = jax.value_and_grad(loss_fn)(params['critic']['latest'])
        latest_updates, new_critic_opt_states = self.opts["critic"].update(
            grads, opt_states["critic"], params["critic"]["latest"]
        )
        latest_params = optax.apply_updates(params["critic"]["latest"], latest_updates)

        # target param updates
        target_update = lambda _tps, _lps: (1.0 - rho) * _tps + rho * _lps
        target_params = tree_map(target_update, params["critic"]["target"], latest_params)

        critic_params = {"latest": latest_params, "target": target_params}
        return critic_params, new_critic_opt_states, loss, _finite_gradients(grads)

    def _update_actor(self, key, params, opt_states, latents, data, features=None, memory=None):
        """Update soft actor parameters"""

        # differentiate only actor parameters
        def loss_fn(actor_params):
            control_params = {**params, "actor": actor_params}
            return self.control.actor_loss(key, control_params, latents, data, features, memory)

        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params['actor'])
        updates, new_actor_opt_states = self.opts["actor"].update(
            grads, opt_states["actor"], params["actor"]
        )
        actor_params = optax.apply_updates(params["actor"], updates)
        return (
            actor_params,
            new_actor_opt_states,
            loss,
            {**aux, 'grad_finite': _finite_gradients(grads)},
        )

    def _update_alpha(self, params, opt_states, log_probs: Array):
        """Update log temperature parameter"""
        _params = {"log_alpha": params["log_alpha"]}
        (loss, aux), grads = jax.value_and_grad(self.control.alpha_loss, has_aux=True)(
            _params, log_probs
        )

        updates, alpha_opt_state = self.opts["alpha"].update(
            grads["log_alpha"], opt_states["alpha"], params["log_alpha"]
        )
        log_alpha = optax.apply_updates(params["log_alpha"], updates)
        return log_alpha, alpha_opt_state, loss, aux["entropy_gap"], _finite_gradients(grads)

    def _stabilise_params(self):
        """Project stationary Gaussian dynamics to keep their covariance positive."""
        # Only models with an explicit linear transition have an A matrix.
        if 'A' not in self.params['prior']:
            return

        if self.config.stabilise_A == 'scale':
            self.params["prior"]["A"] = scale_sv(self.params["prior"]["A"], EPS)
        elif self.config.stabilise_A == 'clip':
            self.params["prior"]["A"] = clip_sv(self.params["prior"]["A"], EPS)

    def _policy_input(self, params, observations, key=None):
        frames, actions = observations
        frames = self.env.preprocess_observation(frames)
        if self.config.actor_state == 'observation':
            return self.control.actor_input(params, frames, actions)
        latents, _ = self.model.infer(params, frames, actions, key, self.config.latent_mode)
        return causal_windows(latents, self.config.latent_history)[:, -1]

    def apply(self, key, params, observations, deterministic=True):
        """Shared policy path for collection and evaluation.

        For the shared encoder, observations is (frames, past_actions) with
        shapes (B,F,H,W,C) and (B,F-1,K), as returned by actor_history_data.
        """
        if key is None:
            if not deterministic or (
                self.config.actor_state == 'latent' and self.config.latent_mode != 'mean'
            ):
                raise ValueError(
                    'A PRNG key is required for a stochastic policy or latent sampler.'
                )
            key = jr.PRNGKey(0)
        inference_key, action_key = jr.split(key)
        state = self._policy_input(params, observations, inference_key)
        if deterministic:
            return vmap(lambda x: self.control.mean_policy(params, x))(state)
        return self.control.vmapped_actor(
            jr.split(action_key, state.shape[0]), params['actor'], state
        )

    def policy_step(self, key, params, actor_observation):
        return self.apply(key, params, actor_observation, deterministic=False)

    def validate_checkpoint(self, params):
        required = {*self.model.parameter_groups, 'actor', 'critic', 'log_alpha'}
        if not required <= params.keys():
            raise ValueError('Checkpoint parameter groups do not match this model.')

    @staticmethod
    def _model_statistics(aux):
        posterior = aux['filter_posterior']
        mean, cov = posterior.params['mean'], posterior.params['cov']
        return {
            'representation_loss': aux.get('representation_loss', 0.0),
            'reward_nll': aux.get('reward_nll', 0.0),
            'reward_mse': aux.get('reward_mse', 0.0),
            'kl_qp': aux['kl_qp'],
            'kl_qf': aux['kl_qf'],
            'log_Gamma': aux['log_Gamma'],
            'grad_norm': aux['grad_norm'],
            'filtered_mean_norm': jnp.sqrt(jnp.sum(mean**2, axis=-1)).mean(),
            'filtered_variance': cov.mean()
            if cov.ndim == mean.ndim
            else jnp.trace(cov, axis1=-2, axis2=-1).mean() / mean.shape[-1],
        }

    def _record_model_statistics(self, stats):
        for name, value in jax.device_get(stats).items():
            if name not in self.model_stats:
                self.model_stats[name] = [float('nan')] * self.itr
            self.model_stats[name].append(float(value))

    @staticmethod
    def _check_numerics(losses, aux, iteration):
        if not bool(jax.device_get(aux['finite'])):
            values = {name: float(value) for name, value in jax.device_get(losses).items()}
            raise FloatingPointError(
                f'Non-finite loss, gradient, parameter or optimizer state at update {iteration}: {values}'
            )

    def random_policy_step(self, key: PRNGKey, observation: Array):
        """Sample one independent random action for each replay buffer."""
        keys = jr.split(key, self.config.num_buffers)
        return vmap(self.env.random_action)(keys, observation)
