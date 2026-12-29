from abc import ABC, abstractmethod
from typing import Any, NamedTuple

import jax.numpy as jnp
import jax.random as jr

from jax import Array, lax, vmap
from jax.random import PRNGKey
from jax.tree_util import tree_map


class JAXCarry(NamedTuple):
    """Batched state and oldest-to-newest observation history."""

    state: Any
    observations: Array
    actions: Array | None = None


class JAXEnvironment(ABC):
    """Base class for lightweight, fully JAX-native environments."""

    jax_compatible = True

    def __init__(self, actor_history: int = 1):
        if actor_history < 1:
            raise ValueError("actor_history must be positive.")
        self.actor_history = actor_history

    def initial_carry(self, key: PRNGKey, num_samples: int) -> JAXCarry:
        """Initialise ``num_samples`` independent environments."""
        if num_samples < 1:
            raise ValueError("num_samples must be positive.")

        state_key, observation_key = jr.split(key)
        states = vmap(self.initial_state)(jr.split(state_key, num_samples))
        observations = vmap(self.observe)(jr.split(observation_key, num_samples), states)
        example_action, _ = self.random_action(jr.fold_in(key, 0), observations[0])
        past_actions = jnp.zeros(
            (num_samples, self.actor_history - 1, example_action.shape[-1]),
            dtype=example_action.dtype,
        )
        observations = self._initial_actor_observations(observations)
        return JAXCarry(state=states, observations=observations, actions=past_actions)

    def collect_transition(self, key, carry, actions):
        """Return final observations separately from reset history.

        discounts are zero only for termination; episode_ends also includes
        truncation. Replay uses the latter to prevent crossing resets.
        """
        batch = actions.shape[0]
        model_key, reset_key, obs_key, reset_obs_key = jr.split(key, 4)
        stepped, rewards = vmap(self.model)(jr.split(model_key, batch), carry.state, actions)
        terminals = vmap(self.is_terminal_state)(stepped)
        truncated = vmap(self.is_truncated_state)(stepped)
        ends = terminals | truncated
        final_obs = vmap(self.observe)(jr.split(obs_key, batch), stepped)
        reset_states = vmap(self.initial_state)(jr.split(reset_key, batch))
        states = tree_map(
            lambda reset, state: self._select(ends, reset, state), reset_states, stepped
        )
        reset_obs = vmap(self.observe)(jr.split(reset_obs_key, batch), reset_states)
        current_obs = self._select(ends, reset_obs, final_obs)
        rolled = self._append_actor_observation(carry.observations, current_obs)
        history = self._select(ends, self._initial_actor_observations(current_obs), rolled)
        past_actions = self._append_actor_action(carry.actions, actions, ends)
        next_carry = JAXCarry(states, history, past_actions)
        return next_carry, final_obs, rewards, 1.0 - terminals.astype(jnp.float32), ends

    def collect_step(self, key, carry, actions):
        carry, observations, rewards, discounts, ends = self.collect_transition(key, carry, actions)
        return carry, observations, rewards, 1.0 - ends.astype(jnp.float32)

    def is_truncated_state(self, state):
        return jnp.asarray(False)

    def actor_observation(self, carry: JAXCarry) -> Array:
        """Concatenate oldest-to-newest observations along the feature axis."""
        return self._stack_actor_observations(carry.observations)

    @staticmethod
    def actor_history_data(carry: JAXCarry):
        """Raw frame history and its preceding actions for a shared encoder."""
        if carry.actions is None:
            raise ValueError('This carry predates action-history support; start a fresh run.')
        return carry.observations, carry.actions

    @staticmethod
    def _append_actor_action(history, actions, episode_ends):
        if history is None:
            return None  # Legacy environments using their original actor input.
        if history.shape[1] == 0:
            return history
        rolled = jnp.concatenate((history[:, 1:], actions[:, None]), axis=1)
        return jnp.where(episode_ends[:, None, None], jnp.zeros_like(rolled), rolled)

    @staticmethod
    def current_observation(carry: JAXCarry) -> Array:
        """Return the raw observation stored in replay."""
        return carry.observations[:, -1]

    def _initial_actor_observations(self, observation: Array) -> Array:
        return jnp.repeat(observation[:, None], self.actor_history, axis=1)

    @staticmethod
    def _append_actor_observation(observations: Array, observation: Array) -> Array:
        return jnp.concatenate((observations[:, 1:], observation[:, None]), axis=1)

    def _stack_actor_observations(self, observations: Array) -> Array:
        if observations.ndim == 2:
            return observations
        return jnp.concatenate([observations[:, i] for i in range(self.actor_history)], axis=-1)

    @staticmethod
    def _select(condition: Array, true_value: Array, false_value: Array) -> Array:
        condition = jnp.asarray(condition, dtype=bool)
        shape = condition.shape + (1,) * (false_value.ndim - condition.ndim)
        return jnp.where(condition.reshape(shape), true_value, false_value)

    def preprocess_observation(self, observation: Array) -> Array:
        """Transform raw observations before passing them to a network."""
        return observation

    def is_terminal_state(self, state: Array) -> Array:
        """Continuing environments use the default non-terminal result."""
        return jnp.asarray(False)

    @abstractmethod
    def transition(self, key: PRNGKey, state: Array, action: Array) -> Array:
        """Apply one environment-specific state transition."""
        pass

    @abstractmethod
    def model(self, key: PRNGKey, state: Array, action: Array) -> tuple[Array, Array]:
        """Sample ``(next_state, reward)`` from the environment model."""
        pass

    @abstractmethod
    def observe(self, key: PRNGKey, state: Array) -> Array:
        """Construct an observation from an environment state."""
        pass

    @abstractmethod
    def initial_state(self, key: PRNGKey) -> Array:
        """Sample one initial environment state."""
        pass

    @abstractmethod
    def random_action(self, key: PRNGKey, observation: Array) -> tuple[Array, Array]:
        """Sample ``(action, log_probability)`` for replay prefill."""
        pass


class MuJoCoCarry(NamedTuple):
    """State required to advance the fixed-size MJX environment batch."""

    state: Any
    frames: Array
    episode_steps: Array
    actions: Array | None = None


class MuJoCoSimulationEnvironment(ABC):
    """Base class for one-step collection from MJX Playground environments."""

    jax_compatible = True

    def __init__(
            self,
            num_buffers: int,
            actor_history: int,
            action_repeat: int = 1,
            episode_length: int = 1000,
        ):
        if num_buffers < 1:
            raise ValueError("num_buffers must be positive.")
        if action_repeat < 1:
            raise ValueError("action_repeat must be positive.")
        if actor_history < 1:
            raise ValueError("actor_history must be positive.")
        if episode_length < 1:
            raise ValueError("episode_length must be positive.")

        self.num_buffers = num_buffers
        self.action_repeat = action_repeat
        self.actor_history = actor_history
        self.episode_length = episode_length
        self.env = self._make_env()
        self._setup_observation()

    @abstractmethod
    def _make_env(self):
        """Construct the MuJoCo Playground environment."""
        pass

    @abstractmethod
    def _setup_observation(self):
        """Construct observation resources that must live outside JIT."""
        pass

    @abstractmethod
    def _observe(self, state) -> tuple[Any, Array]:
        """Render the fixed-size environment batch and thread its data token."""
        pass

    @abstractmethod
    def _action_bounds(self) -> tuple[Array, Array]:
        """Return the lower and upper action bounds."""
        pass

    def initial_state(self, key: PRNGKey, num_samples: int):
        return vmap(self.env.reset)(jr.split(key, num_samples))

    def initial_carry(self, key: PRNGKey, num_samples: int) -> MuJoCoCarry:
        """Reset and render the fixed-size MJX batch once."""
        if num_samples != self.num_buffers:
            raise ValueError(f"Expected num_samples={self.num_buffers}, received {num_samples}.")

        state = self.initial_state(key, num_samples)
        state, observation = self._observe(state)
        lower, _ = self._action_bounds()
        return MuJoCoCarry(
            state=state,
            frames=self._initial_actor_frames(observation),
            episode_steps=jnp.zeros((num_samples,), dtype=jnp.int32),
            actions=jnp.zeros(
                (num_samples, self.actor_history - 1, lower.shape[-1]), dtype=lower.dtype
            ),
        )

    def _step(self, state, action: Array, elapsed):
        """Apply one agent action, including action repetition."""

        def repeat_step(carry, offset):
            state, terminated = carry
            skip = terminated | (elapsed + offset >= self.episode_length)
            stepped_state = self.env.step(state, action)

            reward = jnp.where(
                skip,
                jnp.asarray(0.0, dtype=stepped_state.reward.dtype),
                stepped_state.reward,
            )
            state = self._select_state(skip, state, stepped_state)
            terminated = terminated | (~skip & stepped_state.done.astype(bool))
            return (state, terminated), reward

        R = self.action_repeat
        carry_0 = (state, jnp.asarray(False))
        (next_state, terminal), rewards = lax.scan(repeat_step, carry_0, jnp.arange(R))
        return next_state, rewards.sum(), terminal

    def collect_transition(self, key, carry, actions):

        next_state, rewards, terminals = vmap(self._step)(carry.state, actions, carry.episode_steps)
        next_state, final_observation = self._observe(next_state)

        episode_steps = carry.episode_steps + self.action_repeat
        timeouts = episode_steps >= self.episode_length
        ends = terminals | timeouts
        reset_state = self.initial_state(key, self.num_buffers)

        next_state = vmap(self._select_state)(ends, reset_state, next_state)
        next_state, current_observation = self._observe(next_state)

        rolled = self._append_actor_frame(carry.frames, current_observation)
        frames = self._select(ends, self._initial_actor_frames(current_observation), rolled)

        action_history = self._append_actor_action(carry.actions, actions, ends)
        next_carry = MuJoCoCarry(
            next_state, frames, jnp.where(ends, 0, episode_steps), action_history
        )
        return next_carry, final_observation, rewards, 1.0 - terminals.astype(jnp.float32), ends

    def collect_step(self, key, carry, actions):
        carry, observations, rewards, discounts, ends = self.collect_transition(key, carry, actions)
        return carry, observations, rewards, 1.0 - ends.astype(jnp.float32)

    @classmethod
    def _select_state(cls, condition: Array, true_state, false_state):
        """Select complete Playground states, including MJX-Warp data."""
        data = false_state.data.where(condition, true_state.data)
        obs = tree_map(
            lambda true, false: cls._select(condition, true, false), true_state.obs, false_state.obs
        )
        reward = cls._select(condition, true_state.reward, false_state.reward)
        done = cls._select(condition, true_state.done, false_state.done)
        metrics = tree_map(
            lambda true, false: cls._select(condition, true, false),
            true_state.metrics,
            false_state.metrics,
        )
        info = tree_map(
            lambda true, false: cls._select(condition, true, false),
            true_state.info,
            false_state.info,
        )
        return false_state.replace(
            data=data, obs=obs, reward=reward, done=done, metrics=metrics, info=info
        )

    @staticmethod
    def _select(condition: Array, true_value: Array, false_value: Array) -> Array:
        condition = jnp.asarray(condition, dtype=bool)
        shape = condition.shape + (1,) * (false_value.ndim - condition.ndim)
        return jnp.where(condition.reshape(shape), true_value, false_value)

    def random_action(self, key: PRNGKey, observation: Array) -> tuple[Array, Array]:
        # del observation
        # lower, upper = self._action_bounds()
        # action = jr.uniform(key, shape=lower.shape, minval=lower, maxval=upper)
        # log_prob = -jnp.log(upper - lower).sum()
        # return action, log_prob
        del observation
        lower, upper = self._action_bounds()
        scale = (upper - lower) / 2.0
        bias = (upper + lower) / 2.0

        raw_action = 2.0 * jr.normal(key, shape=lower.shape, dtype=lower.dtype)
        action = bias + scale * jnp.tanh(raw_action)

        # Gaussian density and stable tanh/affine change-of-variables terms.
        log_base = -0.5 * (raw_action / 2.0) ** 2 - jnp.log(2.0) - 0.5 * jnp.log(2.0 * jnp.pi)
        log_det_tanh = 2.0 * (jnp.log(2.0) - raw_action - jnp.logaddexp(0.0, -2.0 * raw_action))
        log_prob = jnp.sum(log_base - log_det_tanh - jnp.log(scale))
        return action, log_prob

    def preprocess_observation(self, observation: Array) -> Array:
        """Pixel observations are already float32 values in [0, 1]."""
        return observation

    def actor_observation(self, carry: MuJoCoCarry) -> Array:
        """Stack the actor's frame history along the channel axis."""
        return self._stack_actor_frames(carry.frames)

    @staticmethod
    def actor_history_data(carry: MuJoCoCarry):
        if carry.actions is None:
            raise ValueError('This carry predates action-history support; start a fresh run.')
        return carry.frames, carry.actions

    @staticmethod
    def current_observation(carry: MuJoCoCarry) -> Array:
        """Return the most recent raw frame for replay storage."""
        return carry.frames[:, -1]

    def _initial_actor_frames(self, frame: Array) -> Array:
        return jnp.repeat(frame[:, None], self.actor_history, axis=1)

    @staticmethod
    def _append_actor_frame(frames: Array, frame: Array) -> Array:
        return jnp.concatenate((frames[:, 1:], frame[:, None]), axis=1)

    @staticmethod
    def _append_actor_action(history, actions, episode_ends):
        if history is None:
            return None  # Legacy environments using their original actor input.
        if history.shape[1] == 0:
            return history
        rolled = jnp.concatenate((history[:, 1:], actions[:, None]), axis=1)
        return jnp.where(episode_ends[:, None, None], jnp.zeros_like(rolled), rolled)

    @staticmethod
    def _stack_actor_frames(frames: Array) -> Array:
        """Convert ``(N, F, H, W, C)`` into ``(N, H, W, F * C)``."""
        num_buffers, history, height, width, channels = frames.shape
        frames = jnp.transpose(frames, (0, 2, 3, 1, 4))
        return frames.reshape(num_buffers, height, width, history * channels)
