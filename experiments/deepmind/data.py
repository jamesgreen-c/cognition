"""Original DeepMind Control Suite tasks with SLAC action repetition."""

import copy
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np


class DmControlCarry(NamedTuple):
    frames: np.ndarray
    actions: np.ndarray
    episode_steps: np.ndarray


class DmControlEnvironment:
    jax_compatible = False

    def __init__(
            self,
            domain_name,
            task_name,
            num_buffers=1,
            actor_history=8,
            action_repeat=4,
            episode_length=1000,
            width=64,
            height=64,
            rgb=True,
            camera_id=0,
            seed=1234,
        ):
        from dm_control import suite

        if min(num_buffers, actor_history, action_repeat, episode_length, width, height) < 1:
            raise ValueError('Environment sizes and repetition counts must be positive.')
        self.num_buffers = num_buffers
        self.actor_history = actor_history
        self.action_repeat = action_repeat
        self.episode_length = episode_length
        self.width, self.height = width, height
        self.rgb = rgb
        self.camera_id = camera_id
        self.environments = [
            suite.load(
                domain_name, task_name, task_kwargs={'random': seed + n, 'time_limit': float('inf')}
            )
            for n in range(num_buffers)
        ]
        spec = self.environments[0].action_spec()
        self.action_lower = jnp.asarray(spec.minimum, dtype=jnp.float32)
        self.action_upper = jnp.asarray(spec.maximum, dtype=jnp.float32)

    def _observe(self, env):
        pixels = env.physics.render(self.height, self.width, camera_id=self.camera_id)
        if not self.rgb:
            pixels = np.rint(pixels @ np.array([0.2989, 0.5870, 0.1140])).astype(np.uint8)[
                ..., None
            ]
        return pixels

    def initial_carry(self, key, num_samples):
        if num_samples != self.num_buffers:
            raise ValueError('Environment batch size is fixed at construction.')
        for env in self.environments:
            env.reset()
        observations = np.stack([self._observe(env) for env in self.environments])
        return DmControlCarry(
            np.repeat(observations[:, None], self.actor_history, axis=1),
            np.zeros((num_samples, self.actor_history - 1, self.action_lower.size), np.float32),
            np.zeros(num_samples, np.int32),
        )

    def collect_transition(self, key, carry, actions):
        actions = np.asarray(actions)
        final, current, rewards, discounts, ends = [], [], [], [], []
        steps = carry.episode_steps.copy()
        for n, (env, action) in enumerate(zip(self.environments, actions)):
            reward, discount = 0.0, 1.0
            terminal = False
            for _ in range(self.action_repeat):
                time_step = env.step(action)
                reward += discount * float(time_step.reward or 0.0)
                discount *= float(time_step.discount)
                steps[n] += 1
                if time_step.last():
                    terminal = True
                    break
                if steps[n] >= self.episode_length:
                    break
            final.append(self._observe(env))
            end = terminal or steps[n] >= self.episode_length
            if end:
                env.reset()
                current.append(self._observe(env))
                steps[n] = 0
            else:
                current.append(final[-1])
            rewards.append(reward)
            discounts.append(discount)
            ends.append(end)
        final, current, ends = np.stack(final), np.stack(current), np.asarray(ends)
        frames = np.concatenate((carry.frames[:, 1:], current[:, None]), axis=1)
        reset_frames = np.repeat(current[:, None], self.actor_history, axis=1)
        frames = np.where(ends[:, None, None, None, None], reset_frames, frames)
        if self.actor_history > 1:
            history = np.concatenate((carry.actions[:, 1:], actions[:, None]), axis=1)
            history[ends] = 0.0
        else:
            history = carry.actions
        return (
            DmControlCarry(frames, history, steps),
            final,
            np.asarray(rewards, np.float32),
            np.asarray(discounts, np.float32),
            ends,
        )

    def collect_step(self, key, carry, actions):
        carry, obs, reward, discount, ends = self.collect_transition(key, carry, actions)
        return carry, obs, reward, 1.0 - ends.astype(np.float32)

    def random_action(self, key, observation):
        noise = jr.normal(key, self.action_lower.shape)
        raw = 2.0 * noise
        scale = (self.action_upper - self.action_lower) / 2
        action = self.action_lower + scale * (1 + jnp.tanh(raw))
        log_det = 2 * (jnp.log(2.0) - raw - jax.nn.softplus(-2 * raw))
        logp = -0.5 * (noise**2 + jnp.log(8 * jnp.pi)) - jnp.log(scale) - log_det
        return action, logp.sum()

    @staticmethod
    def current_observation(carry):
        return carry.frames[:, -1]

    @staticmethod
    def actor_history_data(carry):
        return carry.frames, carry.actions

    @staticmethod
    def preprocess_observation(observations):
        observations = jnp.asarray(observations)
        if observations.dtype == jnp.uint8:
            return observations.astype(jnp.float32) / 255.0
        return observations.astype(jnp.float32)

    def state_dict(self):
        """Save physics, task RNG, task state and mutable model arrays."""
        import mujoco

        signature = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        states = []
        for env in self.environments:
            model_arrays = {}
            for name in dir(env.physics.model):
                if name.startswith('_'):
                    continue
                value = getattr(env.physics.model, name)
                if isinstance(value, np.ndarray) and value.flags.writeable:
                    model_arrays[name] = value.copy()
            states.append(
                {
                    'physics': env.physics.get_state(signature).copy(),
                    'signature': signature,
                    'model': model_arrays,
                    'task': copy.deepcopy(vars(env.task)),
                    'step_count': env._step_count,
                    'reset_next_step': env._reset_next_step,
                }
            )
        return states

    def load_state_dict(self, states):
        if len(states) != len(self.environments):
            raise ValueError('Checkpoint environment batch differs from this run.')
        for env, state in zip(self.environments, states):
            env.task.__dict__.update(copy.deepcopy(state['task']))
            for name, value in state['model'].items():
                getattr(env.physics.model, name)[:] = value
            with env.physics.reset_context():
                env.physics.set_state(state['physics'], state.get('signature'))
            # Forward dynamics during reset can modify solver warm-start values.
            if 'signature' in state:
                env.physics.set_state(state['physics'], state['signature'])
            env._step_count = state['step_count']
            env._reset_next_step = state['reset_next_step']

    def close(self):
        for env in self.environments:
            env.close()
