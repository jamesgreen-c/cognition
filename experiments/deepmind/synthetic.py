"""Small JAX control task for checking the complete training pipeline."""

import jax.numpy as jnp
import jax.random as jr

from rp_slac.environment import JAXEnvironment


class LinearControlEnvironment(JAXEnvironment):
    def __init__(self, actor_history=4, episode_length=40):
        super().__init__(actor_history)
        self.episode_length = episode_length
        self.action_lower = jnp.array([-1.0])
        self.action_upper = jnp.array([1.0])

    def initial_state(self, key):
        return jnp.concatenate((0.2 * jr.normal(key, (2,)), jnp.zeros(1)))

    def transition(self, key, state, action):
        position = state[0] + 0.1 * state[1]
        velocity = 0.9 * state[1] + 0.2 * action[0] + 0.01 * jr.normal(key)
        return jnp.array([position, velocity, state[2] + 1])

    def model(self, key, state, action):
        next_state = self.transition(key, state, action)
        reward = -(next_state[0] ** 2) - 0.01 * action[0] ** 2
        return next_state, reward

    def observe(self, key, state):
        return jnp.array([state[0], jnp.sin(state[0]), jnp.cos(state[0])])

    def is_truncated_state(self, state):
        return state[2] >= self.episode_length

    def random_action(self, key, observation):
        return jr.uniform(key, (1,), minval=-1, maxval=1), -jnp.log(2.0)
