"""Host-resident chronological replay, retaining terminal observations."""

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr


class ReplayBuffer:
    """One circular stream per environment; images remain uint8 on the host.

    The observation ring contains reset frames at episode boundaries. Final
    pre-reset frames are stored sparsely and substituted for a sampled window's
    endpoint. This permits terminal transitions without duplicating all images.
    """

    def __init__(self, observations, actions, capacity):
        observations, actions = np.asarray(observations), np.asarray(actions)
        self.num_buffers = observations.shape[0]
        self.capacity = capacity
        self.size = 0
        self.write = 0
        self.obs_start = 0
        self.quantized = observations.ndim >= 4
        observations = self._encode(observations)
        shape = (self.num_buffers, capacity)
        self.observations = np.empty(
            (self.num_buffers, capacity + 1) + observations.shape[1:], observations.dtype
        )
        self.observations[:, 0] = observations
        self.actions = np.empty(shape + actions.shape[1:], actions.dtype)
        self.rewards = np.empty(shape, np.float32)
        self.discounts = np.empty(shape, np.float32)
        self.log_probs = np.empty(shape, np.float32)
        self.episode_ends = np.zeros(shape, bool)
        self.final_observations = {}

    def _encode(self, observations):
        observations = np.asarray(observations)
        if self.quantized and observations.dtype != np.uint8:
            observations = np.rint(255.0 * np.clip(observations, 0.0, 1.0)).astype(np.uint8)
        return observations

    def append(
            self, observations, actions, rewards, discounts, log_probs, episode_ends, reset_observations
        ):

        values = jax.device_get(
            (observations, actions, rewards, discounts, log_probs, episode_ends, reset_observations)
        )
        observations, actions, rewards, discounts, log_probs, ends, current_obs = map(
            np.asarray, values
        )

        slot = self.write
        self.actions[:, slot] = actions
        self.rewards[:, slot] = rewards
        self.discounts[:, slot] = discounts
        self.log_probs[:, slot] = log_probs
        self.episode_ends[:, slot] = ends
        self.observations[:, (self.obs_start + self.size + 1) % (self.capacity + 1)] = self._encode(
            current_obs
        )
        final_obs = self._encode(observations)

        for n in range(self.num_buffers):
            self.final_observations.pop((n, slot), None)
            if ends[n]:
                self.final_observations[n, slot] = final_obs[n].copy()

        if self.size == self.capacity:
            self.obs_start = (self.obs_start + 1) % (self.capacity + 1)
        else:
            self.size += 1

        self.write = (slot + 1) % self.capacity

    def sample(self, key, batch_size, sequence_length):
        """Sample B within-episode windows per stream, allowing a terminal last edge."""
        tau, N, B, C = sequence_length, self.num_buffers, batch_size, self.capacity

        if self.size < tau:
            raise ValueError('Replay contains fewer transitions than sequence_length.')

        rng = np.random.default_rng(np.asarray(jax.device_get(jr.key_data(key))))
        transition_start = (self.write - self.size) % C
        ordered = (transition_start + np.arange(self.size)) % C
        starts = np.empty((N, B), np.intp)

        for n in range(N):
            ends = self.episode_ends[n, ordered]
            cumulative = np.concatenate(([0], np.cumsum(ends)))
            candidates = np.arange(self.size - tau + 1)
            valid = candidates[cumulative[candidates + tau - 1] == cumulative[candidates]]
            if len(valid) == 0:
                raise ValueError(
                    f'No episode contains {tau} consecutive transitions in stream {n}.'
                )
            starts[n] = rng.choice(valid, B, replace=True)

        streams = np.arange(N)[:, None, None]
        transition_indices = (transition_start + starts[..., None] + np.arange(tau)) % C
        observation_indices = (self.obs_start + starts[..., None] + np.arange(tau + 1)) % (C + 1)
        # Advanced indexing already produces an independent batch. Only
        # terminal endpoints need the sparse frame captured before reset.
        observations = self.observations[streams, observation_indices]
        last = transition_indices[:, :, -1]
        terminal = self.episode_ends[np.arange(N)[:, None], last]
        for n, b in zip(*np.nonzero(terminal)):
            observations[n, b, -1] = self.final_observations[n, last[n, b]]

        arrays = (
            observations,
            self.actions[streams, transition_indices],
            self.rewards[streams, transition_indices],
            self.discounts[streams, transition_indices],
            self.log_probs[streams, transition_indices],
        )
        batch = tuple(jnp.asarray(x.reshape((N * B,) + x.shape[2:])) for x in arrays)

        if self.quantized:
            batch = (batch[0].astype(jnp.float32) / 255.0, *batch[1:])
        return batch

    @property
    def mean_reward(self):
        return float(self.rewards[:, : self.size].mean())
