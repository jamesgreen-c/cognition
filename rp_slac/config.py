import optax

from dataclasses import dataclass, field
from typing import Callable, Union, Optional


LearningRate = Union[float, Callable[[int], float]]


@dataclass
class OptimConfig:
    """Configuration for a single parameter-block optimiser."""

    optimizer: Callable[[LearningRate], optax.GradientTransformation] = optax.adam
    lr: LearningRate = 1e-3
    max_grad_norm: Optional[float] = None

    decay_steps: Optional[int] = None
    decay_rate: Optional[float] = None
    staircase: bool = False

    def schedule(self) -> LearningRate:
        if callable(self.lr):
            return self.lr

        if self.decay_steps is None or self.decay_rate is None:
            return self.lr

        return optax.exponential_decay(
            init_value=self.lr,
            transition_steps=self.decay_steps,
            decay_rate=self.decay_rate,
            staircase=self.staircase,
        )

    def build(self) -> optax.GradientTransformation:
        transforms = []

        if self.max_grad_norm is not None:
            transforms.append(optax.clip_by_global_norm(self.max_grad_norm))

        transforms.append(self.optimizer(self.schedule()))
        return optax.chain(*transforms)


@dataclass
class Config:
    # replay: T transitions, T+1 observations per window
    model_batch_size: int = 32
    sac_batch_size: int = 256
    sequence_length: int = 8
    num_buffers: int = 1
    initial_steps: int = 2500
    capacity: int = 100000

    # optimisation schedule: one model and SAC update per collected step
    num_pretrain: int = 50000
    num_iter: int = 497500
    actor_history: int = 8
    latent_history: int = 4
    latent_mode: str = 'mean'
    conditioning_variance: float = 0.05

    # SLAC control: stopped shared image features and preceding actions
    gamma: float = 0.99
    target_update_rate: float = 0.005
    actor_state: str = 'observation'
    critic_memory: bool = False
    reward_memory: bool = False
    initial_log_alpha: float = 0.0
    target_entropy: float | None = None

    # RPM models default to no generative terms. Baselines enable rewards.
    reward_weight: float = 0.0
    beta_schedule: LearningRate = lambda i: 1.0
    stabilise_A: Optional[str] = 'scale'
    em: bool = False
    seed: int = 1234
    jit: bool = True

    prior: OptimConfig = field(default_factory=lambda: OptimConfig(lr=5e-5))
    recognition: OptimConfig = field(default_factory=lambda: OptimConfig(lr=5e-5))
    generation: OptimConfig = field(default_factory=lambda: OptimConfig(lr=1e-3))
    actor: OptimConfig = field(default_factory=lambda: OptimConfig(lr=3e-4))
    critic: OptimConfig = field(default_factory=lambda: OptimConfig(lr=3e-4))
    alpha: OptimConfig = field(default_factory=lambda: OptimConfig(lr=3e-4))

    def __post_init__(self):
        positive = (
            'model_batch_size',
            'sac_batch_size',
            'sequence_length',
            'num_buffers',
            'initial_steps',
            'capacity',
            'actor_history',
            'latent_history',
        )
        if any(getattr(self, name) < 1 for name in positive):
            raise ValueError('Batch sizes, history lengths and replay sizes must be positive.')
        if self.model_batch_size > self.sac_batch_size:
            raise ValueError('model_batch_size cannot exceed sac_batch_size.')
        if self.sequence_length < max(self.actor_history, self.latent_history):
            raise ValueError('T must be at least actor_history and latent_history.')
        if not self.sequence_length <= self.initial_steps <= self.capacity:
            raise ValueError('Require T <= initial_steps <= capacity.')
        if self.num_pretrain < 0 or self.num_iter < 0:
            raise ValueError('Training iteration counts cannot be negative.')
        if self.actor_state not in ('observation', 'latent'):
            raise ValueError('actor_state must be observation or latent.')
        if self.latent_mode not in ('mean', 'independent', 'conditioned', 'sample'):
            raise ValueError('Unknown latent_mode.')
        if not 0 < self.conditioning_variance < 1:
            raise ValueError('conditioning_variance must lie between zero and one.')
        if not 0 <= self.gamma <= 1 or not 0 < self.target_update_rate <= 1:
            raise ValueError('Invalid discount or target update rate.')
        if self.reward_weight < 0:
            raise ValueError('reward_weight cannot be negative.')
        if self.reward_memory and not (0 < self.reward_weight < float('inf')):
            raise ValueError('reward_memory requires positive finite reward_weight.')
