"""Compare causal readouts on the same replay windows from a trusted local checkpoint."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Experiment directory containing checkpoint.pkl")
    parser.add_argument("--platform", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--variance", type=float)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.draws < 1:
        parser.error("Use positive batch-size and draws.")
    if args.variance is not None and not 0 < args.variance < 1:
        parser.error("Use a variance between zero and one.")

    from experiments.deepmind.experiment import configure_runtime
    from experiments.deepmind.utils import read_checkpoint

    configure_runtime(args)
    import jax
    import jax.numpy as jnp
    import jax.random as jr
    import numpy as np

    from experiments.deepmind.setup import setup
    from rp_slac.utils.window import causal_windows

    saved = read_checkpoint(args.run)
    cfg = argparse.Namespace(**saved["config"])
    if cfg.kernel != "ramp-lstm":
        parser.error("Supply a RAMP-LSTM checkpoint.")
    params = saved["params"]
    replay = saved["replay"]
    variance = cfg.conditioning_variance if args.variance is None else args.variance
    key, sample_key = jr.split(jr.PRNGKey(args.seed))
    obs, actions, *_ = replay.sample(sample_key, args.batch_size, cfg.T)
    # Only the encoder, forward messages and critic are needed. Reuse stored
    # weights directly. No simulator, reward reference or optimiser is required.
    config, fe, control = setup(
        kernel=cfg.kernel, latent_dim=cfg.D, action_dim=actions.shape[-1],
        sequence_length=cfg.T, actor_history=cfg.actor_history,
        latent_history=cfg.latent_history, critic_memory=getattr(cfg, "critic_memory", False),
        lstm_hidden=cfg.lstm_hidden, hidden_dims=tuple(cfg.hidden_dims),
        message_dims=tuple(cfg.message_dims), message_network=cfg.message_network,
        base_depth=cfg.base_depth, constant_cov=cfg.constant_cov,
        observation_shape=obs.shape[2:], conditioning_variance=variance,
        initial_steps=cfg.initial_collection, capacity=cfg.capacity,
    )
    fe.configure(config)
    control.configure(config)
    weights = {k: params[k] for k in ("rpm", "prior", "critic")}

    def readout(weights, obs, actions, key, mode):
        z, _, h = fe.infer_with_memory(weights, obs, actions, key, mode)
        state = control._critic_state(causal_windows(z, config.latent_history), -2, h)
        q1, q2 = control.vmapped_latest_critic(weights["critic"], state, actions[:, -1])
        return z[:, -2], h[:, -2], jnp.minimum(q1, q2)

    infer = jax.jit(readout, static_argnames=("mode",))
    report = dict(completed=saved["completed"], variance=variance, windows=len(obs), draws=args.draws)
    for mode in ("mean", "independent", "conditioned"):
        draws = [
            infer(weights, obs, actions, k, mode)
            for k in jr.split(key, args.draws if mode != "mean" else 1)
        ]
        z, h, q = (np.stack(x) for x in zip(*draws))
        report[mode] = dict(
            mean_z_norm=float(np.linalg.norm(z, axis=-1).mean()),
            mean_h_norm=float(np.linalg.norm(h, axis=-1).mean()),
            mean_min_q=float(q.mean()),
            within_window_q_sd=float(q.std(axis=0).mean()),
            between_window_q_sd=float(q.mean(axis=0).std()),
        )
    print(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    main()
