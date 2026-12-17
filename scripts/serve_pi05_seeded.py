"""openpi policy server whose noise is fixed per query. Run it inside openpi's own environment:

  cd openpi && uv run python /path/to/IROS-SpeedVLA/scripts/serve_pi05_seeded.py --port 8000

A request may carry retime_seed = [seed, query index]; the noise key is then fold_in(key(seed), query index), whatever ran before.
JAX checkpoints only. Written against openpi 15a9616 (Policy.infer splits self._rng)."""
import argparse
import logging

import numpy as np


class SeededPolicy:
    def __init__(self, policy):
        if getattr(policy, '_is_pytorch_model', False):
            raise ValueError('seeding works with JAX checkpoints only')
        self.policy = policy

    @property
    def metadata(self):
        return self.policy.metadata

    def infer(self, obs):
        import jax
        obs = dict(obs)
        seed = obs.pop('retime_seed', None)
        if seed is not None:
            s, q = (int(v) for v in np.asarray(seed))
            self.policy._rng = jax.random.fold_in(jax.random.key(s), q)
        return self.policy.infer(obs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='pi05_libero'); ap.add_argument('--checkpoint', default='gs://openpi-assets/checkpoints/pi05_libero')
    ap.add_argument('--port', type=int, default=8000)
    a = ap.parse_args()
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server
    from openpi.training import config
    policy = SeededPolicy(policy_config.create_trained_policy(config.get_config(a.config), a.checkpoint))
    websocket_policy_server.WebsocketPolicyServer(policy=policy, host='0.0.0.0', port=a.port, metadata=policy.metadata).serve_forever()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, force=True)
    main()
