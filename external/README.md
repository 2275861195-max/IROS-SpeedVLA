# Upstream Benchmarks & Policies (`external/`)

This directory is intentionally kept empty in Git so `IROS-SpeedVLA` stays lightweight and fast to clone.
Run the setup script on the GPU server to clone all verified upstream benchmark and policy repositories:

```bash
bash scripts/setup_repos.sh
```

See [`configs/repos.yaml`](../configs/repos.yaml) for the exact repository URLs, pinned commits, and checkpoint IDs:
- Benchmarks: `LIBERO`, `robocasa`, `robocasa-leaderboard`
- Policies: `openpi` (pi0.5), `FastWAM`, `Isaac-GR00T` (GR00T-N1.5/1.7), `robocasa-openpi`
