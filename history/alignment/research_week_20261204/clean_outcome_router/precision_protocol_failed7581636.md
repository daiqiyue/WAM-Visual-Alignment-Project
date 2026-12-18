# Exact controller warm-up restoration for rejected shard 2

The frozen episode 35 probe reproduced a GPU-only actuator-control difference of 2.22e-16 and a qacc-warmstart difference of 2.88e-16 on both resets. Every other archived digest was exactly equal and a headless twin reproduced all seven. For this shard, allow only these two internal vectors to be restored, using values from a headless twin with exact archived digests, and require both differences below 1e-10. Verify all seven digests after copying. Keep the live renderer RNG states across the auxiliary twin. Do not score or drop an episode if any other field differs.

Preserve the three partial pairs from the failed shard as diagnostics and never count them twice. Requalify that shard uniformly using this exact restoration and the previously qualified same-start first-frame rule. Official clean and Plus deployment stay unchanged.
