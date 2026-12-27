# Drone racing notes

## Hover

### hover_v1 (27 Dec 2026)
- Setup: sharpness 2, 1M steps, 8 envs, 10 s episodes
- Result: 20/20 passed the 60 s test, average error 0.2 cm, no crashes
- Learned: no slow drift, so longer episodes and sharpness 5 aren't needed
- Throw test (random speed and spin at the start): 18/20, 2 early crashes. It never trained on throws
- Not tested: wind, sensor noise

## Racing (no wind)
- Reward: 10 x progress, +5 per ring, -10 for a crash
- Motor delay 0.07 s, max thrust 2 x weight
- Ring check uses the exact crossing point, not the position after the step
- Test: 20 flights per model, up to 15 s each

### race_a_v1 (Track A, 4 rings, 2M steps, 27 Dec 2026)
- Fastest good model: 2.0M steps, 4/20