# Drone racing notes

## Hover

### hover_v1 (27 Dec 2026)
- Setup: sharpness 2, 1M steps, 8 envs, 10 s episodes
- Result: 20/20 passed the 60 s test, average error 0.2 cm, no crashes
- Learned: no slow drift, so longer episodes and sharpness 5 aren't needed
- Not tested: wind, sensor noise