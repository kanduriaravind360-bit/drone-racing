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
- Old test: random starts, up to 15 s
- New test: race start (still, 1 m behind ring 1), 50 flights, up to 30 s

### race_a_v1 (Track A, 4 rings, 2M steps, 27 Dec 2026) - old test
- Fastest good model: 2.0M steps, 4/20 crashed, 2.72 s laps
- Safest: 500k steps, 0/20 crashed, 3.93 s laps
- Learned: gets faster steadily, but crashes jump around between checkpoints
- Flown on Track B: fails almost immediately. It learned the track, not racing in general

### race_b_v1 (Track B, 8 rings, 4M steps, 27 Dec 2026) - old test
- Best: 3.8M steps, 6/20 crashed, 4.62 s laps
- Learned: same crash problem (20/20 at 3.6M, 6/20 at 3.8M)

### race_b_v2 (Track B, 4M steps, learning rate 3e-4 -> 0) - new test
- BEST MODEL: 3.6M steps, 0/50 crashed, 300 laps, average 4.45 s, best 4.43 s
- 1.8M to 3.6M: ten checkpoints in a row with 0/50 crashes
- 3.8M and 4.0M crash 50/50. Gap check on 3.8M: 42 of 50 crashes at ring 7, it cuts too close
- Learned: random starts made our old test look much worse than real racing

### race_b_v3 (Track B, 4M steps, bigger crash penalty) - old test
- 4.0M steps: 7/50 crashed, 5.44 s laps. v2 at 3.4M: 10/50, 4.50 s
- Learned: almost 1 s slower and not needed. Dropped

## Ideas for the paper

### The gap to the ring frame (27 Dec 2026)
- The fastest line passes right at the edge of the ring, so any extra safety gap costs time
- With hidden wind, the drone must leave a bigger gap, because it doesn't know when it will be pushed
- Once it remembers where the wind is, it can go back to the edge everywhere else
- This could be the main reason later laps get faster
- How to measure it: distance from the ring frame when passing, lap 1 vs lap 5
- Not tested yet