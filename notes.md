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

## 1 Jan 2027: the research part starts

**Question:** Can a racing drone learn when to trust its memory of the wind, and when to doubt it?

**Main idea:** A drone that is certain flies fast. An uncertain one flies carefully.
Memory should make it certain again. What happens when that certainty is wrong?

### Experiment 1: does knowing the wind help?

**Wind:** 3 clumps per race, each 3 m wide, at random places along Track B (about 48% of the track).
Random direction, push of 20-40% of the drone's weight. The wind stays the same for the whole race.

**Drones:** both start from race_b_v2 (3.6M) and train for 2M steps, seed 0.
- Blind: doesn't know the wind
- Told: gets the push at 0, 0.5, 1 and 2 m ahead. It only gets what a perfect memory could know

**My prediction (before the test, after seeing the training numbers):** told wins by more than 5%

**Result on 50 new races, same wind for both:**

| | Blind | Told |
|---|---|---|
| Laps in 30 s | 1.38 | 3.77 |
| Crashed | 41/50 | 24/50 |
| Lap time | 5.06 s | 4.72 s |

**What it means:** knowing the wind helps a lot, by crashing less and flying faster.
Only one seed, so repeat with 5 seeds for the paper.

**Problem:** blind crashes after about 1.4 laps, so a memory drone wouldn't get to use its memory.

### Experiment 1b: can blind be improved without memory?

Three ways to train blind, same test (50 new races):

| | Crashed | Finished lap 1 | Lap time | Laps in 30 s |
|---|---|---|---|---|
| 2M steps | 41/50 | not measured | 5.06 s | 1.38 |
| 10M steps (best checkpoint: 3.9M) | 40/50 | 19/50 | 4.76 s | 1.81 |
| 2M steps, gamma 0.998 (looks 5 s ahead, not 1 s) | 40/50 | 15/50 | 5.16 s | 1.46 |

- More practice didn't help
- Looking further ahead made it slower, but not safer
- **My conclusion:** blind doesn't lack practice, it lacks information. It can't feel the wind
- **Possible reason (not checked yet):** it's like a P controller with no I term. It only reacts to where
  it is now, so a steady push leaves it off to one side. `crash_check.py` can test this
- Only one seed each

### Next: the memory drone (plan)
- action = what blind would do + a correction from memory
- Starts from the 10M blind drone. The correction starts at zero, so at first it flies exactly like blind
- New inputs: its x and y position, so it can remember where the wind was
- Training races of 5 laps (25 s)
- Expect: lap 1, it feels the push and crashes less than blind. Lap 2 onwards, it corrects before the wind arrives
- Also train told for 10M steps, to see the best that memory could reach