# Build log

Problems met while building this, how each was found, and what was done.

## 1. Search tests passed on the first try, so they were checked

- All MCTS tests passed as soon as they were written. A test that has never failed might
  not be able to.
- **Check:** flipped the sign in `backup()` on purpose (so a win for one side counts as a
  win for the other). 2 tests failed: "takes immediate win" and "blocks immediate loss".
  The sign was restored.

## 2. The exact solver hung the benchmark

- **Symptom:** `solver_eval.py` with only 60 positions did not finish in 10 minutes.
- **How it was found:** timed the solver alone, by number of stones on the board. Median
  times were fine, but the worst case was not: at 14 stones one position took 60 s, at
  12 stones the median was already 3.9 s.
- **Cause:** the solver is plain alpha-beta with a table. Its cost grows very quickly with
  the number of empty cells, and a few balanced positions are far harder than the rest.
- **Fix:** (a) forced-move pruning: if the opponent threatens to win next move, only the
  blocking move is searched, and two threats are an immediate loss; (b) benchmark
  positions have 16 to 28 stones (median 0.15 s, worst 3.3 s at 16 stones).
- **Limit this leaves:** the benchmark against perfect play covers the middle and end of
  the game, not the opening.

## 3. A GPU out-of-memory error during the training run

- **Symptom:** three times in the first 40 iterations (first between iterations 13 and 14)
  the training log shows
  `Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)` from Metal, with the
  note that the operations in that batch "may not have completed". Training carried on.
- **Cause:** the Mac was short of memory (over 20 GB of swap in use by other programs),
  and tests and benchmarks were being run next to the training job.
- **What it means:** each time, one batch of network outputs may have been wrong. If it
  was a self-play batch, a handful of search evaluations were noise, which MCTS tolerates.
  The losses before and after are in line with each other, and the final weights contain
  no NaN or infinite values.
- **What was done:** nothing heavy was run next to training after that. Iterations 41 to
  120 ran with no such error. The run was not restarted, so the first 40 iterations are
  not guaranteed clean.

## 4. A speed-up that was not one: padding batches to fixed sizes

- **Symptom:** the first training iteration took 81 s of self-play and the second 35 s,
  with the process using under 20% of a CPU core. Every search round sends a batch of a
  different size to the GPU.
- **Guess:** PyTorch's Metal backend prepares code for each new input shape, so padding
  every batch to a power of two would avoid that cost. The padding was written.
- **Measurement (300 calls, batch sizes 1 to 256 at random, idle machine):** unpadded
  batches cost 24.3 ms per call the first time each size is seen and 7.0 ms after that.
  Padded batches cost 10.4 ms per call from the start, because they are larger.
- **Conclusion:** the guess about first-use cost was right, and it fits the slow first
  iteration (the machine was also busy, so that is not proven). But there are at most 256 sizes, so the cost is paid once, early; after that
  padding is slower. Self-play time per iteration was the same with and without it
  (median 45 s and 43 s). The padding was removed.
- **Lesson:** the same one as in the earlier projects. Measure the thing before keeping
  the optimisation.

## 5. The value check in the benchmark could not fail

- **Symptom:** the first version of `solver_eval.py` reported "the value output has the
  right sign on 85% of 442 won/lost positions".
- **Cause:** it only looked at positions where the choice of move matters. In a lost
  position every move loses, so no lost position was in the set: all 442 were wins for
  the player to move. A network that always says "I am winning" would have scored 100%.
- **Fix:** the value output is now checked on every solved position, with won and lost
  positions reported separately: 88.1% right on 622 won positions, 71.8% on 451 lost ones.
  The network is noticeably too optimistic about lost positions.
