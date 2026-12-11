# AlphaZero From Scratch: Four-in-a-Row

A program that learns four-in-a-row (7 columns, 6 rows) with no human games and no
hand-written strategy. It starts from random play, plays against itself, and trains a
neural network on its own games, following the AlphaZero method.

After 120 training iterations (30,720 self-play games, about 2.2 hours of self-play on an
Apple M4 Pro) the network with a 100-simulation search:

- beats a classic depth-8 alpha-beta search 31 games to 4, with 5 draws;
- rates about 200 Elo above that search and about 1040 above random play;
- picks a move that keeps the best possible result in 89.0% of 500 exactly solved
  positions (91.8% with 400 simulations; depth-8 alpha-beta gets 89.6%).

![Elo during training](assets/elo.png)

## What is in it

| Part | File | What it does |
|---|---|---|
| Game | `az/game.py` | Board as two 49-bit integers; a win check is 8 shifts and ANDs |
| Search | `az/mcts.py` | Monte Carlo tree search with the PUCT rule, run over many games at once so the network sees large batches |
| Network | `az/net.py` | Residual convolutional network (5 blocks, 64 channels, 471k parameters) with a policy output and a value output |
| Self-play | `az/selfplay.py` | Plays 256 games at a time, stores (position, search result, game result), replay buffer with mirror augmentation |
| Baselines | `az/players.py` | Random play, MCTS with random rollouts, alpha-beta search with a hand-written evaluation |
| Arena | `az/arena.py` | Matches from random openings with sides swapped, and a maximum-likelihood Elo fit |
| Solver | `az/solver.py` | Exact result of a position with perfect play, used as ground truth |
| Web page | `serve.py`, `web/index.html` | Play against the network and see what its search looked at |

The network and optimiser use PyTorch. Everything else (game, search, self-play,
baselines, rating, solver) is written by hand in Python and NumPy.

## Run it

```bash
python3 -m unittest discover -s tests -t .     # 37 tests
python3 train.py --iterations 120              # train (resumes if stopped)
python3 evaluate.py --every 3                  # Elo tournament
python3 solver_eval.py                         # score against perfect play
python3 serve.py                               # play it at http://localhost:8010
```

Needs Python 3.10+, `torch`, `numpy`, `matplotlib`, `fastapi` and `uvicorn`.

## How it works

1. **Search.** To choose a move, the program runs 100 simulations. Each one walks down
   the tree of moves, at every step picking the move with the best mix of "has done well
   so far" and "the network likes it and it is little explored" (the PUCT rule). At a new
   position it asks the network for a move distribution and a value, and passes the value
   back up the path, flipping its sign at each step because the players alternate.
2. **Self-play.** The program plays itself using that search. Random noise is mixed into
   the network's move preferences at the root, and the first 12 stones are chosen in
   proportion to visit counts, so that games differ.
3. **Training.** Every position becomes an example. The policy output is trained towards
   the search's visit distribution (the search is better than the raw network, so this
   improves it), and the value output towards the final result of the game.
4. Repeat. A better network makes a better search, which makes better training data.

Settings for the reported run: 256 games per iteration, 100 simulations per move, 60
training steps of batch 512 per iteration, AdamW (learning rate 0.001, weight decay
0.0001), replay buffer of the last 200,000 positions.

## Results

All numbers were measured on an Apple M4 Pro with PyTorch 2.13 on the GPU (MPS), from
the checkpoint at iteration 120 unless stated.

### Elo ratings

Each pairing is 40 games from random two-stone openings, each opening played twice with
sides swapped. Network players use 100 simulations per move. Random play is fixed at 0.

| Player | Elo |
|---|---|
| Network, iteration 120 | 1042 |
| Network, iteration 105 | 998 |
| Network, iteration 75 | 982 |
| Network, iteration 60 | 982 |
| Network, iteration 90 | 964 |
| Network, iteration 45 | 878 |
| Network, iteration 30 | 856 |
| Alpha-beta, depth 8 | 841 |
| Network, iteration 120, no search (policy output only) | 815 |
| Alpha-beta, depth 6 | 791 |
| Network, iteration 15 | 773 |
| Alpha-beta, depth 4 | 742 |
| MCTS with random rollouts, 1000 simulations | 674 |
| Alpha-beta, depth 2 | 674 |
| MCTS with random rollouts, 200 simulations | 479 |
| Random | 0 |

With 40 games per pairing, a single match result is uncertain by roughly ±50 Elo, so
small differences between neighbouring checkpoints (iterations 60 to 105) are noise. The
rise from iteration 15 to 60 and the gap to the baselines are not.

Final network (100 simulations) against each baseline, as wins-draws-losses:

| Opponent | Result |
|---|---|
| Random | 40-0-0 |
| MCTS rollouts, 200 | 38-1-1 |
| MCTS rollouts, 1000 | 33-0-7 |
| Alpha-beta depth 2 | 35-3-2 |
| Alpha-beta depth 4 | 32-5-3 |
| Alpha-beta depth 6 | 28-6-6 |
| Alpha-beta depth 8 | 31-5-4 |
| Itself with no search | 28-9-3 |

The network with no search at all, playing its policy output's top move, is about level
with depth-6 alpha-beta.

### Against perfect play

500 positions with 16 to 28 stones, each solved exactly, in which at least one legal move
is worse than the best one. A move counts as right if it keeps the best possible result.

| Player | Right moves |
|---|---|
| Random | 40.8% |
| MCTS rollouts, 1000 | 86.6% |
| Alpha-beta depth 4 | 86.8% |
| Alpha-beta depth 8 | 89.6% |
| Network, no search | 79.2% |
| Network + 100 simulations | 89.0% |
| Network + 400 simulations | 91.8% |

With 500 positions the uncertainty is about ±1.4 points, so on this test the network
with search is level with depth-8 alpha-beta, not clearly better, even though it wins
the head-to-head match 31-4. The two tests measure different things: 442 of the 500
positions are already winning for the player to move, and they come from weak play, so
they mostly test finishing a won game, which a deep tactical search does well.

The value output alone, checked on every solved position: right sign on 88.1% of 622 won
positions and 71.8% of 451 lost positions. It is too optimistic about lost positions.

### Training curves

![Training curves](assets/training.png)

Both losses fall until about iteration 75 and then rise, while playing strength does not
drop. At the same point self-play changes: draws fall from 49% (iterations 61-75) to 13%
(iterations 91-105), and the first player's share of wins rises from 32% to 70%. One
reading is that the network found stronger first-player lines (four-in-a-row is a known
first-player win with perfect play), which changed the kind of positions in the replay
buffer. This was not tested.

## Limits

- **Not a perfect player.** It still loses games to depth-8 alpha-beta and gets about
  one in ten of the solved positions wrong. A longer run, a larger network or more
  simulations would be the next things to try.
- **Small samples.** 40 games per pairing and one training run with one seed. Nothing
  here shows how much results vary between runs.
- **The perfect-play test skips the opening.** The solver is too slow for positions with
  fewer than 16 stones.
- **The training run was not clean.** The GPU reported an out-of-memory error three times
  during the first 40 iterations, on a machine that was short of memory. Each may have
  corrupted one batch of network outputs. See `LOG.md`, entry 3.
- **Speed.** The tree search is plain Python. Self-play ran at about 235 games per
  minute on a shared machine; a compiled search would be much faster.

`LOG.md` records the problems met while building this and how each was found.
