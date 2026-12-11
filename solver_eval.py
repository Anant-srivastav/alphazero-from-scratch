"""Score players against perfect play.

    python3 solver_eval.py --run runs/main

Generates mid-game positions, solves each one exactly, and keeps those where
the choice of move matters (some legal move is worse than the best one). For
each player it reports how often the chosen move keeps the best achievable
result. Also reports how often the network's value output has the right sign
on all solved positions that are a forced win or a forced loss.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from az.game import Board
from az.net import NetEvaluator, best_device, load_checkpoint
from az.players import AlphaBetaPlayer, MCTSPlayer, PolicyPlayer, RandomPlayer, RolloutEvaluator
from az.solver import move_values


def generate_positions(n, seed, min_stones=16, max_stones=28):
    """Positions from games where each move is random or a shallow search, half each.
    They have 16 to 28 stones: with fewer, the exact solver takes too long."""
    rng = random.Random(seed)
    helper = AlphaBetaPlayer(2, seed=seed)
    table = {}
    positions, solved, seen = [], [], set()
    while len(positions) < n:
        board = Board()
        target = rng.randint(min_stones, max_stones)
        while board.moves < target and board.terminal_value() is None:
            if rng.random() < 0.5:
                col = rng.choice(board.legal_moves())
            else:
                col = helper.choose_moves([board])[0]
            board = board.play(col)
        if board.terminal_value() is not None or board.key() in seen:
            continue
        seen.add(board.key())
        values = move_values(board, table)
        solved.append((board, max(values.values())))
        if len(set(values.values())) > 1:  # the move matters
            positions.append((board, values))
    return positions, solved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/main")
    ap.add_argument("--positions", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    run = Path(args.run)
    device = best_device()
    model, data = load_checkpoint(run / "latest.pt", device)
    evaluate = NetEvaluator(model, device)

    positions, solved = generate_positions(args.positions, args.seed)
    boards = [b for b, _ in positions]
    best = [max(v.values()) for _, v in positions]
    print(f"{len(boards)} positions where the move matters "
          f"(to move: {best.count(1)} winning, {best.count(0)} drawing, {best.count(-1)} losing)")

    players = [
        RandomPlayer(seed=4),
        MCTSPlayer(RolloutEvaluator(seed=4), 1000, "mcts-rollout-1000", c_puct=1.4, seed=4),
        AlphaBetaPlayer(4, seed=4),
        AlphaBetaPlayer(8, seed=4),
        PolicyPlayer(evaluate, "network, no search"),
        MCTSPlayer(evaluate, 100, "network + MCTS 100", seed=4),
        MCTSPlayer(evaluate, 400, "network + MCTS 400", seed=4),
    ]
    results = {}
    for player in players:
        moves = player.choose_moves(boards)
        correct = sum(values[m] == top for m, (_, values), top in zip(moves, positions, best))
        results[player.name] = correct / len(boards)
        print(f"{player.name:>22}: {100 * correct / len(boards):5.1f}% best moves", flush=True)

    # The value output is checked on every solved position, including those where
    # the move does not matter (all lost positions are of that kind).
    _, net_values = evaluate([b for b, _ in solved])
    value_check = {}
    for truth, label in ((1, "won"), (-1, "lost")):
        vals = [v for v, (_, top) in zip(net_values, solved) if top == truth]
        ok = sum(np.sign(v) == truth for v in vals) / len(vals)
        value_check[label] = {"positions": len(vals), "right_sign": float(ok)}
        print(f"value output has the right sign on {100 * ok:.1f}% of {len(vals)} {label} positions")
    drawn = [abs(float(v)) for v, (_, top) in zip(net_values, solved) if top == 0]
    value_check["drawn"] = {"positions": len(drawn), "mean_abs_value": float(np.mean(drawn))}
    print(f"mean |value| on {len(drawn)} drawn positions: {np.mean(drawn):.2f}")

    out = {"iteration": data["iteration"], "positions": len(boards), "best_move_rate": results,
           "value_check": value_check}
    (run / "solver_eval.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
