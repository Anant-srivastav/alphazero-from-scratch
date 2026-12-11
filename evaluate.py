"""Rate the saved checkpoints against fixed baseline players.

    python3 evaluate.py --run runs/main

Plays matches, fits Elo ratings (random play = 0), prints a table, and writes
`<run>/tournament.json` and `assets/elo.png`.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from az.arena import fit_elo, play_match
from az.net import NetEvaluator, best_device, load_checkpoint
from az.players import AlphaBetaPlayer, MCTSPlayer, PolicyPlayer, RandomPlayer, RolloutEvaluator


def plot(run):
    """Draw assets/elo.png from the saved tournament results."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads((run / "tournament.json").read_text())
    ratings = data["ratings"]
    nets = sorted(
        (int(name[len("net-iter"):]), r) for name, r in ratings.items()
        if name.startswith("net-iter") and name[len("net-iter"):].isdigit()
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([i for i, _ in nets], [r for _, r in nets], "o-", color="#1f6feb",
            label=f"network + MCTS ({data['sims']} simulations)")
    # Baselines as dashed lines; ones with nearly equal ratings share a label.
    baselines = sorted((r, name) for name, r in ratings.items()
                       if not name.startswith("net-") and name != "random")
    groups = []
    for r, name in baselines:
        if groups and r - groups[-1][0] < 15:
            groups[-1][1].append(name)
        else:
            groups.append((r, [name]))
        ax.axhline(r, color="#888", lw=0.8, ls="--")
    for r, names in groups:
        ax.text(nets[-1][0] * 1.04, r, " / ".join(names), va="bottom", fontsize=8, color="#444")
    ax.set_xlabel("training iteration")
    ax.set_ylabel("Elo (random play = 0)")
    ax.set_title("Playing strength during self-play training")
    ax.legend(loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, nets[-1][0] * 1.4)
    Path("assets").mkdir(exist_ok=True)
    fig.savefig("assets/elo.png", dpi=150, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/main")
    ap.add_argument("--games", type=int, default=40, help="games per pairing")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--every", type=int, default=1, help="use every n-th saved checkpoint")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--plot-only", action="store_true", help="redraw the plot from saved results")
    args = ap.parse_args()

    run = Path(args.run)
    if args.plot_only:
        plot(run)
        return
    device = best_device()
    rng = np.random.default_rng(args.seed)

    baselines = [
        RandomPlayer(seed=2),
        MCTSPlayer(RolloutEvaluator(seed=2), 200, "mcts-rollout-200", c_puct=1.4, seed=2),
        MCTSPlayer(RolloutEvaluator(seed=3), 1000, "mcts-rollout-1000", c_puct=1.4, seed=3),
        AlphaBetaPlayer(2, seed=2),
        AlphaBetaPlayer(4, seed=2),
        AlphaBetaPlayer(6, seed=2),
        AlphaBetaPlayer(8, seed=2),
    ]

    paths = sorted(run.glob("iter_*.pt"))
    paths = [p for k, p in enumerate(paths) if (len(paths) - 1 - k) % args.every == 0]
    nets, iterations = [], []
    for path in paths:
        model, data = load_checkpoint(path, device)
        evaluate = NetEvaluator(model, device)
        nets.append(MCTSPlayer(evaluate, args.sims, f"net-iter{data['iteration']}", seed=data["iteration"]))
        iterations.append(data["iteration"])
    # The last network with no search at all: it plays its policy's top move.
    policy_only = PolicyPlayer(evaluate, f"net-iter{iterations[-1]}-no-search")

    players = baselines + nets + [policy_only]
    index = {p.name: k for k, p in enumerate(players)}
    pairings = []
    for a in range(len(baselines)):
        for b in range(a + 1, len(baselines)):
            pairings.append((baselines[a], baselines[b]))
    for k, net in enumerate(nets):
        pairings += [(net, base) for base in baselines]
        if k + 1 < len(nets):
            pairings.append((nets[k + 1], net))
    pairings += [(policy_only, base) for base in baselines] + [(nets[-1], policy_only)]

    results, matches = [], []
    for a, b in pairings:
        t0 = time.time()
        w, d, l = play_match(a, b, args.games, rng)
        results.append((index[a.name], index[b.name], w + d / 2, args.games))
        matches.append({"a": a.name, "b": b.name, "wins": w, "draws": d, "losses": l})
        print(f"{a.name:>24} vs {b.name:<20} +{w} ={d} -{l}   ({time.time() - t0:.0f}s)", flush=True)

    ratings = fit_elo(len(players), results, anchor=index["random"])
    table = sorted(zip(ratings, [p.name for p in players]), reverse=True)
    print("\nElo (random = 0)")
    for rating, name in table:
        print(f"{rating:7.0f}  {name}")

    out = {
        "games_per_pairing": args.games,
        "sims": args.sims,
        "ratings": {name: round(float(r), 1) for r, name in table},
        "matches": matches,
    }
    (run / "tournament.json").write_text(json.dumps(out, indent=1))

    plot(run)


if __name__ == "__main__":
    main()
