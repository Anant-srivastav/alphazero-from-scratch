"""Train the network by self-play.

    python3 train.py --iterations 40

Each iteration: play games against itself with MCTS, add the positions to the
replay buffer, train on random batches from the buffer, save a checkpoint.
Run it again with the same --run directory to continue where it stopped.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from az.arena import play_match
from az.net import NetEvaluator, PolicyValueNet, best_device, save_checkpoint
from az.players import AlphaBetaPlayer, MCTSPlayer, RolloutEvaluator
from az.selfplay import ReplayBuffer, play_games


def train_steps(model, optimizer, buffer, steps, batch_size, rng, device):
    model.train()
    policy_losses, value_losses = [], []
    for _ in range(steps):
        planes, pi, z = buffer.sample(batch_size, rng)
        planes = torch.from_numpy(planes).to(device)
        pi = torch.from_numpy(pi).to(device)
        z = torch.from_numpy(z).to(device)
        logits, value = model(planes)
        policy_loss = -(pi * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        value_loss = F.mse_loss(value, z)
        optimizer.zero_grad()
        (policy_loss + value_loss).backward()
        optimizer.step()
        policy_losses.append(policy_loss.item())
        value_losses.append(value_loss.item())
    model.eval()
    return float(np.mean(policy_losses)), float(np.mean(value_losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/main", help="directory for checkpoints and logs")
    ap.add_argument("--iterations", type=int, default=40)
    ap.add_argument("--games", type=int, default=256, help="self-play games per iteration")
    ap.add_argument("--sims", type=int, default=100, help="MCTS simulations per move")
    ap.add_argument("--train-steps", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--buffer", type=int, default=200_000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-games", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    device = best_device()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    model = PolicyValueNet(args.channels, args.blocks).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    buffer = ReplayBuffer(args.buffer)
    start = 0

    latest = run / "latest.pt"
    if latest.exists():
        data = torch.load(latest, map_location=device, weights_only=True)
        model.load_state_dict(data["state"])
        optimizer.load_state_dict(data["optimizer"])
        start = data["iteration"]
        buffer.load(run / "buffer.npz")
        rng = np.random.default_rng(args.seed + start)
        print(f"resumed at iteration {start} with {buffer.size} positions in the buffer")

    evaluate = NetEvaluator(model, device)
    baselines = [
        MCTSPlayer(RolloutEvaluator(seed=1), 200, "mcts-rollout-200", c_puct=1.4, seed=1),
        AlphaBetaPlayer(depth=4, seed=1),
    ]
    print(f"device {device}, {sum(p.numel() for p in model.parameters()):,} parameters")

    for it in range(start + 1, args.iterations + 1):
        t0 = time.time()
        examples, stats = play_games(evaluate, args.games, args.sims, rng)
        buffer.add(examples)
        t1 = time.time()
        policy_loss, value_loss = train_steps(
            model, optimizer, buffer, args.train_steps, args.batch_size, rng, device
        )
        t2 = time.time()

        record = {
            "iteration": it, **stats, "buffer": buffer.size,
            "policy_loss": policy_loss, "value_loss": value_loss,
            "selfplay_seconds": t1 - t0, "train_seconds": t2 - t1,
        }
        if it % args.eval_every == 0 or it == args.iterations:
            me = MCTSPlayer(evaluate, args.sims, "net", seed=it)
            for base in baselines:
                w, d, l = play_match(me, base, args.eval_games, rng)
                record[f"vs_{base.name}"] = [w, d, l]
            record["eval_seconds"] = time.time() - t2
            save_checkpoint(run / f"iter_{it:04d}.pt", model, iteration=it)

        save_checkpoint(latest, model, iteration=it, optimizer=optimizer.state_dict())
        buffer.save(run / "buffer.npz")
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        extra = "  ".join(f"{k}={v}" for k, v in record.items() if k.startswith("vs_"))
        print(
            f"iter {it:3d}  len {stats['mean_length']:.1f}  p1 {stats['first_player_wins']:.2f}  "
            f"draw {stats['draws']:.2f}  loss p {policy_loss:.3f} v {value_loss:.3f}  "
            f"selfplay {t1 - t0:.0f}s train {t2 - t1:.0f}s  {extra}",
            flush=True,
        )


if __name__ == "__main__":
    main()
