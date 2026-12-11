"""Self-play: the network plays itself and every position becomes a training example."""

import numpy as np

from .game import COLS, Board, encode_batch
from .mcts import Node, search


def play_games(evaluate, n_games, n_sims, rng, temp_moves=12, c_puct=1.5):
    """Play `n_games` games at once. Returns (examples, stats).

    Each example is (board, pi, z): the position, the MCTS visit distribution
    over the 7 columns, and the final result for the player to move there
    (+1 win, 0 draw, -1 loss).

    For the first `temp_moves` stones of a game the move is drawn in proportion
    to visit counts, which gives varied openings; after that the most visited
    move is played.
    """
    boards = [Board() for _ in range(n_games)]
    histories = [[] for _ in range(n_games)]
    active = list(range(n_games))
    examples = []
    lengths, first_wins, draws = [], 0, 0

    while active:
        roots = [Node(boards[i]) for i in active]
        search(roots, evaluate, n_sims, c_puct, noise_rng=rng)
        still_active = []
        for i, root in zip(active, roots):
            counts = root.visit_counts()
            pi = counts / counts.sum()
            board = boards[i]
            histories[i].append((board, pi))
            if board.moves < temp_moves:
                col = int(rng.choice(COLS, p=pi))
            else:
                col = int(rng.choice(np.flatnonzero(counts == counts.max())))
            board = board.play(col)
            boards[i] = board
            value = board.terminal_value()
            if value is None:
                still_active.append(i)
                continue
            # `value` is for the player to move in the final position, so the
            # player who made the last move gets -value, and it alternates back.
            z = -value
            for past_board, past_pi in reversed(histories[i]):
                examples.append((past_board, past_pi, z))
                z = -z
            lengths.append(board.moves)
            if value == 0:
                draws += 1
            elif board.moves % 2 == 1:
                first_wins += 1
        active = still_active

    stats = {
        "games": n_games,
        "positions": len(examples),
        "mean_length": float(np.mean(lengths)),
        "first_player_wins": first_wins / n_games,
        "draws": draws / n_games,
    }
    return examples, stats


class ReplayBuffer:
    """Keeps the most recent `capacity` training examples."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.planes = np.zeros((capacity, 2, 6, 7), dtype=np.uint8)
        self.pi = np.zeros((capacity, COLS), dtype=np.float32)
        self.z = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.next = 0

    def add(self, examples):
        if not examples:
            return
        planes = encode_batch([b for b, _, _ in examples]).astype(np.uint8)
        for k, (_, pi, z) in enumerate(examples):
            j = self.next
            self.planes[j] = planes[k]
            self.pi[j] = pi
            self.z[j] = z
            self.next = (j + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        """A random batch. Each example is mirrored left to right half the time,
        which is valid because the game is symmetric."""
        idx = rng.integers(0, self.size, size=batch_size)
        planes = self.planes[idx].astype(np.float32)
        pi = self.pi[idx].copy()
        flip = rng.random(batch_size) < 0.5
        planes[flip] = planes[flip][:, :, :, ::-1]
        pi[flip] = pi[flip][:, ::-1]
        return planes, pi, self.z[idx]

    def save(self, path):
        np.savez_compressed(
            path, planes=self.planes[: self.size], pi=self.pi[: self.size], z=self.z[: self.size],
            next=self.next,
        )

    def load(self, path):
        data = np.load(path)
        n = len(data["z"])
        self.planes[:n], self.pi[:n], self.z[:n] = data["planes"], data["pi"], data["z"]
        self.size, self.next = n, int(data["next"])
