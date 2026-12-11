"""Monte Carlo tree search with the PUCT rule, as in AlphaZero.

The search runs over many independent trees at once. In each round every tree
walks down to one leaf, all leaves are sent to the evaluator as a single batch,
and the results are backed up. This keeps the neural network busy with large
batches even though the tree code is plain Python.

An evaluator is any callable `evaluate(boards) -> (priors, values)` where
`priors` has shape (n, 7) (a probability for every column; illegal columns are
ignored) and `values` has shape (n,), each in [-1, 1] from the point of view of
the player to move.
"""

import math

import numpy as np

from .game import COLS


class Node:
    __slots__ = ("board", "value", "legal", "P", "N", "W", "children")

    def __init__(self, board):
        self.board = board
        self.value = board.terminal_value()  # None while the game is still going
        self.legal = None
        self.P = None  # prior per legal move; None until the node is expanded
        self.N = None  # visit count per legal move
        self.W = None  # total value per legal move, for the player to move here
        self.children = None

    def expand(self, priors):
        legal = self.board.legal_moves()
        p = [max(float(priors[c]), 0.0) for c in legal]
        total = sum(p)
        k = len(legal)
        self.legal = legal
        self.P = [x / total for x in p] if total > 0 else [1.0 / k] * k
        self.N = [0] * k
        self.W = [0.0] * k
        self.children = [None] * k

    def visit_counts(self):
        """Visit counts as a length-7 array (zero for illegal columns)."""
        counts = np.zeros(COLS, dtype=np.float32)
        for col, n in zip(self.legal, self.N):
            counts[col] = n
        return counts

    def root_value(self):
        """Average value of the search, for the player to move."""
        n = sum(self.N)
        return sum(self.W) / n if n else 0.0


def select_leaf(root, c_puct):
    """Walk from the root to a node that is unexpanded or terminal.
    Returns the path of (node, move index) pairs and the leaf."""
    node = root
    path = []
    while node.P is not None:
        N, W, P = node.N, node.W, node.P
        scale = c_puct * math.sqrt(sum(N) + 1)
        best_score, best_i = -math.inf, 0
        for i in range(len(P)):
            n = N[i]
            score = (W[i] / n if n else 0.0) + scale * P[i] / (1 + n)
            if score > best_score:
                best_score, best_i = score, i
        path.append((node, best_i))
        child = node.children[best_i]
        if child is None:
            child = Node(node.board.play(node.legal[best_i]))
            node.children[best_i] = child
        node = child
    return path, node


def backup(path, value):
    """`value` is from the point of view of the player to move at the leaf."""
    for node, i in reversed(path):
        value = -value
        node.N[i] += 1
        node.W[i] += value


def search(roots, evaluate, n_sims, c_puct=1.5, noise_rng=None, noise_alpha=1.0, noise_eps=0.25):
    """Run `n_sims` simulations in every tree. Roots must not be terminal.
    If `noise_rng` is given, Dirichlet noise is mixed into the root priors."""
    todo = [r for r in roots if r.P is None]
    if todo:
        priors, _ = evaluate([r.board for r in todo])
        for root, p in zip(todo, priors):
            root.expand(p)
    if noise_rng is not None:
        for root in roots:
            noise = noise_rng.dirichlet([noise_alpha] * len(root.P))
            root.P = [(1 - noise_eps) * p + noise_eps * float(n) for p, n in zip(root.P, noise)]

    for _ in range(n_sims):
        pending = []
        for root in roots:
            path, leaf = select_leaf(root, c_puct)
            if leaf.value is not None:
                backup(path, leaf.value)
            else:
                pending.append((path, leaf))
        if pending:
            priors, values = evaluate([leaf.board for _, leaf in pending])
            for (path, leaf), p, v in zip(pending, priors, values):
                leaf.expand(p)
                backup(path, float(v))
