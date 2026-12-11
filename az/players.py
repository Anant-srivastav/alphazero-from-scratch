"""Players for the arena. Each has `choose_moves(boards) -> list of columns`,
taking many boards at once so that games can be played in parallel."""

import math
import random

import numpy as np

from .game import COLS, H1, ROWS
from .mcts import Node, search

CENTER_FIRST = [3, 2, 4, 1, 5, 0, 6]


class RandomPlayer:
    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def choose_moves(self, boards):
        return [self.rng.choice(b.legal_moves()) for b in boards]


class RolloutEvaluator:
    """Evaluator with no knowledge: uniform priors, and the value is the result
    of one game of random moves. Used for the plain MCTS baseline."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def __call__(self, boards):
        priors = np.full((len(boards), COLS), 1.0 / COLS, dtype=np.float32)
        values = np.zeros(len(boards), dtype=np.float32)
        for i, board in enumerate(boards):
            sign = 1.0
            b = board
            while True:
                v = b.terminal_value()
                if v is not None:
                    values[i] = sign * v
                    break
                b = b.play(self.rng.choice(b.legal_moves()))
                sign = -sign
        return priors, values


class MCTSPlayer:
    """Picks the most visited move of an MCTS search (ties broken at random)."""

    def __init__(self, evaluate, n_sims, name, c_puct=1.5, seed=0):
        self.evaluate = evaluate
        self.n_sims = n_sims
        self.name = name
        self.c_puct = c_puct
        self.rng = np.random.default_rng(seed)

    def choose_moves(self, boards):
        roots = [Node(b) for b in boards]
        search(roots, self.evaluate, self.n_sims, self.c_puct)
        moves = []
        for root in roots:
            counts = root.visit_counts()
            best = np.flatnonzero(counts == counts.max())
            moves.append(int(self.rng.choice(best)))
        return moves


class PolicyPlayer:
    """Plays the evaluator's most likely move with no search at all."""

    def __init__(self, evaluate, name):
        self.evaluate = evaluate
        self.name = name

    def choose_moves(self, boards):
        priors, _ = self.evaluate(boards)
        moves = []
        for board, p in zip(boards, priors):
            legal = board.legal_moves()
            moves.append(max(legal, key=lambda c: p[c]))
        return moves


def _windows():
    """Bit masks of all 69 lines of four cells."""
    masks = []
    for c in range(COLS):
        for r in range(ROWS):
            for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
                cells = [(c + i * dc, r + i * dr) for i in range(4)]
                if all(0 <= cc < COLS and 0 <= rr < ROWS for cc, rr in cells):
                    masks.append(sum(1 << (cc * H1 + rr) for cc, rr in cells))
    return masks


WINDOWS = _windows()
_WINDOW_SCORE = [0, 1, 4, 16, 0]


def heuristic(board):
    """Static score for the player to move: lines of four that are still open
    for one side count for that side, more when they hold more stones."""
    mine, theirs = board.current, board.current ^ board.mask
    score = 0
    for w in WINDOWS:
        a, b = mine & w, theirs & w
        if a and not b:
            score += _WINDOW_SCORE[a.bit_count()]
        elif b and not a:
            score -= _WINDOW_SCORE[b.bit_count()]
    return score


WIN_SCORE = 10_000


def negamax(board, depth, alpha, beta):
    """Score for the player to move. A win found sooner scores higher."""
    if board.is_full():
        return 0
    for col in CENTER_FIRST:
        if board.can_play(col) and board.is_winning_move(col):
            return WIN_SCORE + depth
    if depth == 0:
        return heuristic(board)
    best = -math.inf
    for col in CENTER_FIRST:
        if board.can_play(col):
            score = -negamax(board.play(col), depth - 1, -beta, -alpha)
            if score > best:
                best = score
                if best > alpha:
                    alpha = best
                    if alpha >= beta:
                        break
    return best


class AlphaBetaPlayer:
    """Classic game-tree search to a fixed depth with a hand-written evaluation."""

    def __init__(self, depth, seed=0):
        self.depth = depth
        self.name = f"alphabeta-d{depth}"
        self.rng = random.Random(seed)

    def choose_moves(self, boards):
        return [self._choose(b) for b in boards]

    def _choose(self, board):
        best_score, best_moves = -math.inf, []
        for col in CENTER_FIRST:
            if not board.can_play(col):
                continue
            if board.is_winning_move(col):
                return col
            # A full window is used for every move so that equal moves tie exactly.
            score = -negamax(board.play(col), self.depth - 1, -math.inf, math.inf)
            if score > best_score:
                best_score, best_moves = score, [col]
            elif score == best_score:
                best_moves.append(col)
        return self.rng.choice(best_moves)
