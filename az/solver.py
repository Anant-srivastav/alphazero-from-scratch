"""Exact solver: the true result of a position with perfect play by both sides.

Plain alpha-beta search to the end of the game with a transposition table. It
is only fast enough for positions with many stones already on the board, which
is all it is used for: checking the trained network against ground truth.
"""

from .game import Board
from .players import CENTER_FIRST


def solve(board, table=None, alpha=-1, beta=1):
    """+1 if the player to move wins with perfect play, 0 for a draw, -1 for a loss."""
    if table is None:
        table = {}
    if board.is_full():
        return 0
    moves = [c for c in CENTER_FIRST if board.can_play(c)]
    for col in moves:
        if board.is_winning_move(col):
            return 1
    # If the opponent threatens to win next move, that column must be blocked;
    # two such columns cannot both be blocked.
    opponent = Board(board.current ^ board.mask, board.mask, board.moves)
    threats = [col for col in moves if opponent.is_winning_move(col)]
    if len(threats) > 1:
        return -1
    if threats:
        moves = threats
    key = (board.current, board.mask)
    # table[key] = (lower bound, upper bound) on the true value
    low, high = table.get(key, (-1, 1))
    if low == high:
        return low
    alpha, beta = max(alpha, low), min(beta, high)
    if alpha >= beta:
        return alpha if alpha == low else beta

    best = -1
    a = alpha
    for col in moves:
        value = -solve(board.play(col), table, -beta, -a)
        if value > best:
            best = value
            if best > a:
                a = best
                if a >= beta:
                    break
    if best <= alpha:
        table[key] = (low, best)  # failed low: the true value is at most `best`
    elif best >= beta:
        table[key] = (best, high)  # failed high: the true value is at least `best`
    else:
        table[key] = (best, best)
    return best


def move_values(board, table=None):
    """Exact value of every legal move for the player to move: {column: -1, 0 or +1}."""
    if table is None:
        table = {}
    values = {}
    for col in board.legal_moves():
        if board.is_winning_move(col):
            values[col] = 1
        else:
            values[col] = -solve(board.play(col), table)
    return values
