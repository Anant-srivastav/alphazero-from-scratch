import random
import unittest

from az.game import Board
from az.solver import move_values, solve


def brute_force(board):
    """Full minimax with no pruning and no table."""
    v = board.terminal_value()
    if v is not None:
        return int(v)
    return max(-brute_force(board.play(c)) for c in board.legal_moves())


def random_position(rng, stones):
    while True:
        board = Board()
        for _ in range(stones):
            board = board.play(rng.choice(board.legal_moves()))
            if board.last_player_won():
                break
        else:
            return board


class TestSolver(unittest.TestCase):
    def test_immediate_win_and_forced_loss(self):
        self.assertEqual(solve(Board.from_moves([0, 1, 0, 1, 0, 1])), 1)
        # X has an open three on the bottom row (columns 1-3): O cannot stop both ends.
        self.assertEqual(solve(Board.from_moves([1, 1, 2, 2, 3])), -1)

    def test_matches_brute_force(self):
        rng = random.Random(0)
        for _ in range(40):
            board = random_position(rng, 32)
            self.assertEqual(solve(board), brute_force(board), str(board))

    def test_shared_table_gives_same_answers(self):
        rng = random.Random(1)
        table = {}
        for _ in range(40):
            board = random_position(rng, 32)
            self.assertEqual(solve(board, table), brute_force(board))

    def test_move_values_agree_with_position_value(self):
        rng = random.Random(2)
        for _ in range(20):
            board = random_position(rng, 30)
            values = move_values(board)
            self.assertEqual(max(values.values()), solve(board))


if __name__ == "__main__":
    unittest.main()
