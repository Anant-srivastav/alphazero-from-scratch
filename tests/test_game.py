import random
import unittest

import numpy as np

from az.game import COLS, ROWS, Board


def slow_winner(grid):
    """Reference win check on a plain 2-D grid. grid[r][c] is 0, 1 or 2; row 0 is the bottom."""
    for r in range(ROWS):
        for c in range(COLS):
            p = grid[r][c]
            if p == 0:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + i * dr, c + i * dc) for i in range(4)]
                if all(0 <= rr < ROWS and 0 <= cc < COLS and grid[rr][cc] == p for rr, cc in cells):
                    return p
    return 0


class TestBoard(unittest.TestCase):
    def test_empty_board(self):
        b = Board()
        self.assertEqual(b.legal_moves(), list(range(COLS)))
        self.assertIsNone(b.terminal_value())

    def test_vertical_win(self):
        b = Board.from_moves([0, 1, 0, 1, 0, 1])
        self.assertTrue(b.is_winning_move(0))
        self.assertFalse(b.is_winning_move(2))
        self.assertEqual(b.play(0).terminal_value(), -1.0)

    def test_horizontal_win(self):
        b = Board.from_moves([0, 0, 1, 1, 2, 2])
        self.assertTrue(b.is_winning_move(3))
        self.assertTrue(b.play(3).last_player_won())

    def test_diagonal_wins(self):
        # X on (col 0,row 0), (1,1), (2,2), (3,3)
        b = Board.from_moves([0, 1, 1, 2, 2, 3, 2, 3, 3, 6])
        self.assertTrue(b.is_winning_move(3))
        # mirrored: the other diagonal
        self.assertTrue(b.mirror().is_winning_move(3))

    def test_no_wrap_between_columns(self):
        # Three at the top of column 0 and one at the bottom of column 1 are
        # adjacent bits without the guard row; they must not count as four.
        b = Board.from_moves([0, 0, 0, 0, 0, 0, 1])
        self.assertFalse(b.last_player_won())

    def test_full_column_is_illegal(self):
        b = Board.from_moves([3, 3, 3, 3, 3, 3])
        self.assertNotIn(3, b.legal_moves())
        with self.assertRaises(ValueError):
            Board.from_moves([3] * 7)

    def test_matches_reference_on_random_games(self):
        rng = random.Random(0)
        for _ in range(500):
            b = Board()
            grid = [[0] * COLS for _ in range(ROWS)]
            heights = [0] * COLS
            player = 1
            while True:
                col = rng.choice(b.legal_moves())
                self.assertEqual(heights[col] < ROWS, True)
                grid[heights[col]][col] = player
                heights[col] += 1
                predicted = b.is_winning_move(col)
                b = b.play(col)
                won = slow_winner(grid) == player
                self.assertEqual(b.last_player_won(), won)
                self.assertEqual(predicted, won)
                self.assertEqual(b.legal_moves(), [c for c in range(COLS) if heights[c] < ROWS])
                if won or b.is_full():
                    break
                player = 3 - player

    def test_position_counts(self):
        # Number of distinct positions after n stones (OEIS A212693).
        expected = [1, 7, 49, 238, 1120, 4263, 16422, 54859]
        frontier = {Board().key(): Board()}
        for n, want in enumerate(expected):
            self.assertEqual(len(frontier), want, f"after {n} stones")
            nxt = {}
            for b in frontier.values():
                if b.last_player_won():
                    continue
                for col in b.legal_moves():
                    child = b.play(col)
                    nxt[child.key()] = child
            frontier = nxt

    def test_mirror(self):
        rng = random.Random(1)
        for _ in range(50):
            moves = []
            b = Board()
            for _ in range(rng.randrange(1, 20)):
                col = rng.choice(b.legal_moves())
                moves.append(col)
                b = b.play(col)
                if b.last_player_won():
                    break
            mirrored = Board.from_moves([COLS - 1 - m for m in moves])
            self.assertEqual(b.mirror().key(), mirrored.key())
            self.assertEqual(b.mirror().mirror().key(), b.key())
            np.testing.assert_array_equal(b.mirror().encode(), b.encode()[:, :, ::-1])

    def test_encode(self):
        b = Board.from_moves([3, 4])  # X in col 3, O in col 4, X to move
        planes = b.encode()
        self.assertEqual(planes.shape, (2, ROWS, COLS))
        self.assertEqual(planes[0, ROWS - 1, 3], 1.0)  # mover's stone, bottom row
        self.assertEqual(planes[1, ROWS - 1, 4], 1.0)
        self.assertEqual(planes.sum(), 2.0)


if __name__ == "__main__":
    unittest.main()
