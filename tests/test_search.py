import unittest

import numpy as np
import torch

from az.game import COLS, Board, encode_batch
from az.mcts import Node, search
from az.net import NetEvaluator, PolicyValueNet
from az.players import AlphaBetaPlayer, MCTSPlayer, RolloutEvaluator, heuristic, WINDOWS


def flat_evaluator(boards):
    return np.full((len(boards), COLS), 1.0 / COLS), np.zeros(len(boards))


class TestEncodeBatch(unittest.TestCase):
    def test_equals_single_encode(self):
        boards = [Board.from_moves(m) for m in ([], [3], [3, 3, 4, 0, 6, 6], [0, 1, 2, 3, 4, 5, 6])]
        np.testing.assert_array_equal(encode_batch(boards), np.stack([b.encode() for b in boards]))


class TestMCTS(unittest.TestCase):
    def test_visits_add_up(self):
        roots = [Node(Board()), Node(Board.from_moves([3, 3]))]
        search(roots, flat_evaluator, 50)
        for root in roots:
            self.assertEqual(root.visit_counts().sum(), 50)

    def test_takes_immediate_win(self):
        # X has three in column 0 and wins by playing there.
        board = Board.from_moves([0, 1, 0, 1, 0, 1])
        root = Node(board)
        search([root], flat_evaluator, 200)
        self.assertEqual(int(root.visit_counts().argmax()), 0)
        self.assertGreater(root.root_value(), 0.5)

    def test_blocks_immediate_loss(self):
        # O threatens column 1; X (to move) has no win and must block.
        board = Board.from_moves([0, 1, 0, 1, 6, 1])
        root = Node(board)
        search([root], flat_evaluator, 400)
        self.assertEqual(int(root.visit_counts().argmax()), 1)

    def test_full_column_never_visited(self):
        board = Board.from_moves([3, 3, 3, 3, 3, 3])
        root = Node(board)
        search([root], flat_evaluator, 100)
        self.assertEqual(root.visit_counts()[3], 0)

    def test_noise_changes_priors_and_keeps_them_normalised(self):
        root = Node(Board())
        search([root], flat_evaluator, 1, noise_rng=np.random.default_rng(0))
        self.assertAlmostEqual(sum(root.P), 1.0, places=6)
        self.assertGreater(max(root.P) - min(root.P), 1e-3)

    def test_search_with_one_legal_move(self):
        # Fill every column except 3, in an order that makes no four in a row.
        board = Board()
        for col in [0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 2, 2, 2, 4, 4, 4, 4, 4, 4, 2, 2, 2,
                    5, 5, 5, 6, 6, 6, 6, 6, 6, 5, 5, 5]:
            board = board.play(col)
            self.assertFalse(board.last_player_won())
        self.assertEqual(board.legal_moves(), [3])
        root = Node(board)
        search([root], flat_evaluator, 30)
        self.assertEqual(root.visit_counts()[3], 30)


class TestPlayers(unittest.TestCase):
    def test_window_count(self):
        self.assertEqual(len(WINDOWS), 69)

    def test_heuristic_is_antisymmetric(self):
        board = Board.from_moves([3, 2, 3, 4, 3])
        swapped = Board(board.current ^ board.mask, board.mask, board.moves)
        self.assertEqual(heuristic(board), -heuristic(swapped))

    def test_alphabeta_wins_and_blocks(self):
        player = AlphaBetaPlayer(depth=4)
        win = Board.from_moves([0, 1, 0, 1, 0, 1])
        block = Board.from_moves([0, 1, 0, 1, 6, 1])
        self.assertEqual(player.choose_moves([win, block]), [0, 1])

    def test_alphabeta_sees_two_move_win(self):
        # X has stones on the bottom row at columns 2 and 3 with both sides open.
        # Playing 1 or 4 makes an open three, which wins next move.
        board = Board.from_moves([2, 2, 3, 3])
        move = AlphaBetaPlayer(depth=4).choose_moves([board])[0]
        self.assertIn(move, (1, 4))

    def test_rollout_mcts_takes_win(self):
        player = MCTSPlayer(RolloutEvaluator(), 200, "mcts")
        self.assertEqual(player.choose_moves([Board.from_moves([0, 1, 0, 1, 0, 1])]), [0])

    def test_rollout_values_from_terminal_adjacent(self):
        # From a lost-for-the-mover terminal position the rollout value is -1.
        board = Board.from_moves([0, 1, 0, 1, 0, 1, 0])
        _, values = RolloutEvaluator()([board])
        self.assertEqual(values[0], -1.0)


class TestNet(unittest.TestCase):
    def test_shapes_and_ranges(self):
        torch.manual_seed(0)
        evaluate = NetEvaluator(PolicyValueNet(channels=8, blocks=1), torch.device("cpu"))
        priors, values = evaluate([Board(), Board.from_moves([3, 4])])
        self.assertEqual(priors.shape, (2, COLS))
        self.assertEqual(values.shape, (2,))
        np.testing.assert_allclose(priors.sum(axis=1), 1.0, rtol=1e-5)
        self.assertTrue(np.all(np.abs(values) <= 1))

    def test_net_drives_mcts(self):
        torch.manual_seed(0)
        evaluate = NetEvaluator(PolicyValueNet(channels=8, blocks=1), torch.device("cpu"))
        root = Node(Board())
        search([root], evaluate, 20)
        self.assertEqual(root.visit_counts().sum(), 20)


if __name__ == "__main__":
    unittest.main()
