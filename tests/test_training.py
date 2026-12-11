import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from az.arena import fit_elo, play_match
from az.game import Board
from az.net import NetEvaluator, PolicyValueNet, load_checkpoint, save_checkpoint
from az.players import AlphaBetaPlayer, RandomPlayer
from az.selfplay import ReplayBuffer, play_games


def tiny_evaluator():
    torch.manual_seed(0)
    return NetEvaluator(PolicyValueNet(channels=8, blocks=1), torch.device("cpu"))


class TestSelfPlay(unittest.TestCase):
    def test_examples_are_consistent(self):
        rng = np.random.default_rng(0)
        examples, stats = play_games(tiny_evaluator(), n_games=6, n_sims=8, rng=rng)
        self.assertEqual(stats["positions"], len(examples))
        starts = 0
        for board, pi, z in examples:
            self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
            self.assertIn(z, (-1.0, 0.0, 1.0))
            self.assertIsNone(board.terminal_value())
            for col in range(7):
                if not board.can_play(col):
                    self.assertEqual(pi[col], 0)
            starts += board.moves == 0
        self.assertEqual(starts, 6)

    def test_results_alternate_and_match_the_winner(self):
        rng = np.random.default_rng(1)
        examples, _ = play_games(tiny_evaluator(), n_games=1, n_sims=8, rng=rng)
        examples.sort(key=lambda e: e[0].moves)
        last_board, last_pi, last_z = examples[-1]
        # Replaying the game: each position follows from the one before.
        for (a, _, za), (b, _, zb) in zip(examples, examples[1:]):
            self.assertEqual(b.moves, a.moves + 1)
            self.assertEqual(za, -zb)
        if last_z != 0:
            # The player to move in the last stored position made the winning move.
            self.assertEqual(last_z, 1.0)
            self.assertTrue(any(last_board.can_play(c) and last_board.is_winning_move(c) for c in range(7)))


class TestReplayBuffer(unittest.TestCase):
    def test_ring_and_mirror(self):
        buf = ReplayBuffer(capacity=4)
        board = Board.from_moves([0, 1])
        pi = np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        buf.add([(board, pi, 1.0)] * 6)
        self.assertEqual(buf.size, 4)
        planes, pis, z = buf.sample(64, np.random.default_rng(0))
        plain, mirrored = board.encode(), board.mirror().encode()
        seen = set()
        for p, q in zip(planes, pis):
            if np.array_equal(p, plain):
                self.assertEqual(q[0], 1)
                seen.add("plain")
            else:
                np.testing.assert_array_equal(p, mirrored)
                self.assertEqual(q[6], 1)
                seen.add("mirrored")
        self.assertEqual(seen, {"plain", "mirrored"})

    def test_save_and_load(self):
        buf = ReplayBuffer(capacity=8)
        buf.add([(Board.from_moves([3]), np.full(7, 1 / 7, dtype=np.float32), -1.0)] * 3)
        with tempfile.TemporaryDirectory() as d:
            buf.save(Path(d) / "b.npz")
            other = ReplayBuffer(capacity=8)
            other.load(Path(d) / "b.npz")
        self.assertEqual((other.size, other.next), (3, 3))
        np.testing.assert_array_equal(other.planes[:3], buf.planes[:3])


class TestArena(unittest.TestCase):
    def test_alphabeta_beats_random(self):
        w, d, l = play_match(AlphaBetaPlayer(2), RandomPlayer(), 20, np.random.default_rng(0))
        self.assertEqual(w + d + l, 20)
        self.assertGreaterEqual(w, 17)

    def test_result_is_from_the_first_argument_side(self):
        w, d, l = play_match(RandomPlayer(), AlphaBetaPlayer(2), 20, np.random.default_rng(0))
        self.assertGreaterEqual(l, 17)

    def test_elo_recovers_known_gap(self):
        # A scores 64% against B, which is 100 Elo; B scores 64% against C.
        ratings = fit_elo(3, [(0, 1, 640, 1000), (1, 2, 640, 1000)], anchor=2, prior_games=0)
        self.assertAlmostEqual(ratings[1], 100, delta=1)
        self.assertAlmostEqual(ratings[0], 200, delta=2)
        self.assertEqual(ratings[2], 0)


class TestCheckpoint(unittest.TestCase):
    def test_round_trip(self):
        torch.manual_seed(0)
        model = PolicyValueNet(channels=8, blocks=1).eval()
        with tempfile.TemporaryDirectory() as d:
            save_checkpoint(Path(d) / "m.pt", model, iteration=3)
            loaded, data = load_checkpoint(Path(d) / "m.pt")
        self.assertEqual(data["iteration"], 3)
        x = torch.zeros(1, 2, 6, 7)
        loaded.eval()
        torch.testing.assert_close(model(x)[0], loaded(x)[0])


if __name__ == "__main__":
    unittest.main()
