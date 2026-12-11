"""Matches between players, and Elo ratings fitted from the results."""

import numpy as np

from .game import Board


def random_opening(rng, plies):
    board = Board()
    for _ in range(plies):
        board = board.play(int(rng.choice(board.legal_moves())))
    return board


def play_match(player_a, player_b, n_games, rng, opening_plies=2):
    """Play `n_games` (an even number) between two players, all at once.

    Games start from random openings of `opening_plies` stones so that
    deterministic players do not repeat one game. Every opening is played
    twice, with the players swapping sides. Returns (a wins, draws, b wins).
    """
    assert n_games % 2 == 0 and opening_plies < 7
    boards, a_to_move = [], []
    for _ in range(n_games // 2):
        opening = random_opening(rng, opening_plies)
        boards += [opening, opening]
        a_to_move += [True, False]

    wins_a = draws = wins_b = 0
    active = list(range(n_games))
    while active:
        for player, is_a in ((player_a, True), (player_b, False)):
            group = [i for i in active if a_to_move[i] == is_a]
            if not group:
                continue
            moves = player.choose_moves([boards[i] for i in group])
            for i, col in zip(group, moves):
                boards[i] = boards[i].play(col)
                a_to_move[i] = not is_a
                value = boards[i].terminal_value()
                if value is None:
                    continue
                active.remove(i)
                if value == 0:
                    draws += 1
                elif is_a:  # the player who just moved won
                    wins_a += 1
                else:
                    wins_b += 1
    return wins_a, draws, wins_b


def fit_elo(n_players, results, anchor=0, prior_games=1.0, steps=5000):
    """Maximum-likelihood Elo ratings.

    `results` is a list of (i, j, points_i, games): player i scored `points_i`
    (a win is 1, a draw 0.5) over `games` games against player j. The anchor's
    rating is fixed at 0. `prior_games` adds that many imaginary drawn games
    between each player and the anchor, so that a 100% score gives a large but
    finite rating.
    """
    results = list(results)
    for p in range(n_players):
        if p != anchor:
            results.append((p, anchor, prior_games / 2, prior_games))
    i = np.array([r[0] for r in results])
    j = np.array([r[1] for r in results])
    points = np.array([r[2] for r in results], dtype=np.float64)
    games = np.array([r[3] for r in results], dtype=np.float64)

    ratings = np.zeros(n_players)  # in natural-log units during the fit
    for _ in range(steps):
        expected = 1.0 / (1.0 + np.exp(ratings[j] - ratings[i]))
        diff = points - games * expected
        grad = np.zeros(n_players)
        np.add.at(grad, i, diff)
        np.add.at(grad, j, -diff)
        curvature = np.zeros(n_players)
        w = games * expected * (1 - expected)
        np.add.at(curvature, i, w)
        np.add.at(curvature, j, w)
        ratings += 0.5 * grad / (curvature + 1e-9)  # damped Newton step per player
        ratings -= ratings[anchor]
    return ratings * 400 / np.log(10)
