"""Play against the trained network in a browser.

    python3 serve.py            # then open http://localhost:8010
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from az.game import COLS, H1, Board
from az.mcts import Node, search
from az.net import NetEvaluator, load_checkpoint
from az.players import WINDOWS

app = FastAPI()
state = {}


class MoveRequest(BaseModel):
    moves: list[int]  # every move so far, as column numbers 0-6
    sims: int = 200


def winning_cells(board):
    """[column, row] of the stones in the winner's four in a row (row 0 = bottom)."""
    stones = board.current ^ board.mask
    cells = set()
    for w in WINDOWS:
        if stones & w == w:
            cells |= {(bit // H1, bit % H1) for bit in range(COLS * H1) if w >> bit & 1}
    return sorted(cells)


def status_of(board):
    if board.last_player_won():
        return {"over": True, "winner": 2 - board.moves % 2, "cells": winning_cells(board)}
    if board.is_full():
        return {"over": True, "winner": 0, "cells": []}
    return {"over": False}


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "web" / "index.html")


@app.get("/api/info")
def info():
    return {"iteration": state["iteration"], "parameters": state["parameters"]}


@app.post("/api/move")
def move(req: MoveRequest):
    """Given the game so far, reply with the network's move (if the game is not over)."""
    board = Board()
    for col in req.moves:
        if not 0 <= col < COLS or not board.can_play(col) or board.terminal_value() is not None:
            raise HTTPException(400, "illegal move list")
        board = board.play(col)

    status = status_of(board)
    if status["over"]:
        return {"status": status}

    sims = max(1, min(req.sims, 2000))
    root = Node(board)
    search([root], state["evaluate"], sims)
    counts = root.visit_counts()
    col = int(np.flatnonzero(counts == counts.max())[0])
    board = board.play(col)
    return {
        "move": col,
        "visits": [int(c) for c in counts],
        "win_chance": round((root.root_value() + 1) / 2, 3),  # the network's own estimate
        "status": status_of(board),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="runs/main/latest.pt")
    ap.add_argument("--port", type=int, default=8010)
    args = ap.parse_args()
    model, data = load_checkpoint(args.checkpoint, "cpu")
    state["evaluate"] = NetEvaluator(model, torch.device("cpu"))
    state["iteration"] = data["iteration"]
    state["parameters"] = sum(p.numel() for p in model.parameters())
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
