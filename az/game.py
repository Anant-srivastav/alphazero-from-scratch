"""Four-in-a-row on a 7x6 board, stored as two 49-bit integers.

Bit layout (each column takes 7 bits: 6 playable rows plus one empty guard row
on top, which stops alignments from wrapping between columns):

     6 13 20 27 34 41 48     <- guard row, never occupied
     5 12 19 26 33 40 47
     4 11 18 25 32 39 46
     3 10 17 24 31 38 45
     2  9 16 23 30 37 44
     1  8 15 22 29 36 43
     0  7 14 21 28 35 42     <- bottom row

`mask` has a bit for every stone. `current` has a bit for every stone of the
player whose turn it is. The other player's stones are `current ^ mask`.
"""

import numpy as np

ROWS, COLS = 6, 7
H1 = ROWS + 1
N_CELLS = ROWS * COLS

_BOTTOM = [1 << (c * H1) for c in range(COLS)]
_TOP = [1 << (c * H1 + ROWS - 1) for c in range(COLS)]
_COLUMN = [((1 << ROWS) - 1) << (c * H1) for c in range(COLS)]


# _BIT_INDEX[r, c] is the bit number of the cell in row r (0 = top) and column c.
_BIT_INDEX = np.array(
    [[c * H1 + (ROWS - 1 - r) for c in range(COLS)] for r in range(ROWS)], dtype=np.uint64
)


def encode_batch(boards):
    """Encode many boards at once. Returns a float32 array of shape (n, 2, 6, 7),
    equal to stacking `Board.encode()` for each board."""
    current = np.array([b.current for b in boards], dtype=np.uint64)[:, None, None]
    other = np.array([b.current ^ b.mask for b in boards], dtype=np.uint64)[:, None, None]
    one = np.uint64(1)
    planes = np.stack([(current >> _BIT_INDEX) & one, (other >> _BIT_INDEX) & one], axis=1)
    return planes.astype(np.float32)


def has_four(stones):
    """True if the bitboard `stones` contains four in a row in any direction."""
    for shift in (1, H1, H1 - 1, H1 + 1):  # vertical, horizontal, two diagonals
        pairs = stones & (stones >> shift)
        if pairs & (pairs >> (2 * shift)):
            return True
    return False


class Board:
    __slots__ = ("current", "mask", "moves")

    def __init__(self, current=0, mask=0, moves=0):
        self.current = current
        self.mask = mask
        self.moves = moves

    def can_play(self, col):
        return not (self.mask & _TOP[col])

    def legal_moves(self):
        return [c for c in range(COLS) if not (self.mask & _TOP[c])]

    def play(self, col):
        """Return the board after the player to move drops a stone in `col`."""
        new_mask = self.mask | (self.mask + _BOTTOM[col])
        return Board(self.current ^ self.mask, new_mask, self.moves + 1)

    def last_player_won(self):
        """True if the player who just moved has four in a row."""
        return has_four(self.current ^ self.mask)

    def is_winning_move(self, col):
        stone = (self.mask + _BOTTOM[col]) & _COLUMN[col]
        return has_four(self.current | stone)

    def is_full(self):
        return self.moves == N_CELLS

    def terminal_value(self):
        """Value for the player to move: -1 if they have lost, 0 for a draw,
        None if the game is still going."""
        if self.last_player_won():
            return -1.0
        if self.moves == N_CELLS:
            return 0.0
        return None

    def key(self):
        return (self.current, self.mask)

    def mirror(self):
        """The same position reflected left to right."""
        cur = msk = 0
        for c in range(COLS):
            shift_from, shift_to = c * H1, (COLS - 1 - c) * H1
            cur |= ((self.current >> shift_from) & 0x7F) << shift_to
            msk |= ((self.mask >> shift_from) & 0x7F) << shift_to
        return Board(cur, msk, self.moves)

    def encode(self):
        """2x6x7 float32 planes: stones of the player to move, then the opponent's.
        Row 0 is the top of the board."""
        planes = np.zeros((2, ROWS, COLS), dtype=np.float32)
        other = self.current ^ self.mask
        for c in range(COLS):
            for r in range(ROWS):
                bit = 1 << (c * H1 + r)
                if self.current & bit:
                    planes[0, ROWS - 1 - r, c] = 1.0
                elif other & bit:
                    planes[1, ROWS - 1 - r, c] = 1.0
        return planes

    @classmethod
    def from_moves(cls, moves):
        """Build a board from a sequence of column numbers (0-6)."""
        board = cls()
        for col in moves:
            if not board.can_play(col):
                raise ValueError(f"column {col} is full")
            board = board.play(col)
        return board

    def __str__(self):
        first_to_move = self.moves % 2 == 0
        mine, theirs = ("X", "O") if first_to_move else ("O", "X")
        other = self.current ^ self.mask
        lines = []
        for r in range(ROWS - 1, -1, -1):
            row = []
            for c in range(COLS):
                bit = 1 << (c * H1 + r)
                row.append(mine if self.current & bit else theirs if other & bit else ".")
            lines.append(" ".join(row))
        lines.append(" ".join(str(c) for c in range(COLS)))
        return "\n".join(lines)
