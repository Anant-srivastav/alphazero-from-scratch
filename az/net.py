"""The policy/value network: a small residual convolutional network.

Input:  (n, 2, 6, 7) board planes.
Output: policy logits (n, 7) and a value (n,) in [-1, 1] for the player to move.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .game import COLS, ROWS, encode_batch


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class PolicyValueNet(nn.Module):
    def __init__(self, channels=64, blocks=5):
        super().__init__()
        self.config = {"channels": channels, "blocks": blocks}
        self.stem = nn.Sequential(
            nn.Conv2d(2, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU()
        )
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU()
        )
        self.policy_fc = nn.Linear(32 * ROWS * COLS, COLS)
        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU()
        )
        self.value_fc1 = nn.Linear(32 * ROWS * COLS, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        policy = self.policy_fc(self.policy_conv(x).flatten(1))
        value = F.relu(self.value_fc1(self.value_conv(x).flatten(1)))
        value = torch.tanh(self.value_fc2(value)).squeeze(1)
        return policy, value


def best_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class NetEvaluator:
    """Wraps a network as an MCTS evaluator (see az/mcts.py)."""

    def __init__(self, model, device):
        self.model = model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, boards):
        x = torch.from_numpy(encode_batch(boards)).to(self.device)
        logits, value = self.model(x)
        return F.softmax(logits, dim=1).cpu().numpy(), value.cpu().numpy()


def save_checkpoint(path, model, **extra):
    torch.save({"config": model.config, "state": model.state_dict(), **extra}, path)


def load_checkpoint(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    model = PolicyValueNet(**data["config"])
    model.load_state_dict(data["state"])
    return model.to(device), data
