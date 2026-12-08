"""Small PyTorch win model with a portable NumPy inference export."""
import json
from pathlib import Path

import numpy as np

from shared.forecasting.matchup import Matchup

FEATURES = ("efficiency_diff", "pace_interaction", "is_mlb")


def model_features(matchup: Matchup):
    home, away = matchup.home_profile, matchup.away_profile
    differential = home.offense * away.defense - away.offense * home.defense
    return (differential, differential * ((home.pace + away.pace) / 2 - 1),
            float(matchup.sport == "MLB"))


def _torch_network():
    import torch.nn as nn

    return nn.Sequential(nn.Linear(len(FEATURES), 4), nn.Tanh(), nn.Linear(4, 1))


class WinModel:
    def __init__(self, *, checkpoint=None, portable=None):
        if checkpoint is not None and portable is not None:
            raise ValueError("Select one model artifact")
        self.network = None
        if checkpoint is not None:
            import torch

            artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if tuple(artifact["features"]) != FEATURES:
                raise ValueError("Incompatible checkpoint features")
            self.version = artifact["version"]
            self.network = _torch_network()
            self.network.load_state_dict(artifact["weights"], strict=True)
            self.network.eval()
        elif portable is not None:
            artifact = json.loads(Path(portable).read_text(encoding="utf-8"))
            if tuple(artifact["features"]) != FEATURES:
                raise ValueError("Incompatible export features")
            self.version = artifact["version"]
            self.weights = tuple(np.asarray(artifact["weights"][name], dtype=np.float32)
                                 for name in ("0.weight", "0.bias", "2.weight", "2.bias"))
            if (tuple(weight.shape for weight in self.weights) != ((4, 3), (4,), (1, 4), (1,))
                    or not all(np.isfinite(weight).all() for weight in self.weights)):
                raise ValueError("Incompatible export weights")
        else:
            self.version = "fixture-v1"
            self.weights = (np.array([[1.0, .15, 0], [0, 0, 1], [0, 0, 0], [0, 0, 0]]),
                            np.zeros(4), np.array([[2.2, -.04, 0, 0]]), np.array([.12]))

    def predict(self, matchup: Matchup):
        features = model_features(matchup)
        if self.network is not None:
            import torch

            with torch.inference_mode():
                return self.network(torch.tensor(features, dtype=torch.float32)).sigmoid().item()

        input_weights, input_bias, output_weights, output_bias = self.weights
        hidden = np.tanh(input_weights @ np.asarray(features, dtype=np.float32) + input_bias)
        logit = float((output_weights @ hidden + output_bias).item())
        return float(np.exp(-np.logaddexp(0, -logit)))


def train(features, outcomes, checkpoint, *, version, epochs=200, seed=7):
    """Fit on caller-supplied point-in-time features and emit .pt plus .json."""
    import torch

    feature_array = np.asarray(features, dtype=np.float32)
    outcome_array = np.asarray(outcomes, dtype=np.float32)
    if (outcome_array.ndim != 1 or not outcome_array.size
            or feature_array.shape != (outcome_array.size, len(FEATURES))
            or not np.isfinite(feature_array).all()
            or not np.isin(outcome_array, (0, 1)).all() or epochs < 1 or not version):
        raise ValueError("Expected finite model features, binary outcomes, a version, and positive epochs")
    torch.manual_seed(seed)
    x = torch.from_numpy(feature_array)
    y = torch.from_numpy(outcome_array)
    network = _torch_network()
    optimizer = torch.optim.Adam(network.parameters(), lr=.03)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(network(x).flatten(), y)
        loss.backward()
        optimizer.step()
    weights = network.state_dict()
    checkpoint = Path(checkpoint)
    torch.save({"version": version, "features": FEATURES, "weights": weights}, checkpoint)
    checkpoint.with_suffix(".json").write_text(json.dumps({
        "version": version, "features": FEATURES,
        "weights": {name: value.tolist() for name, value in weights.items()},
    }, indent=2) + "\n", encoding="utf-8")
