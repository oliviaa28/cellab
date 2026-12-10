from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from cellab.dataset import BEHAVIOURS, MAX_STATES, RULE_DIM, encode
from cellab.rule_encoding import encode_rule

S_MAX = MAX_STATES
CLASSES = BEHAVIOURS
HEAD_HIDDEN = 64


def state_mask(num_states: torch.Tensor) -> torch.Tensor:
    return torch.arange(S_MAX, device=num_states.device)[None, :] < num_states[:, None]


def _conv(in_channels: int, out_channels: int) -> list[nn.Module]:
    return [nn.Conv2d(in_channels, out_channels, 3, padding=1, padding_mode="circular"), nn.ReLU()]


def _head(in_features: int, out_features: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_features, HEAD_HIDDEN), nn.ReLU(), nn.Linear(HEAD_HIDDEN, out_features))


class BehaviourNet(nn.Module):
    def __init__(
        self,
        rule_dim: int = RULE_DIM,
        hidden_channels: int = 32,
        num_conv_layers: int = 3,
        rule_hidden: int = 128,
        rule_summary: int = 32,
        use_grid: bool = True,
    ) -> None:
        super().__init__()
        for name, value in (("rule_dim", rule_dim), ("hidden_channels", hidden_channels),
                            ("rule_hidden", rule_hidden), ("rule_summary", rule_summary)):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not isinstance(num_conv_layers, int) or num_conv_layers < 2:
            raise ValueError(f"num_conv_layers must be an integer of at least 2, got {num_conv_layers!r}")

        self.rule_dim = rule_dim
        self.hidden_channels = hidden_channels
        self.num_conv_layers = num_conv_layers
        self.rule_hidden = rule_hidden
        self.rule_summary = rule_summary
        self.use_grid = bool(use_grid)
        self._rule_cache: dict[int, tuple[Any, torch.Tensor]] = {}

        self.rule_branch = nn.Sequential(
            nn.Linear(rule_dim, rule_hidden), nn.ReLU(),
            nn.Linear(rule_hidden, rule_summary), nn.ReLU(),
        )
        if self.use_grid:
            self.first_conv = nn.Sequential(*_conv(S_MAX, hidden_channels))
            layers = _conv(hidden_channels + rule_summary, hidden_channels)
            for _ in range(num_conv_layers - 2):
                layers += _conv(hidden_channels, hidden_channels)
            self.other_convs = nn.Sequential(*layers)

        joined = rule_summary + (hidden_channels if self.use_grid else 0)
        self.class_head = _head(joined, len(CLASSES))
        self.proportion_head = _head(joined, S_MAX)

    def forward(self, grids: torch.Tensor, rules: torch.Tensor,
                num_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        summary = self.rule_branch(rules)
        if self.use_grid:
            features = self.first_conv(grids)
            height, width = features.shape[2:]
            summary_map = summary[:, :, None, None].expand(-1, -1, height, width)
            features = self.other_convs(torch.cat([features, summary_map], dim=1))
            joined = torch.cat([features.mean(dim=(2, 3)), summary], dim=1)
        else:
            joined = summary
        class_logits = self.class_head(joined)
        proportion_logits = self.proportion_head(joined).masked_fill(~state_mask(num_states), float("-inf"))
        return class_logits, proportion_logits

    @torch.no_grad()
    def predict(self, automaton: Mapping[str, Any], cells: np.ndarray) -> dict[str, Any]:
        names = list(automaton["state_names"])
        if len(names) > S_MAX:
            raise ValueError(f"the network supports at most {S_MAX} states, the automaton has {len(names)}")
        cells = np.asarray(cells)
        if cells.ndim != 2:
            raise ValueError(f"cells must have shape (H, W), got {cells.shape}")

        self.eval()
        grid = torch.from_numpy(encode(cells, S_MAX))[None]
        rule = self.encoded_rule(automaton)
        class_logits, proportion_logits = self(grid, rule, torch.tensor([len(names)]))
        probabilities = torch.softmax(class_logits, dim=1)[0]
        proportions = torch.softmax(proportion_logits, dim=1)[0]
        return {
            "behaviour": CLASSES[int(probabilities.argmax())],
            "probabilities": {name: float(probabilities[i]) for i, name in enumerate(CLASSES)},
            "proportions": {name: float(proportions[code]) for code, name in enumerate(names)},
        }

    def encoded_rule(self, automaton: Mapping[str, Any]) -> torch.Tensor:
        cached = self._rule_cache.get(id(automaton))
        if cached is None or cached[0] is not automaton:
            cached = (automaton, torch.from_numpy(encode_rule(automaton))[None])
            self._rule_cache[id(automaton)] = cached
        return cached[1]

    def config(self) -> dict[str, Any]:
        return {
            "rule_dim": self.rule_dim,
            "hidden_channels": self.hidden_channels,
            "num_conv_layers": self.num_conv_layers,
            "rule_hidden": self.rule_hidden,
            "rule_summary": self.rule_summary,
            "use_grid": self.use_grid,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def save_model(model: BehaviourNet, path: str | Path, metrics: Mapping[str, Any] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config(), "state_dict": model.state_dict()}, path)
    info = {"config": model.config(), "parameters": model.count_parameters(), "metrics": dict(metrics or {})}
    path.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def load_model(path: str | Path) -> BehaviourNet:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"model file not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = BehaviourNet(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def read_model_info(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
