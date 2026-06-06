from collections import OrderedDict

import torch
import torch.nn as nn


class ForwardDynamicsMLP(nn.Module):
    """Predict future proprio state from current proprio and an action chunk."""

    def __init__(
        self,
        state_dim: int = 9,
        action_dim: int = 7,
        action_chunk_size: int = 5,
        hidden_dim: int = 256,
        num_layers: int = 3,
        predict_delta: bool = True,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.action_chunk_size = int(action_chunk_size)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.predict_delta = bool(predict_delta)

        input_dim = self.state_dim + self.action_dim * self.action_chunk_size
        layers = []
        last_dim = input_dim
        for _ in range(self.num_layers):
            layers.append(nn.Linear(last_dim, self.hidden_dim))
            layers.append(nn.SiLU())
            last_dim = self.hidden_dim
        layers.append(nn.Linear(last_dim, self.state_dim))
        self.net = nn.Sequential(*layers)

    def _prepare_state(self, state: torch.Tensor) -> torch.Tensor:
        if state.ndim == 3:
            state = state[:, -1, :]
        elif state.ndim == 1:
            state = state.unsqueeze(0)
        if state.shape[-1] != self.state_dim:
            raise ValueError(f"Expected state dim {self.state_dim}, got {state.shape[-1]}.")
        return state.float()

    def _prepare_action_chunk(self, action_chunk: torch.Tensor) -> torch.Tensor:
        if action_chunk.ndim == 4:
            if action_chunk.shape[1] != 1:
                raise ValueError(f"Expected action channel dim 1, got {action_chunk.shape[1]}.")
            action_chunk = action_chunk[:, 0]
        elif action_chunk.ndim == 2:
            action_chunk = action_chunk.view(action_chunk.shape[0], self.action_chunk_size, self.action_dim)
        if action_chunk.ndim != 3:
            raise ValueError(f"Expected action chunk with 3 dims, got {action_chunk.ndim}.")
        if action_chunk.shape[-1] != self.action_dim:
            raise ValueError(f"Expected action dim {self.action_dim}, got {action_chunk.shape[-1]}.")

        if action_chunk.shape[1] > self.action_chunk_size:
            action_chunk = action_chunk[:, : self.action_chunk_size]
        elif action_chunk.shape[1] < self.action_chunk_size:
            pad = action_chunk.new_zeros(
                action_chunk.shape[0],
                self.action_chunk_size - action_chunk.shape[1],
                action_chunk.shape[2],
            )
            action_chunk = torch.cat([action_chunk, pad], dim=1)
        return action_chunk.float()

    def forward(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        state = self._prepare_state(state)
        action_chunk = self._prepare_action_chunk(action_chunk)
        x = torch.cat([state, action_chunk.reshape(action_chunk.shape[0], -1)], dim=-1)
        pred = self.net(x)
        if self.predict_delta:
            pred = state + pred
        return pred


def load_forward_dynamics_checkpoint(model: nn.Module, checkpoint_path: str, strict: bool = True):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            checkpoint = checkpoint["model"]
        elif "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported dynamics checkpoint format: {type(checkpoint)}")

    cleaned = OrderedDict()
    for key, value in checkpoint.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("dynamics_model."):
            key = key[len("dynamics_model.") :]
        cleaned[key] = value
    return model.load_state_dict(cleaned, strict=strict)
