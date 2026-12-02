"""Network and inference for the optional Dueling Double DQN policy."""
from __future__ import annotations

from ..data import validate_transitions as validate_transitions


def make_network(torch, state_dim, action_count, hidden=64):

    class DuelingNetwork(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Sequential(torch.nn.Linear(state_dim, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden), torch.nn.ReLU())
            self.value = torch.nn.Linear(hidden, 1)
            self.advantage = torch.nn.Linear(hidden, action_count)

        def forward(self, state):
            encoded = self.encoder(state)
            advantage = self.advantage(encoded)
            return self.value(encoded) + advantage - advantage.mean(dim=-1, keepdim=True)
    return DuelingNetwork()

def train_policy(path, *, allow_synthetic=False):
    """Keep the original training import available."""
    from ..training.policy import train_policy as fit_policy

    return fit_policy(path, allow_synthetic=allow_synthetic)


class DuelingPolicy:

    def __init__(self, directory):
        import json
        from pathlib import Path
        import torch
        path = Path(directory)
        self.torch = torch
        self.manifest = json.loads((path / 'manifest.json').read_text())
        m = self.manifest
        self.model = make_network(torch, m['state_dim'], m['action_count'], m['hidden'])
        self.model.load_state_dict(torch.load(path / 'weights.pt', map_location='cpu', weights_only=True))
        self.model.eval()

    def select(self, state, allowed_actions):
        torch = self.torch
        if len(state) != self.manifest['state_dim'] or len(allowed_actions) != self.manifest['action_count']:
            raise ValueError('Policy input shape mismatch')
        if not any(allowed_actions):
            raise ValueError('No eligible instructional action')
        with torch.inference_mode():
            q = self.model(torch.tensor([state], dtype=torch.float32))[0]
            q = q.masked_fill(~torch.tensor(allowed_actions, dtype=torch.bool), float('-inf'))
        return int(q.argmax())
