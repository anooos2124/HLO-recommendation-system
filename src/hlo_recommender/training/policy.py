"""Fit the optional Dueling Double DQN policy on recorded transitions."""
from __future__ import annotations

import random

from ..data import validate_transitions
from ..io import config, new_run, provenance, read_jsonl, resolve, write_json
from ..models.dueling import make_network


def train_policy(path, *, allow_synthetic=False):
    cfg = config(path)
    for key in ('state_dim', 'action_count', 'hidden', 'steps', 'batch_size', 'target_update', 'report_every'):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(key + ' must be a positive integer')
    if not 0 <= cfg['discount'] <= 1 or cfg['learning_rate'] <= 0:
        raise ValueError('Invalid policy discount or learning rate')
    train_path, val_path = (resolve(cfg, cfg['train']), resolve(cfg, cfg['validation']))
    train, val = (read_jsonl(train_path), read_jsonl(val_path))
    for rows in (train, val):
        validate_transitions(rows, cfg['state_dim'], cfg['action_count'])
        if not allow_synthetic and any((r['data_status'] != 'reviewed' for r in rows)):
            raise ValueError('Reviewed transitions are required')
    if {r['episode_id'] for r in train} & {r['episode_id'] for r in val}:
        raise ValueError('Episode leakage between train and validation')
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('Install model dependencies with: pip install -e ".[model]"') from exc
    out = new_run(resolve(cfg, cfg['output']))
    torch.manual_seed(cfg['seed'])
    rng = random.Random(cfg['seed'])
    online = make_network(torch, cfg['state_dim'], cfg['action_count'], cfg['hidden'])
    target = make_network(torch, cfg['state_dim'], cfg['action_count'], cfg['hidden'])
    target.load_state_dict(online.state_dict())
    target.eval()
    optimizer = torch.optim.AdamW(online.parameters(), lr=cfg['learning_rate'])

    def tensors(rows):
        return {key: torch.tensor([r[key] for r in rows], dtype=dtype) for key, dtype in {'state': torch.float32, 'next_state': torch.float32, 'action': torch.int64, 'reward': torch.float32, 'done': torch.bool, 'next_allowed_actions': torch.bool}.items()}

    def loss_for(batch, grad=True):
        x = tensors(batch)
        values = online(x['state']).gather(1, x['action'].unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_values = online(x['next_state']).masked_fill(~x['next_allowed_actions'], float('-inf'))
            actions = next_values.argmax(dim=1)
            bootstrap = target(x['next_state']).gather(1, actions.unsqueeze(1)).squeeze(1)
            expected = x['reward'] + cfg['discount'] * (~x['done']).float() * bootstrap
        return torch.nn.functional.smooth_l1_loss(values, expected)
    history = []
    for step in range(cfg['steps']):
        batch = rng.sample(train, min(cfg['batch_size'], len(train)))
        online.train()
        loss = loss_for(batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(online.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % cfg['target_update'] == 0:
            target.load_state_dict(online.state_dict())
        if (step + 1) % cfg['report_every'] == 0 or step + 1 == cfg['steps']:
            online.eval()
            with torch.no_grad():
                validation_loss = float(loss_for(val))
            history.append({'step': step + 1, 'train_td_loss': float(loss.detach()), 'validation_td_loss': validation_loss})
    torch.save(online.state_dict(), out / 'weights.pt')
    record = provenance(seed=cfg['seed'], files={'train': train_path, 'validation': val_path}, task='instructional_policy', architecture='dueling_double_dqn', status='trained', state_dim=cfg['state_dim'], action_count=cfg['action_count'], hidden=cfg['hidden'], validation_scope='heldout_transition_td_error', history=history, data_status=sorted({r['data_status'] for r in train + val}))
    write_json(out / 'manifest.json', record)
    return record
