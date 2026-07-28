"""Policy/value net for the poke-engine obs (full-info, no presence vector).

Same DeepSets shape as vgc/model.py (shared per-mon encoder -> mean pool -> trunk over
[pooled | our active | global] -> masked policy + value), sized for the engine encoding.
Kept separate because the engine obs layout differs (12 always-present tokens, no presence).
"""

import torch
import torch.nn as nn

from vgc.engine.encode_engine import GLOBAL_DIM, N_TOKENS, TOKEN_DIM
from vgc.engine.env_engine import ACTION_DIM

MON_EMB = 128
TRUNK = 256


class EnginePolicyValueNet(nn.Module):
    def __init__(self, mon_emb: int = MON_EMB, trunk: int = TRUNK):
        super().__init__()
        self.mon_encoder = nn.Sequential(
            nn.Linear(TOKEN_DIM, mon_emb), nn.ReLU(),
            nn.Linear(mon_emb, mon_emb), nn.ReLU(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(mon_emb * 2 + GLOBAL_DIM, trunk), nn.ReLU(),
            nn.Linear(trunk, trunk), nn.ReLU(),
        )
        self.policy_head = nn.Linear(trunk, ACTION_DIM)
        self.value_head = nn.Linear(trunk, 1)

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor = None):
        tokens = obs[:, :N_TOKENS * TOKEN_DIM].reshape(-1, N_TOKENS, TOKEN_DIM)
        glob = obs[:, N_TOKENS * TOKEN_DIM:]
        emb = self.mon_encoder(tokens)               # [B, 12, MON_EMB]
        pooled = emb.mean(dim=1)                      # all tokens present (full info)
        active = emb[:, 0, :]                         # our active = slot 0
        feats = self.trunk(torch.cat([pooled, active, glob], dim=-1))
        logits = self.policy_head(feats)
        if action_mask is not None:
            logits = logits.masked_fill(action_mask < 0.5, -1e9)
        value = self.value_head(feats).squeeze(-1)
        return logits, value
