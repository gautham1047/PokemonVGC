"""Phase 1 policy/value network, architected for the singles -> doubles transition.

The three stages mirror model_upgrade_plan.md sections 4:

1. Per-Pokemon encoder (SHARED, the transferable "crown jewel"): the same MLP is
   applied to every one of the 12 tokens. Learns "what is this Pokemon + its state".
   This is what we warm-start into the doubles model verbatim.
2. Permutation-invariant pooling: masked mean over present tokens. Going 1v1 -> 2v2 in
   doubles changes the number of tokens, NOT this layer's parameters -- exactly why we
   avoid any layer whose shape assumes one active Pokemon.
3. Heads: a small trunk consumes [pooled team state | our active mon's embedding |
   global field vector] and produces masked action logits + a value scalar. The heads
   are the parts expected to be (partly) retrained for doubles.

The active mon's own embedding is fed straight into the trunk (token slot 0) so the
policy can select that mon's moves; mean pooling alone would blur which mon is active.
In doubles this generalizes to feeding slots 0 and 1 (both active).
"""

import torch
import torch.nn as nn

from vgc.state_encoding import (ACTION_DIM, GLOBAL_DIM, N_TOKENS, OFF_GLOBAL,
                                OFF_PRESENCE, OFF_TOKENS, PRESENCE_LEN, TOKEN_DIM)

MON_EMB = 128
TRUNK = 256


def unpack_obs(obs: torch.Tensor):
    """Flat obs [B, OBS_DIM] -> (tokens [B, N_TOKENS, TOKEN_DIM],
    presence [B, N_TOKENS], global [B, GLOBAL_DIM])."""
    tokens = obs[:, OFF_TOKENS:OFF_TOKENS + N_TOKENS * TOKEN_DIM]
    tokens = tokens.reshape(-1, N_TOKENS, TOKEN_DIM)
    presence = obs[:, OFF_PRESENCE:OFF_PRESENCE + PRESENCE_LEN]
    glob = obs[:, OFF_GLOBAL:OFF_GLOBAL + GLOBAL_DIM]
    return tokens, presence, glob


class VGCPolicyValueNet(nn.Module):
    def __init__(self, mon_emb: int = MON_EMB, trunk: int = TRUNK):
        super().__init__()
        # Stage 1: shared per-Pokemon encoder (transferable).
        self.mon_encoder = nn.Sequential(
            nn.Linear(TOKEN_DIM, mon_emb), nn.ReLU(),
            nn.Linear(mon_emb, mon_emb), nn.ReLU(),
        )
        # Stage 3: trunk over [pooled | active | global].
        self.trunk = nn.Sequential(
            nn.Linear(mon_emb * 2 + GLOBAL_DIM, trunk), nn.ReLU(),
            nn.Linear(trunk, trunk), nn.ReLU(),
        )
        self.policy_head = nn.Linear(trunk, ACTION_DIM)
        self.value_head = nn.Linear(trunk, 1)

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor = None):
        tokens, presence, glob = unpack_obs(obs)
        emb = self.mon_encoder(tokens)                       # [B, N_TOKENS, MON_EMB]

        # Stage 2: masked mean pool over present tokens (permutation-invariant).
        mask = presence.unsqueeze(-1)                        # [B, N_TOKENS, 1]
        pooled = (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        active_emb = emb[:, 0, :]                             # our active = slot 0
        features = self.trunk(torch.cat([pooled, active_emb, glob], dim=-1))

        logits = self.policy_head(features)
        if action_mask is not None:
            logits = logits.masked_fill(action_mask < 0.5, -1e9)
        value = self.value_head(features).squeeze(-1)
        return logits, value
