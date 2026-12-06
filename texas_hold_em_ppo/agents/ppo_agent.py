
"""Asymmetric masked categorical actor-critic for heads-up limit Hold'em."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ..cards import HandTracker, N_CARDS
from ..env import OBS_DIM, N_ACTIONS
from .base import Agent


# Actor sees only information available during normal gameplay.
MODEL_OBS_DIM = 2 * N_CARDS + OBS_DIM - N_CARDS + N_ACTIONS

# Critic additionally receives the opponent's two private cards.
CRITIC_OBS_DIM = MODEL_OBS_DIM + N_CARDS


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()

        # --------------------------------------------------
        # ACTOR
        # Input: normal observation, without opponent cards.
        # --------------------------------------------------

        self.actor_backbone = nn.Sequential(
            nn.Linear(MODEL_OBS_DIM, 256),
            nn.LayerNorm(256),
            nn.SiLU(),

            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU()
        )

        self.actor = nn.Linear(128, N_ACTIONS)

        # --------------------------------------------------
        # CRITIC
        # Input: normal observation + opponent hole cards.
        # --------------------------------------------------

        self.critic_backbone = nn.Sequential(
            nn.Linear(CRITIC_OBS_DIM, 512),
            nn.LayerNorm(512),
            nn.SiLU(),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU()
        )

        self.critic = nn.Linear(256, 1)

        # --------------------------------------------------
        # Initialization
        # --------------------------------------------------

        for network in (
            self.actor_backbone,
            self.critic_backbone
        ):
            for layer in network:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(
                        layer.weight,
                        2 ** 0.5
                    )
                    nn.init.zeros_(layer.bias)

        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.zeros_(self.actor.bias)

        nn.init.orthogonal_(self.critic.weight, 1.0)
        nn.init.zeros_(self.critic.bias)

    def forward(self, actor_obs, critic_obs):
        """
        actor_obs:  [batch, MODEL_OBS_DIM]
        critic_obs: [batch, CRITIC_OBS_DIM]
        """

        actor_features = self.actor_backbone(actor_obs)
        critic_features = self.critic_backbone(critic_obs)

        logits = self.actor(actor_features)
        value = self.critic(critic_features).squeeze(-1)

        return logits, value

    def policy_distribution(self, actor_obs, action_mask):
        """
        Actor-only inference.
        Does not require access to opponent cards.
        """

        actor_features = self.actor_backbone(actor_obs)
        logits = self.actor(actor_features)

        mask = action_mask.bool()

        if not mask.any(dim=-1).all():
            raise ValueError("Empty legal action mask")

        dist = Categorical(
            logits=logits.masked_fill(~mask, -torch.inf)
        )

        return dist

    def distribution(self, actor_obs, critic_obs, action_mask):
        """
        Training distribution.

        Actor receives normal observation.
        Critic receives privileged observation.
        """

        logits, value = self(actor_obs, critic_obs)

        mask = action_mask.bool()

        if not mask.any(dim=-1).all():
            raise ValueError("Empty legal action mask")

        dist = Categorical(
            logits=logits.masked_fill(~mask, -torch.inf)
        )

        return dist, value


class PPOAgent(Agent):
    name = "ppo"

    def __init__(self, name="ppo", deterministic=False):
        self.net = ActorCritic()
        self.tracker = HandTracker()

        self.name = name
        self.deterministic = deterministic

    def reset(self):
        self.tracker.reset()

    def encode(self, obs, mask):
        """
        Encodes information available to the actor.

        Returns:
            actor_state: [MODEL_OBS_DIM]
        """

        raw = np.asarray(obs, dtype=np.float32).reshape(-1)
        legal = np.asarray(mask, dtype=np.float32).reshape(-1)

        if (
            raw.size != OBS_DIM
            or legal.size != N_ACTIONS
            or not legal.any()
        ):
            raise ValueError("Invalid observation or action mask")

        self.tracker.update(raw)

        hole = np.zeros(N_CARDS, dtype=np.float32)
        board = np.zeros(N_CARDS, dtype=np.float32)

        if self.tracker.hole is not None:
            hole[list(self.tracker.hole)] = 1

            board[self.tracker.board] = 1

        actor_state = np.concatenate(
            (
                hole,
                board,
                raw[N_CARDS:],
                legal
            )
        ).astype(np.float32)

        if actor_state.size != MODEL_OBS_DIM:
            raise ValueError(
                f"Invalid actor state dimension: "
                f"{actor_state.size}, expected {MODEL_OBS_DIM}"
            )

        return actor_state

    @staticmethod
    def encode_critic(actor_state, opponent_hole):
        """
        Extends actor observation with opponent's private cards.

        opponent_hole:
            Iterable containing exactly two card indices.
            Each index must be in [0, N_CARDS).

        Returns:
            critic_state: [CRITIC_OBS_DIM]
        """

        actor_state = np.asarray(
            actor_state,
            dtype=np.float32
        ).reshape(-1)

        if actor_state.size != MODEL_OBS_DIM:
            raise ValueError("Invalid actor state dimension")

        cards = np.asarray(
            list(opponent_hole),
            dtype=np.int64
        ).reshape(-1)

        if cards.size != 2:
            raise ValueError(
                "Opponent must have exactly two hole cards"
            )

        if np.any(cards < 0) or np.any(cards >= N_CARDS):
            raise ValueError("Invalid opponent card index")

        if cards[0] == cards[1]:
            raise ValueError("Opponent cards must be different")

        opponent_encoding = np.zeros(
            N_CARDS,
            dtype=np.float32
        )

        opponent_encoding[cards] = 1.0

        critic_state = np.concatenate(
            (actor_state, opponent_encoding)
        ).astype(np.float32)

        if critic_state.size != CRITIC_OBS_DIM:
            raise ValueError("Invalid critic state dimension")

        return critic_state

    @torch.no_grad()
    def sample(
        self,
        actor_state,
        critic_state,
        mask,
        deterministic=False
    ):
        """
        Samples an action during training.

        IMPORTANT:
        critic_state must contain the actual opponent cards.
        """

        actor_tensor = torch.as_tensor(
            actor_state,
            dtype=torch.float32
        )

        critic_tensor = torch.as_tensor(
            critic_state,
            dtype=torch.float32
        )

        mask_tensor = torch.as_tensor(
            mask,
            dtype=torch.bool
        )

        if actor_tensor.numel() != MODEL_OBS_DIM:
            raise ValueError("Invalid actor state")

        if critic_tensor.numel() != CRITIC_OBS_DIM:
            raise ValueError("Invalid critic state")

        dist, value = self.net.distribution(
            actor_tensor,
            critic_tensor,
            mask_tensor
        )

        action = (
            dist.probs.argmax()
            if deterministic
            else dist.sample()
        )

        log_prob = dist.log_prob(action)

        return (
            int(action.item()),
            float(log_prob.item()),
            float(value.item())
        )

    @torch.no_grad()
    def act(self, obs, mask):
        """
        Normal gameplay / evaluation.

        The actor does not receive opponent cards.
        """

        actor_state = self.encode(obs, mask)

        actor_tensor = torch.as_tensor(
            actor_state,
            dtype=torch.float32
        )

        mask_tensor = torch.as_tensor(
            mask,
            dtype=torch.bool
        )

        dist = self.net.policy_distribution(
            actor_tensor,
            mask_tensor
        )

        if self.deterministic:
            action = dist.probs.argmax()
        else:
            action = dist.sample()

        return int(action.item())

    def snapshot(self, name=None):
        clone = copy.deepcopy(self)

        clone.reset()
        clone.net.eval()
        clone.net.requires_grad_(False)

        clone.name = name or "ppo_snapshot"

        return clone

    def save(self, path, extra=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "format": "ppo-asymmetric-v2",
                "actor_obs_dim": MODEL_OBS_DIM,
                "critic_obs_dim": CRITIC_OBS_DIM,
                "n_actions": N_ACTIONS,
                "model_state": self.net.state_dict(),
                "extra": extra or {}
            },
            path
        )

    @classmethod
    def load(cls, path, name="ppo", deterministic=False):
        data = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        if (
            data.get("format") != "ppo-asymmetric-v2"
            or data.get("actor_obs_dim") != MODEL_OBS_DIM
            or data.get("critic_obs_dim") != CRITIC_OBS_DIM
            or data.get("n_actions") != N_ACTIONS
        ):
            raise ValueError(
                "Expected a compatible asymmetric PPO checkpoint"
            )

        agent = cls(name, deterministic)

        agent.net.load_state_dict(data["model_state"])
        agent.net.eval()

        return agent
