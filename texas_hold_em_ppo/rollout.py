
"""On-policy buffer of complete learner trajectories."""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Step:
    actor_state: np.ndarray
    critic_state: np.ndarray
    mask: np.ndarray
    action: int
    log_prob: float
    value: float
    reward: float = 0.0


class RolloutBuffer:
    def __init__(self):
        self.steps = []
        self.advantages = []
        self.returns = []

    def __len__(self):
        return len(self.steps)

    def add_hand(self, steps, gamma, lam):
        """
        Calculates GAE independently for each completed hand.

        Terminal value is zero. No advantage propagation
        between different poker hands.
        """

        advantage = 0.0
        next_value = 0.0
        advantages = []

        for step in reversed(steps):
            delta = (
                step.reward
                + gamma * next_value
                - step.value
            )

            advantage = (
                delta
                + gamma * lam * advantage
            )

            advantages.append(advantage)
            next_value = step.value

        advantages.reverse()

        self.steps.extend(steps)
        self.advantages.extend(advantages)

        self.returns.extend(
            advantage + step.value
            for advantage, step in zip(advantages, steps)
        )

    def tensors(self):
        if not self.steps:
            raise ValueError("Cannot create tensors from empty buffer")

        steps = self.steps

        actor_states = torch.tensor(
            np.stack([s.actor_state for s in steps]),
            dtype=torch.float32
        )

        critic_states = torch.tensor(
            np.stack([s.critic_state for s in steps]),
            dtype=torch.float32
        )

        masks = torch.tensor(
            np.stack([s.mask for s in steps]),
            dtype=torch.bool
        )

        actions = torch.tensor(
            [s.action for s in steps],
            dtype=torch.long
        )

        old_log_probs = torch.tensor(
            [s.log_prob for s in steps],
            dtype=torch.float32
        )

        advantages = torch.tensor(
            self.advantages,
            dtype=torch.float32
        )

        returns = torch.tensor(
            self.returns,
            dtype=torch.float32
        )

        return (
            actor_states,
            critic_states,
            masks,
            actions,
            old_log_probs,
            advantages,
            returns
        )

    def clear(self):
        self.steps.clear()
        self.advantages.clear()
        self.returns.clear()
