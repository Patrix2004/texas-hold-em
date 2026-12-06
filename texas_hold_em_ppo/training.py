
"""Asymmetric PPO training with progressive self-play, evaluation and checkpoints."""
from __future__ import annotations

import argparse
import json
import random
import signal
from collections import deque
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from .agents.ppo_agent import PPOAgent
from .config import TrainConfig
from .env import (
    SEATS,
    get_betting_info,
    get_opponent_hole_cards,
    make_env,
)
from .evaluation import evaluate_against, EVAL_SEED
from .plotting import plot_training_curves
from .rollout import RolloutBuffer, Step
from .utils import make_baseline


RESUME_FORMAT = "ppo-asymmetric-resume-v2"


def seeded_baseline(name, seed):
    return make_baseline(
        name,
        **({} if name == "aggressive" else {"seed": seed})
    )


def monte_carlo_probability(cfg, episode):
    """
    Supports a scheduled Monte Carlo probability if configured.
    Otherwise uses monte_carlo_opponent_prob as a constant.
    """
    method = getattr(cfg, "monte_carlo_probability", None)

    if callable(method):
        return float(method(episode))

    return float(cfg.monte_carlo_opponent_prob)


def get_opponent_weights(cfg, episode):
    """
    Returns probabilities for all opponent types.

    Self-play and Monte Carlo have independently controlled
    probabilities. Remaining probability is distributed
    proportionally among random, aggressive and heuristic.
    """

    selfplay_prob = float(cfg.selfplay_probability(episode))
    mc_prob = monte_carlo_probability(cfg, episode)

    if not 0.0 <= selfplay_prob <= 1.0:
        raise ValueError(f"Invalid self-play probability: {selfplay_prob}")

    if not 0.0 <= mc_prob <= 1.0:
        raise ValueError(f"Invalid Monte Carlo probability: {mc_prob}")

    remaining = 1.0 - selfplay_prob - mc_prob

    if remaining < -1e-8:
        raise ValueError(
            f"Self-play ({selfplay_prob:.3f}) + Monte Carlo "
            f"({mc_prob:.3f}) exceeds 100% at episode {episode}"
        )

    remaining = max(0.0, remaining)

    base_weights = {
        "random": float(cfg.random_opponent_prob),
        "aggressive": float(cfg.aggressive_opponent_prob),
        "heuristic": float(cfg.heuristic_opponent_prob),
    }

    if any(w < 0 for w in base_weights.values()):
        raise ValueError("Opponent probabilities cannot be negative")

    base_sum = sum(base_weights.values())

    if remaining > 1e-8 and base_sum <= 0:
        raise ValueError("Remaining opponent weights sum to zero")

    weights = {
        name: remaining * weight / base_sum
        for name, weight in base_weights.items()
    }

    weights["monte_carlo"] = mc_prob

    return selfplay_prob, weights


def ppo_update(net, optimizer, buffer, cfg, episode=0):
    """
    PPO update using:
    - actor_states: normal observations
    - critic_states: observations with privileged information
    """

    entropy_coef = cfg.entropy_coefficient(episode)

    (
        actor_states,
        critic_states,
        masks,
        actions,
        old_log,
        advantages,
        returns,
    ) = buffer.tensors()

    # Normalize advantages.
    advantages = (
        advantages - advantages.mean()
    ) / (
        advantages.std(unbiased=False) + 1e-8
    )

    metrics = []

    for _ in range(cfg.update_epochs):

        permutation = torch.randperm(len(actor_states))

        for idx in permutation.split(cfg.batch_size):

            # Actor sees normal observation.
            # Critic sees privileged observation.
            dist, values = net.distribution(
                actor_states[idx],
                critic_states[idx],
                masks[idx]
            )

            log = dist.log_prob(actions[idx])

            ratio = (log - old_log[idx]).exp()

            unclipped = ratio * advantages[idx]

            clipped = (
                ratio.clamp(
                    1 - cfg.clip_range,
                    1 + cfg.clip_range
                ) * advantages[idx]
            )

            policy_loss = -torch.minimum(
                unclipped,
                clipped
            ).mean()

            value_loss = (
                values - returns[idx]
            ).square().mean()

            entropy = dist.entropy().mean()

            loss = (
                policy_loss
                + cfg.value_coef * value_loss
                - entropy_coef * entropy
            )

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                net.parameters(),
                cfg.grad_clip
            )

            optimizer.step()

            with torch.no_grad():
                approx_kl = (
                    old_log[idx] - log
                ).mean().item()

                clip_fraction = (
                    (ratio - 1).abs() > cfg.clip_range
                ).float().mean().item()

            metrics.append([
                loss.item(),
                policy_loss.item(),
                value_loss.item(),
                entropy.item(),
                clip_fraction,
                approx_kl,
            ])

    result = dict(
        zip(
            (
                "loss",
                "policy_loss",
                "value_loss",
                "entropy",
                "clip_fraction",
                "approx_kl",
            ),
            np.mean(metrics, axis=0).tolist()
        )
    )

    # Explained variance of the asymmetric critic.
    with torch.no_grad():

        predictions = torch.cat([
            net(actor_batch, critic_batch)[1]
            for actor_batch, critic_batch in zip(
                actor_states.split(cfg.batch_size),
                critic_states.split(cfg.batch_size)
            )
        ])

        target_var = returns.var(unbiased=False).item()

        if target_var > 1e-12:
            result["explained_variance"] = (
                1.0
                - (returns - predictions).var(unbiased=False).item()
                / target_var
            )
        else:
            result["explained_variance"] = None

    result["entropy_coef"] = entropy_coef

    return result


class Trainer:

    def __init__(self, agent, cfg, out_dir):

        self.agent = agent
        self.cfg = cfg

        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = torch.optim.Adam(
            agent.net.parameters(),
            lr=cfg.lr,
            eps=1e-5
        )

        self.buffer = RolloutBuffer()

        self.pool = [agent.snapshot()]

        self.weights = {
            "random": cfg.random_opponent_prob,
            "aggressive": cfg.aggressive_opponent_prob,
            "monte_carlo": cfg.monte_carlo_opponent_prob,
            "heuristic": cfg.heuristic_opponent_prob,
        }

        if any(w < 0 for w in self.weights.values()):
            raise ValueError("Opponent weights cannot be negative")

        if abs(
            sum(self.weights.values())
            + cfg.selfplay_opponent_prob
            - 1.0
        ) > 1e-8:
            raise ValueError("Invalid initial opponent weights")

        if min(
            cfg.rollout_steps,
            cfg.batch_size,
            cfg.update_epochs,
            cfg.eval_every,
            cfg.snapshot_every,
            cfg.pool_size,
            cfg.reward_log_every,
            cfg.eval_hands_per_seat,
            cfg.episodes,
        ) <= 0:
            raise ValueError("Invalid training configuration")

        self.opponents = {
            name: seeded_baseline(name, cfg.seed + i + 100)
            for i, name in enumerate(self.weights)
        }

        self.env = make_env()

        self.completed = 0
        self.transitions = 0
        self.training_steps = 0

        self.best_score = -float("inf")

        self.recent_rewards = deque(maxlen=5000)

        self.history = {
            "config": cfg.to_dict(),
            "reward_points": [],
            "loss": [],
            "entropy": [],
            "updates": [],
            "eval": [],
        }

    # --------------------------------------------------
    # PLAY ONE COMPLETE HAND
    # --------------------------------------------------

    def play_episode(self, episode):

        learner = SEATS[episode % 2]

        selfplay_prob, weights = get_opponent_weights(
            self.cfg,
            episode
        )

        if random.random() < selfplay_prob:

            opponent = random.choice(self.pool)

        else:

            name = random.choices(
                list(weights.keys()),
                weights=list(weights.values())
            )[0]

            opponent = self.opponents[name]

        self.env.reset(
            seed=random.randrange(2**31)
        )

        self.agent.reset()
        opponent.reset()

        steps = []
        total = 0.0

        for seat in self.env.agent_iter():

            obs, reward, terminated, truncated, _ = (
                self.env.last()
            )

            if seat == learner:

                total += float(reward)

                if steps:
                    steps[-1].reward += (
                        float(reward) * self.cfg.reward_scale
                    )

            if terminated or truncated:
                self.env.step(None)
                continue

            mask = obs["action_mask"]
            raw = obs["observation"]

            if seat == learner:

                # --------------------------------------
                # ACTOR OBSERVATION
                # No opponent hole cards.
                # --------------------------------------

                actor_state = self.agent.encode(
                    raw,
                    mask
                )

                # --------------------------------------
                # PRIVILEGED CRITIC OBSERVATION
                # Includes opponent's actual hole cards.
                # --------------------------------------

                opponent_cards = get_opponent_hole_cards(
                    self.env,
                    learner
                )

                critic_state = self.agent.encode_critic(
                    actor_state,
                    opponent_cards
                )

                # --------------------------------------
                # SAMPLE ACTION
                # Actor uses actor_state.
                # Critic uses critic_state.
                # --------------------------------------

                action, log, value = self.agent.sample(
                    actor_state,
                    critic_state,
                    mask
                )

                steps.append(
                    Step(
                        actor_state=actor_state,
                        critic_state=critic_state,
                        mask=np.array(mask, copy=True),
                        action=action,
                        log_prob=log,
                        value=value,
                    )
                )

            else:

                if hasattr(opponent, "set_betting_info"):

                    opponent.set_betting_info(
                        get_betting_info(self.env, seat)
                    )

                action = opponent.act(raw, mask)

            self.env.step(action)

        # GAE is calculated independently for this hand.
        self.buffer.add_hand(
            steps,
            self.cfg.gamma,
            self.cfg.gae_lambda
        )

        self.transitions += len(steps)

        return total

    # --------------------------------------------------
    # PPO UPDATE
    # --------------------------------------------------

    def update(self):

        if not len(self.buffer):
            return

        metrics = ppo_update(
            self.agent.net,
            self.optimizer,
            self.buffer,
            self.cfg,
            self.completed
        )

        self.buffer.clear()

        self.training_steps += 1

        self.history["loss"].append([
            self.training_steps,
            metrics["loss"]
        ])

        self.history["entropy"].append([
            self.completed,
            metrics["entropy"]
        ])

        self.history["updates"].append({
            "episode": self.completed,
            "update": self.training_steps,
            **metrics
        })

    # --------------------------------------------------
    # EVALUATION
    # --------------------------------------------------

    def evaluate(self):

        baselines = {
            name: seeded_baseline(
                name,
                self.cfg.seed + 10000 + i
            )
            for i, name in enumerate(self.cfg.eval_baselines)
        }

        # Evaluation uses actor-only inference.
        # Opponent private cards are NOT provided to the actor.
        with torch.random.fork_rng(devices=[]):

            torch.manual_seed(
                self.cfg.seed + EVAL_SEED
            )

            results = evaluate_against(
                self.agent.snapshot(),
                baselines,
                self.cfg.eval_hands_per_seat,
                self.cfg.eval_hands_overrides,
                seed=EVAL_SEED,
                agent_name="ppo"
            )

        summaries = {
            name: result.summary()
            for name, result in results.items()
        }

        score = float(
            np.mean([
                result.mean
                for result in results.values()
            ])
        )

        self.history["eval"].append({
            "episode": self.completed,
            "baselines": summaries,
            "score": score,
            "selfplay_probability": self.cfg.selfplay_probability(
                self.completed
            ),
            "monte_carlo_probability": monte_carlo_probability(
                self.cfg,
                self.completed
            ),
        })

        self.save_model("latest.pth")

        if score > self.best_score:

            self.best_score = score
            self.save_model("best.pth")

        tqdm.write(
            f"[ep {self.completed}] score={score:+.3f} | "
            + " | ".join(
                f"{name}: {result.mean:+.3f} "
                f"(WR {result.win_rate:.2f})"
                for name, result in results.items()
            )
        )

        self.save_state()
        self.dump_history()

    # --------------------------------------------------
    # MODEL CHECKPOINTS
    # --------------------------------------------------

    def save_model(self, name):

        path = self.out_dir / name
        tmp = path.with_suffix(".tmp")

        self.agent.save(
            tmp,
            {"episode": self.completed}
        )

        tmp.replace(path)

    # --------------------------------------------------
    # FULL TRAINING STATE
    # --------------------------------------------------

    def save_state(self):

        data = {
            "format": RESUME_FORMAT,
            "config": self.cfg.to_dict(),

            "model": self.agent.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),

            "pool": [
                agent.net.state_dict()
                for agent in self.pool
            ],

            "completed": self.completed,
            "transitions": self.transitions,
            "training_steps": self.training_steps,

            "best_score": self.best_score,

            "history": self.history,
            "recent_rewards": list(self.recent_rewards),

            "buffer": self.buffer,

            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),

            "opponent_rng": {
                name: agent.rng.getstate()
                for name, agent in self.opponents.items()
                if hasattr(agent, "rng")
            },
        }

        tmp = self.out_dir / "resume.tmp"

        torch.save(data, tmp)

        tmp.replace(
            self.out_dir / "resume.pth"
        )

    def load_training_state(self):

        path = self.out_dir / "resume.pth"

        if not path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {path}"
            )

        data = torch.load(
            path,
            map_location="cpu",
            weights_only=False
        )

        if data.get("format") != RESUME_FORMAT:
            raise ValueError(
                "Incompatible checkpoint. "
                "Start a new asymmetric PPO experiment."
            )

        # Check configuration consistency.
        for key, value in data["config"].items():

            if key in (
                "episodes",
                "rollout_steps",
                "entropy_coef",
                "pool_size",
                "update_epochs",
                "eval_hands_per_seat",
            ):
                continue

            if self.cfg.to_dict().get(key) != value:
                raise ValueError(
                    f"Changed configuration: {key}"
                )

        self.agent.net.load_state_dict(
            data["model"]
        )

        self.optimizer.load_state_dict(
            data["optimizer"]
        )

        self.pool = []

        for weights in data["pool"]:

            snapshot = self.agent.snapshot()

            snapshot.net.load_state_dict(weights)

            self.pool.append(snapshot)

        for key in (
            "completed",
            "transitions",
            "training_steps",
            "best_score",
            "history",
            "buffer",
        ):
            setattr(self, key, data[key])

        self.recent_rewards = deque(
            data["recent_rewards"],
            maxlen=5000
        )

        random.setstate(data["python_rng"])
        np.random.set_state(data["numpy_rng"])
        torch.set_rng_state(data["torch_rng"])

        for name, state in data["opponent_rng"].items():

            if name in self.opponents and hasattr(
                self.opponents[name], "rng"
            ):
                self.opponents[name].rng.setstate(state)

        tqdm.write(
            f"Resumed asymmetric PPO at episode {self.completed}"
        )

    # --------------------------------------------------
    # HISTORY AND PLOTS
    # --------------------------------------------------

    def dump_history(self):

        tmp = self.out_dir / "history.tmp"

        tmp.write_text(
            json.dumps(
                self.history,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        tmp.replace(
            self.out_dir / "history.json"
        )

        plot_training_curves(
            self.history,
            self.out_dir / f"training_curves_{self.completed}.png"
        )

    # --------------------------------------------------
    # MAIN TRAINING LOOP
    # --------------------------------------------------

    def run(self):

        stop = False

        def request_stop(*_):
            nonlocal stop
            stop = True

        old_handler = signal.signal(
            signal.SIGINT,
            request_stop
        )

        try:

            with tqdm(
                total=self.cfg.episodes,
                initial=self.completed,
                unit="hand"
            ) as bar:

                while (
                    self.completed < self.cfg.episodes
                    and not stop
                ):

                    reward = self.play_episode(
                        self.completed
                    )

                    self.completed += 1
                    n = self.completed

                    self.recent_rewards.append(reward)

                    if (
                        len(self.buffer) >= self.cfg.rollout_steps
                        or n % self.cfg.eval_every == 0
                    ):
                        self.update()

                    if n % self.cfg.snapshot_every == 0:

                        self.pool.append(
                            self.agent.snapshot()
                        )

                        self.pool = self.pool[
                            -self.cfg.pool_size:
                        ]

                    if n % self.cfg.reward_log_every == 0:

                        self.history["reward_points"].append([
                            n,
                            float(np.mean(self.recent_rewards))
                        ])

                    if n % self.cfg.eval_every == 0:
                        self.evaluate()

                    bar.update(1)

                    if n % 100 == 0:

                        selfplay_prob, weights = (
                            get_opponent_weights(
                                self.cfg,
                                n
                            )
                        )

                        bar.set_postfix(
                            rollout=len(self.buffer),
                            updates=self.training_steps,
                            pool=len(self.pool),
                            ent_coef=self.cfg.entropy_coefficient(n),
                            selfplay=round(selfplay_prob, 3),
                            monte_carlo=round(
                                weights["monte_carlo"], 3
                            ),
                        )

            if self.completed == self.cfg.episodes:

                self.update()

                if (
                    not self.history["eval"]
                    or self.history["eval"][-1]["episode"]
                    != self.completed
                ):
                    self.evaluate()

            self.save_model("final.pth")
            self.save_state()
            self.dump_history()

        finally:

            signal.signal(
                signal.SIGINT,
                old_handler
            )

            self.env.close()


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out-dir",
        default="runs/ppo_asymmetric"
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--episodes",
        type=int
    )

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    cfg = TrainConfig()

    if args.smoke:

        cfg.episodes = 30
        cfg.rollout_steps = 32
        cfg.batch_size = 16
        cfg.eval_every = 30
        cfg.eval_hands_per_seat = 2
        cfg.eval_hands_overrides = {
            "monte_carlo": 2
        }
        cfg.reward_log_every = 5
        cfg.snapshot_every = 10

    if args.episodes is not None:
        cfg.episodes = args.episodes

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    torch.set_num_threads(1)

    trainer = Trainer(
        PPOAgent(),
        cfg,
        args.out_dir
    )

    if args.resume:
        trainer.load_training_state()

    trainer.run()


if __name__ == "__main__":
    main()
