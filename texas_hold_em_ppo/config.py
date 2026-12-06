
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class TrainConfig:
    episodes: int = 10_000_000
    seed: int = 0

    # --- PPO ---
    # lr: float = 3e-4
    # gamma: float = 1.0
    # gae_lambda: float = 0.95
    # #rollout_steps: int = 4096
    # rollout_steps: int = 8192
    # batch_size: int = 1024
    # #update_epochs: int = 4
    # update_epochs: int = 6
    # clip_range: float = 0.2
    # value_coef: float = 0.5
    # entropy_coef: float = 0.05
    lr: float = 2e-4                # Mniej podatności na szum i pecha
    gamma: float = 1.0               # Idealnie dla pokera (brak dyskontowania puli)
    gae_lambda: float = 0.98         # Ok, można ew. podnieść do 0.98
    rollout_steps: int = 16384       # Większa próbka rozdań przed aktualizacją
    batch_size: int = 2048           # Stabilniejszy gradient
    update_epochs: int = 6         # Mniejsze ryzyko przeuczenia na jednym rolloucie
    clip_range: float = 0.15         # Bardziej zachowawcze aktualizacje polityki
    value_coef: float = 0.5          # Ok
    entropy_coef: float = 0.10       # Kluczowa zmiana (docelowo schodzić do 0.001)

    entropy_stage2_episode: int = 500_000
    entropy_stage3_episode: int = 1_000_000

    entropy_stage2_coef: float = 0.05
    entropy_stage3_coef: float = 0.01


    #entropy_coef: float = 0.10
    reward_scale: float = 1.0
    #reward_scale: float = 0.1
    grad_clip: float = 0.5

    # # --- przeciwnicy: etap poczatkowy ---
    # random_opponent_prob: float = 0.20
    # aggressive_opponent_prob: float = 0.30
    # monte_carlo_opponent_prob: float = 0.10
    # heuristic_opponent_prob: float = 0.35
    # selfplay_opponent_prob: float = 0.05

    # # Self-play: 10%, 25%, 40%, 55%; pozostale wagi proporcjonalnie.
    # selfplay_stage2_episode: int = 200_000
    # selfplay_stage3_episode: int = 700_000
    # selfplay_stage4_episode: int = 1_200_000

    # selfplay_stage2_prob: float = 0.20
    # selfplay_stage3_prob: float = 0.30
    # selfplay_stage4_prob: float = 0.40

    # --- przeciwnicy: etap początkowy ---
    ###################################################
    # random_opponent_prob: float = 0.10
    # aggressive_opponent_prob: float = 0.30
    # monte_carlo_opponent_prob: float = 0.05
    # heuristic_opponent_prob: float = 0.50
    # selfplay_opponent_prob: float = 0.05

    # # Harmonogram zmian
    # selfplay_stage2_episode: int = 250_000
    # selfplay_stage3_episode: int = 500_000
    # selfplay_stage4_episode: int = 750_000
    # selfplay_stage5_episode: int = 1_000_000

    # monte_carlo_stage2_episode: int = 250_000
    # monte_carlo_stage3_episode: int = 500_000
    # monte_carlo_stage4_episode: int = 750_000
    # monte_carlo_stage5_episode: int = 1_000_000

    # # Docelowe prawdopodobieństwa
    # selfplay_stage2_prob: float = 0.15
    # selfplay_stage3_prob: float = 0.30
    # selfplay_stage4_prob: float = 0.50
    # selfplay_stage5_prob: float = 0.75

    # monte_carlo_stage2_prob: float = 0.30
    # monte_carlo_stage3_prob: float = 0.40
    # monte_carlo_stage4_prob: float = 0.40
    # monte_carlo_stage5_prob: float = 0.15

    random_opponent_prob: float = 0.05
    aggressive_opponent_prob: float = 0.05
    monte_carlo_opponent_prob: float = 0.65
    heuristic_opponent_prob: float = 0.2
    selfplay_opponent_prob: float = 0.05

    # Harmonogram zmian
    selfplay_stage2_episode: int = 500_000
    selfplay_stage3_episode: int = 750_000
    selfplay_stage4_episode: int = 1_000_000
    selfplay_stage5_episode: int = 1_500_000

    monte_carlo_stage2_episode: int = 500_000
    monte_carlo_stage3_episode: int = 750_000
    monte_carlo_stage4_episode: int = 1_000_000
    monte_carlo_stage5_episode: int = 1_500_000

    # Docelowe prawdopodobieństwa
    selfplay_stage2_prob: float = 0.10
    selfplay_stage3_prob: float = 0.20
    selfplay_stage4_prob: float = 0.30
    selfplay_stage5_prob: float = 0.40

    monte_carlo_stage2_prob: float = 0.50
    monte_carlo_stage3_prob: float = 0.40
    monte_carlo_stage4_prob: float = 0.40
    monte_carlo_stage5_prob: float = 0.40

    snapshot_every: int = 10_000
    #pool_size: int = 10
    pool_size: int = 50
    
    


    # --- ewaluacja i zapis ---
    eval_every: int = 20_000
    eval_hands_per_seat: int = 1000
    #eval_hands_per_seat: int = 200

    eval_hands_overrides: dict = field(
        default_factory=lambda: {"monte_carlo": 50}
    )

    eval_baselines: tuple = (
        "random",
        "heuristic",
        "monte_carlo",
        "aggressive"
    )

    reward_log_every: int = 1_000


    def entropy_coefficient(self, episode: int) -> float:
        if episode >= self.entropy_stage3_episode:
            return self.entropy_stage3_coef

        if episode >= self.entropy_stage2_episode:
            return self.entropy_stage2_coef

        return self.entropy_coef

    def selfplay_probability(self, episode: int) -> float:
        if episode >= self.selfplay_stage5_episode:
            return self.selfplay_stage5_prob
        
        if episode >= self.selfplay_stage4_episode:
            return self.selfplay_stage4_prob

        if episode >= self.selfplay_stage3_episode:
            return self.selfplay_stage3_prob

        if episode >= self.selfplay_stage2_episode:
            return self.selfplay_stage2_prob

        return self.selfplay_opponent_prob

    def monte_carlo_probability(self, episode: int) -> float:
        if episode >= self.monte_carlo_stage5_episode:
            return self.monte_carlo_stage5_prob

        if episode >= self.monte_carlo_stage4_episode:
            return self.monte_carlo_stage4_prob

        if episode >= self.monte_carlo_stage3_episode:
            return self.monte_carlo_stage3_prob

        if episode >= self.monte_carlo_stage2_episode:
            return self.monte_carlo_stage2_prob

        return self.monte_carlo_opponent_prob

    def to_dict(self) -> dict:
        d = asdict(self)
        d["eval_baselines"] = list(d["eval_baselines"])
        return d
