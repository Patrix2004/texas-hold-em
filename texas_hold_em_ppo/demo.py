from texas_hold_em_ppo.agents.ppo_agent import PPOAgent
from texas_hold_em_ppo.agents.monte_carlo_agent import MonteCarloAgent
from texas_hold_em_ppo.evaluation import play_demo_hand


def main():

    # Wytrenowany PPO
    checkpoint_path = "runs/ppo_asymmetric/final.pth"

    agent = PPOAgent.load(
        checkpoint_path,
        name="PPO",
        deterministic=True
    )

    # Oryginalny agent Monte Carlo
    opponent = MonteCarloAgent(
        n_simulations=300,
        raise_threshold=0.70,
        call_margin=0.05,
        seed=123
    )

    play_demo_hand(
        agent=agent,
        opponent=opponent,
        seed=69,
        delay=0.5
    )


if __name__ == "__main__":
    main()