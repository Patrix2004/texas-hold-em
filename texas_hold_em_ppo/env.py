
"""Stale srodowiska i publiczne informacje o licytacji."""
from __future__ import annotations

from dataclasses import dataclass

from .cards import N_CARDS


CALL, RAISE, FOLD, CHECK = 0, 1, 2, 3

ACTION_IDS = (CALL, RAISE, FOLD, CHECK)

ACTION_NAMES = {
    CALL: "call",
    RAISE: "raise",
    FOLD: "fold",
    CHECK: "check",
}

OBS_DIM = 72
N_ACTIONS = 4

SEATS = ("player_0", "player_1")


# def make_env():
#     from pettingzoo.classic import texas_holdem_v4
#     return texas_holdem_v4.env(num_players=2)

def make_env(render_mode=None, screen_height=700):
    from pettingzoo.classic import texas_holdem_v4

    return texas_holdem_v4.env(
        num_players=2,
        render_mode=render_mode,
        screen_height=screen_height
    )


@dataclass(frozen=True)
class BettingInfo:
    pot: float
    to_call: float
    pot_odds: float


def get_betting_info(env, seat: str) -> BettingInfo:
    if seat not in SEATS:
        raise ValueError(f"Nieznane miejsce: {seat}")

    base = env.unwrapped
    rlcard_env = base.env
    seat_index = SEATS.index(seat)

    raw = rlcard_env.get_state(seat_index)["raw_obs"]

    all_chips = [
        float(x) for x in raw["all_chips"]
    ]

    my_chips = float(raw["my_chips"])

    if len(all_chips) != len(SEATS):
        raise ValueError(
            f"Oczekiwano dwoch graczy: {all_chips}"
        )

    if any(x < 0 for x in all_chips):
        raise ValueError("Ujemne wklady graczy")

    if abs(all_chips[seat_index] - my_chips) > 1e-6:
        raise ValueError(
            "my_chips nie jest zgodne z all_chips"
        )

    pot = sum(all_chips)

    to_call = max(
        0.0,
        max(all_chips) - my_chips
    )

    pot_odds = (
        to_call / (pot + to_call)
        if to_call > 0
        else 0.0
    )

    return BettingInfo(
        pot=pot,
        to_call=to_call,
        pot_odds=pot_odds
    )


def get_opponent_hole_cards(env, learner_seat: str) -> tuple[int, ...]:
    from .cards import RANKS, SUITS

    if learner_seat not in SEATS:
        raise ValueError(f"Nieznane miejsce gracza: {learner_seat}")

    base = env.unwrapped
    rlcard_env = base.env

    learner_index = SEATS.index(learner_seat)
    opponent_index = 1 - learner_index

    players = rlcard_env.game.players
    opponent = players[opponent_index]

    cards = []

    for card in opponent.hand:
        # RLCard zwraca np. "DA", czyli dama? Nie:
        # pierwszy znak to kolor, drugi to ranga.
        card_code = str(card.get_index()).upper()

        if len(card_code) != 2:
            raise ValueError(
                f"Nieoczekiwany format karty RLCard: {card_code}"
            )

        suit = card_code[0].lower()
        rank = card_code[1]

        if suit not in SUITS or rank not in RANKS:
            raise ValueError(
                f"Nieznany kod karty RLCard: {card_code}"
            )

        card_id = SUITS.index(suit) * 13 + RANKS.index(rank)
        cards.append(card_id)

    if len(cards) != 2:
        raise ValueError(
            f"Przeciwnik powinien mieć 2 karty, otrzymano: {cards}"
        )

    return tuple(cards)