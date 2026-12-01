"""Heads-up Cambio: game engine, RL environment and evaluation tools."""
from .engine import (CambioGame, N_ACTIONS, MAX_SLOTS, DECK_MEAN, action_name,
                     card_name, own, opp)
from .obs import OBS_DIM, encode
from .policies import HeuristicPolicy, RandomPolicy, SB3Policy
from .evaluate import (MatchResult, payoff_matrix, play_game, play_match,
                       solve_zero_sum)

__all__ = [
    "CambioGame", "N_ACTIONS", "MAX_SLOTS", "DECK_MEAN", "OBS_DIM",
    "action_name", "card_name", "own", "opp", "encode",
    "HeuristicPolicy", "RandomPolicy", "SB3Policy",
    "MatchResult", "payoff_matrix", "play_game", "play_match", "solve_zero_sum",
]


def __getattr__(name):
    # import the Gymnasium env lazily so the engine works without gymnasium
    if name == "CambioEnv":
        from .env import CambioEnv
        return CambioEnv
    raise AttributeError(name)
