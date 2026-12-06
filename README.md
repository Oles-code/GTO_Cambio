# GTO_Cambio
Investigating game theory optimal strategies in the card game Cambio

## Rules of Heads-Up Cambio

Heads-Up Cambio is a two-player card game played with a standard 54-card deck, including two jokers. Each player starts with four face-down cards and privately looks at two of them. The goal is to finish with a lower score than the opponent.

### Turns

Players take turns. On a turn, a player either **draws** a card from the deck or **calls "Cambio"**.

After drawing, the player either:
- **Replaces** one of their own cards with the drawn card and discards the replaced card face-up, or
- **Discards** the drawn card and may use its special ability.

### Card values and special abilities

| Card        | Value | Special ability                                                  |
|-------------|-------|------------------------------------------------------------------|
| Joker       | 0     | None                                                             |
| Ace–5       | 1–5   | None                                                             |
| 6–7         | 6–7   | Look at one of your own cards                                    |
| 8–9         | 8–9   | Look at one of the opponent's cards                              |
| 10          | 10    | Swap entire hands with the opponent                              |
| Jack        | 11    | Swap one of your cards with one of the opponent's, without looking |
| Queen       | 12    | Look at one of the opponent's cards, then optionally swap it with one of yours |
| Black King  | −1    | None                                                             |
| Red King    | 20    | None                                                             |

The first card drawn is treated like any other draw. The discard pile starts empty. A player may call Cambio on any turn, including their first.

### Matching ("snapping")

After any discard, either player may try to match it: they name a card of the same rank in either hand.
- **Correct match:** the matched card is removed. If it was the opponent's card, the matching player also gives one of their own cards to the opponent. The giver chooses which card. It is slid across face-down: nobody looks at it, though either player may already know it from earlier.
- **Incorrect match:** the player who tried adds one face-down penalty card from the deck to their hand. Nobody looks at it.
- **One match per discard.** If both players try, the slower one also takes a penalty card.
- A matched card does **not** trigger its special ability.
- **Matching stays open while the discarded card is on top of the pile.** If a discarded special card is not matched straight away, a card that becomes known through its ability (e.g. discard a 7, peek at your own card, find a 7) can still match it once the ability is used. This also applies on the final turn.
- The Cambio caller's cards can never be matched, and the caller cannot match anything.
- **A black King (−1) or a Joker (0) is never matched out of its owner's hand**: nobody throws away their own −1 or 0. One known to be in the *opponent's* hand is matched as usual (e.g. a black King by a discarded King, a Joker by a discarded Joker).

**Modelling assumptions for matching:**
- A player can only match a card they have seen. If they have seen a card that matches, they always match it.
- If both players have seen a matching card, the player who just discarded matches first. The exception is when the discarder had not seen the discarded card before discarding it, for example when they replaced an unseen card from their hand. Then each player wins the race with probability 50%.

### Ending the game

- **Calling Cambio:** the opponent gets one final turn. The caller's hand is frozen during it, so the opponent may only act on their own hand:
  - The 8, 9, 10, Jack and Queen count as having no ability on this turn.
  - The opponent cannot match the caller's cards.
  - The game ends after this turn.
- **Empty deck:** if the last card is drawn, that turn finishes and then the game ends. The deck is not reshuffled. A penalty owed when the deck is empty is skipped. This rarely happens in practice.

**Winner:**
1. The player with the lower total score wins.
2. If scores are equal, the player with more cards in hand wins.
3. If scores and card counts are both equal, the player who called Cambio loses. If nobody called Cambio because the deck ran out, the game is a draw.

## Play

```bash
python play_cambio.py
```

The launcher asks which game you want:

1. **2-draw Cambio**: a 10-card variant solved exactly. You play the equilibrium bot
   (`2_draw_cambio/`).
2. **Heads-up Cambio**: the full game. Next you choose an agent: the Claude MLP agent
   (`claude_MLP_agent/`) or the heuristic baseline.

To add another agent, add an entry to `AGENTS` in `play_cambio.py`. Run
`python play_cambio.py --help` for flags that skip the menus.

## Code

```
play_cambio.py   launcher: pick the game, then the agent
cambio/          shared full-game engine
  engine.py      game state machine: rules, per-player knowledge, legal-action masks
  obs.py         observation vector for a player (only what that player can know)
  policies.py    RandomPolicy, parametrised HeuristicPolicy, SB3Policy wrapper
  env.py         Gymnasium single-agent env (agent vs opponent policy), action_masks()
  evaluate.py    seat-swapped matches with common random numbers, payoff matrices,
                 max-min LP solver
play_ui/ui.py    terminal UI for the full game; any policy(game, player) can be the opponent
2_draw_cambio/   the solved 2-draw variant (CFR+), see its README
claude_MLP_agent/  RL agent (PPO, self-play, PSRO), its results and models, see its README
scripts/
  heuristic_meta_game.py   grid of heuristic strategies -> payoff matrix -> LP
tests/           rules scenarios, random-play invariants, env checks
```

Quick start:

```bash
pip install -r requirements.txt
pytest -q
python scripts/heuristic_meta_game.py --deals 2000
python claude_MLP_agent/scripts/check_maskable_ppo.py --steps 50000
```

### Action space

One flat discrete space of `N_ACTIONS = 29` actions, used for every decision:
`DRAW, CALL, DISCARD, USE, SKIP`, then `OWN(i)` and `OPP(j)` for slots 0..11
(relative to the player choosing). Each decision is its own step, e.g. a
Queen is QUEEN_LOOK -> `OPP(j)` then QUEEN_SWAP -> `OWN(i)` or `SKIP`.
`game.legal_mask()` gives the legal actions for `game.to_act`, who is usually
the player whose turn it is, but can be the other player when they win a snap.

### Engine modelling choices

Choices the rules above leave open:

- Each player initially looks at slots 0 and 1 of their hand.
- Kings match each other regardless of colour (`kings_match_across_colours=False` to change).
- After a discard, the snap is resolved first, then the discarder uses the ability of the discarded card. If nobody matched the card, a second snap check runs once the ability is finished (or skipped), with the discarder winning any race. This lets a card revealed by a 6/7/8/9 peek or a Queen look match the ability card. No chains: once a card has been matched, the matched card on top cannot itself be matched.
- When a player wins a snap and could match more than one known card, they choose which one (`SNAP_CHOOSE` phase). With a single option it is applied automatically.
- A matched card goes onto the discard pile but cannot itself be matched (no chains).
- Hands are capped at 12 cards; a penalty card beyond the cap is skipped.
- Abilities that need cards that don't exist (e.g. Jack with an empty hand) are skipped.
- `HeuristicPolicy` estimates every unknown card as the mean of the cards the player has never seen (deck plus unknown hand cards). It ignores anything inferred from the opponent's behaviour.
