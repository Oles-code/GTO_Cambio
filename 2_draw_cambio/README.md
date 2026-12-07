# 2-draw Cambio

Heads-up Cambio with a 10-card deck, solved exactly with CFR+.

| Card | Count | Value | Ability |
|---|---|---|---|
| Joker | 2 | 0 | none |
| Ace | 2 | 1 | none |
| 7 | 2 | 7 | look at one of your own cards |
| 9 | 2 | 9 | look at one of the opponent's cards |
| Black King | 1 | −1 | none |
| Red King | 1 | 20 | none |

All other rules and modelling choices are those of the main game (top-level
README and `cambio/engine.py`). With 8 cards dealt, only 2 cards are left in the
deck, so a game has at most two draws.

## Result

The full readable summary is in `results/summary.md`.

| outcome (both players optimal) | probability |
|---|---|
| first player wins | 49.5% |
| second player wins | 49.7% |
| draw | 0.8% |

- With win = +1, draw = 0, loss = −1, the first player expects **−0.0016 per game**.
  The game is essentially fair, with a tiny edge for the second player. This value is
  the same in every equilibrium. The exact win/draw split can differ in another equilibrium.
- The strategy is exploitable by at most **3e-7** of a game (exact best response on the
  full tree), so it is a Nash equilibrium for practical purposes.
- **Nobody ever calls Cambio.** Low cards (Joker, Ace, black King) are always kept, and the
  red King is nearly always thrown away. A drawn 7 or 9 is close to a coin flip.
- The summary also covers your chances for every starting pair of cards, in each seat. For example,
  Joker + black King wins about 76%, and 9 + red King wins about 25%.

## Play it

```bash
.venv/bin/python 2_draw_cambio/play.py                  # random seat
.venv/bin/python 2_draw_cambio/play.py --seat first --hints
```

You play against the equilibrium bot. At every decision, type a move number or one of:

- `h`: hints on/off. Each move shows your chance of **win / draw / loss** if you take
  it and play perfectly afterwards. ★ marks the best move(s), and "★ recommended" is the
  one `o` would play. Among tied moves it prefers peeking at an unseen card, which is
  never worse. When the equilibrium mixes between moves, that mix is shown too.
- `o`: let the optimal strategy make this move.
- `q`: quit.

The hints use the exact posterior over the hidden cards, given everything you've seen,
including the bot's choices. In a check over 4000 games, predicted and actual win rates
agreed within noise. A ° next to a card means the opponent has seen it. That is public
information: every peek and swap is visible.

## How it works

- `game.py`: game state with **lazy chance**. Snapping needs a seen card, and every
  other rule only looks at public positions, so no action depends on a card nobody has
  seen. The type of a card is therefore sampled only when someone first looks at it.
  This happens at the deal (each player's two seen cards), a draw, a peek, or a hand
  card discarded unseen. Cards that are never seen are averaged out exactly at the
  terminal node. An information set is the player's observation history: public events
  plus the card types that player has seen.
- `tree.py`: builds the complete tree as flat arrays. The tree has 5.5M nodes,
  3.9M terminals and 66,348 infosets (279k infoset-actions). Building takes about 25 s.
- `cfr.py`: vectorised CFR+ (alternating updates, linear averaging) and an exact
  best response. Each iteration takes about 0.2 s.
- `solve.py`: runs the solver and writes `results/`. Outputs: `convergence.csv`
  and its plot `convergence.png`,
  `strategy.json.gz` (every infoset key → action probabilities), `policy.npz`
  (strategy plus a win/draw/loss table for every infoset-action, used by `play.py`)
  and `summary.md`. `--load` rebuilds everything except the solve from
  `strategy.json.gz` (about 20 s).
- `play.py`: the terminal game.
- `engine_check.py`: patches `cambio/engine.py` to the 10-card deck in memory, so games
  can be simulated with the real rules code.

```bash
.venv/bin/python 2_draw_cambio/solve.py --iters 3000         # ~12 min
.venv/bin/python 2_draw_cambio/solve.py --load               # rebuild summary.md + policy.npz
.venv/bin/python -m pytest -q 2_draw_cambio/tests            # ~35 s
```

### Validation

- **Rules fidelity:** the test runs three policies through both implementations: two
  asymmetric action-weight policies and one that depends on private information. It
  compares the exact tree value with 100k–300k games simulated with the real
  engine. They agree within 0.4 standard errors.
- **Scenario tests:** an own black King or Joker is never snapped; a player snaps a
  known card before an ability, and a peeked card snaps the ability card afterwards;
  the give step follows a snap of an opponent's card.
- **Equilibrium:** exact best responses for both players, with exploitability below 1e-6.

### Infoset key format

`strategy.json.gz` keys look like `0|h1 h3 0D d2 0X2 0K2 =5`. The first character is
the player to act. Card types are `0 Jk, 1 A, 2 7, 3 9, 4 bK, 5 rK`. Tokens:

| Token | Meaning |
|---|---|
| `h t` | you see card type t at the deal |
| `pD` | player p draws |
| `d t` | you drew type t |
| `pC` | player p calls Cambio |
| `pX t` | player p discards the drawn card, type t |
| `pR i:t` | player p keeps the drawn card in slot i and discards type t |
| `pK i` | player p peeks own slot i (`pK-` means skip) |
| `pQ j` | player p peeks opponent slot j (`pQ-` means skip) |
| `= t` | you see type t |
| `S s o i:t` | player s snaps slot i of player o's hand (type t) |
| `W w` | player w wins the snap race |
| `P q` | player q takes a penalty card |
| `G p i` | player p gives slot i |

`game.describe_key(key)` turns a key into plain English.
