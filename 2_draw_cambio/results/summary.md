# 2-draw Cambio: what optimal play looks like

Both players play the Nash equilibrium found by CFR+. Neither can gain by changing strategy (exploitability 2.9e-07 of a game).

## Who wins?

| outcome | probability |
|---|---|
| first player wins | **49.5%** |
| second player wins | **49.7%** |
| draw | 0.8% |

Scoring +1 / 0 / −1, the first player expects **-0.0016** per game: the game is almost exactly fair. That value is the same in every equilibrium. The win/draw split is not: another equilibrium could swap some wins and losses for draws. Draws only happen when the deck runs out with equal scores and equal hand sizes.

## Starting hands

Your chances given the two cards you looked at, with optimal play from both sides.

| cards you looked at | chance of this hand | first player: win / draw / loss | second player: win / draw / loss |
|---|---|---|---|
| Joker + black King | 4.4% | 75.9% / 0.0% / 24.1% | 77.3% / 0.2% / 22.5% |
| Ace + black King | 4.4% | 71.9% / 0.0% / 28.1% | 73.3% / 0.2% / 26.6% |
| Joker + Joker | 2.2% | 65.3% / 1.5% / 33.3% | 66.2% / 0.5% / 33.4% |
| 7 + black King | 4.4% | 63.5% / 1.2% / 35.3% | 64.3% / 1.7% / 34.0% |
| Joker + Ace | 8.9% | 62.9% / 0.3% / 36.8% | 63.7% / 0.1% / 36.2% |
| 9 + black King | 4.4% | 62.7% / 1.2% / 36.2% | 62.1% / 1.8% / 36.1% |
| Ace + Ace | 2.2% | 58.7% / 0.1% / 41.3% | 58.6% / 0.0% / 41.4% |
| black King + red King | 2.2% | 56.7% / 0.6% / 42.6% | 48.0% / 3.0% / 49.0% |
| Joker + 7 | 8.9% | 49.6% / 1.0% / 49.4% | 51.2% / 0.9% / 47.9% |
| Joker + 9 | 8.9% | 48.5% / 1.8% / 49.8% | 50.3% / 0.5% / 49.3% |
| Ace + 7 | 8.9% | 46.1% / 0.1% / 53.7% | 47.2% / 0.2% / 52.6% |
| Ace + 9 | 8.9% | 45.4% / 0.4% / 54.2% | 46.1% / 0.2% / 53.7% |
| Joker + red King | 4.4% | 43.6% / 1.0% / 55.4% | 39.8% / 0.9% / 59.3% |
| 9 + 9 | 2.2% | 41.7% / 0.0% / 58.3% | 41.8% / 0.0% / 58.2% |
| 7 + 7 | 2.2% | 41.4% / 0.0% / 58.6% | 42.8% / 0.0% / 57.2% |
| Ace + red King | 4.4% | 38.6% / 0.2% / 61.2% | 36.6% / 0.3% / 63.1% |
| 7 + 9 | 8.9% | 35.1% / 2.4% / 62.5% | 35.9% / 2.4% / 61.8% |
| 7 + red King | 4.4% | 25.5% / 0.9% / 73.6% | 25.5% / 1.2% / 73.2% |
| 9 + red King | 4.4% | 25.2% / 0.9% / 73.9% | 21.3% / 1.9% / 76.8% |

## What each player does

"How often" is the share of games where the situation comes up.

| situation | how often (1st / 2nd) | first player | second player |
|---|---|---|---|
| start of turn | 100.0% / 100.0% | draw 100.0%, call Cambio 0.0% | draw 100.0%, call Cambio 0.0% |
| drew a Joker | 20.0% / 20.0% | discard 0.0%, keep 100.0% | discard 0.4%, keep 99.6% |
| drew an Ace | 20.0% / 20.0% | discard 0.0%, keep 100.0% | discard 2.7%, keep 97.3% |
| drew a 7 | 20.0% / 20.0% | discard 51.3%, keep 48.7% | discard 31.2%, keep 68.8% |
| drew a 9 | 20.0% / 20.0% | discard 61.1%, keep 38.9% | discard 52.7%, keep 47.3% |
| drew the black King | 10.0% / 10.0% | discard 0.0%, keep 100.0% | discard 5.2%, keep 94.8% |
| drew the red King | 10.0% / 10.0% | discard 94.4%, keep 5.6% | discard 90.1%, keep 3.6%, swap for your black King, then snap it 6.3% |
| discarded a 7 (may peek at own card) | 10.3% / 6.2% | peek 100.0% | peek 82.3%, don't peek 17.7% |
| discarded a 9 (may peek at opponent's card) | 12.2% / 10.5% | peek 100.0% | peek 82.6%, don't peek 17.4% |

Nobody ever calls Cambio. Low cards are kept, the red King is thrown away, and a drawn 7 or 9 is close to a coin flip.

**Why does the second player ever keep the red King or skip a peek?** Only winning counts, not the margin, so many late spots are exact ties:

- *Swap for your black King, then snap it:* put the red King where your black King was. The black King goes on the pile, and you snap the red King onto it (Kings match across colours), so both Kings leave your hand. This is usually tied with discarding, and better when the opponent knows where your black King is: discarding the red King would let them snap it.
- *Keep* (the red King really stays): only in positions that are already lost whatever you do.
- *Don't peek:* finding and snapping a card would not change who wins, so peeking and skipping win equally often.

## Spots where optimal play mixes

The most common spots where the equilibrium splits between different kinds of move. The options it mixes between always do equally well for you; the split matters only to stop the opponent from exploiting you. Left out: spots where every option wins equally often, mirror images, and repeats that differ only in slot numbers.

### First player

- (1.1% of games) You looked at Joker and 9. You draw a card. You drew a 7.  
  → discard it 49.3%; keep it in place of your slot 3 (unknown card) 25.3%; keep it in place of your slot 4 (unknown card) 25.3%  
  Each played option: win 37.1% / draw 0.4% / loss 62.5%.
- (0.3% of games) You looked at 7 and red King. You draw a card. You drew a 7.  
  → discard it 50.0%; keep it in place of your slot 2 (red King) 9.1%; keep it in place of your slot 3 (unknown card) 20.4%; keep it in place of your slot 4 (unknown card) 20.4%  
  Each played option: win 2.4% / draw 0.0% / loss 97.6%.

### Second player

- (0.1% of games) You looked at Joker and Ace. Opponent draws a card. Opponent keeps the drawn card in slot 1 and discards the red King that was there. You draw a card. You drew a 9. You discard the drawn 9.  
  → don't peek 33.3%; peek at opponent's slot 1 (unknown card) 33.3%; peek at opponent's slot 2 (unknown card) 33.3%  
  Each played option: win 72.5% / draw 0.0% / loss 27.5%.
- (0.1% of games) You looked at Joker and Ace. Opponent draws a card. Opponent discards the drawn red King. You draw a card. You drew a 9. You discard the drawn 9.  
  → don't peek 33.3%; peek at opponent's slot 1 (unknown card) 33.3%; peek at opponent's slot 2 (unknown card) 33.3%  
  Each played option: win 72.2% / draw 0.0% / loss 27.8%.
- (0.1% of games) You looked at 7 and 9. Opponent draws a card. Opponent keeps the drawn card in slot 1 and discards the red King that was there. You draw a card. You drew a 9.  
  → discard it 50.0%; keep it in place of your slot 2 (9) 50.0%  
  Each played option: win 33.3% / draw 0.0% / loss 66.7%.
- (0.1% of games) You looked at 7 and 9. Opponent draws a card. Opponent discards the drawn red King. You draw a card. You drew a 9.  
  → discard it 50.0%; keep it in place of your slot 2 (9) 50.0%  
  Each played option: win 33.3% / draw 0.0% / loss 66.7%.
- (0.1% of games) You looked at Joker and 9. Opponent draws a card. Opponent keeps the drawn card in slot 1 and discards the red King that was there. You draw a card. You drew a 9.  
  → discard it 50.0%; keep it in place of your slot 2 (9) 50.0%  
  Each played option: win 64.5% / draw 0.0% / loss 35.5%.

## Technical details

- Tree: 5,488,301 nodes (3,874,278 terminal), 66,348 information sets (40,507 first player / 25,841 second player), 278,822 infoset-actions.
- CFR+ iterations: 3000.
- Best responses: first player -0.001584, second player +0.001585. Exploitability 2.9e-07.
