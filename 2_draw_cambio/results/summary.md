# 2-draw Cambio: what optimal play looks like

Both players play the Nash equilibrium found by CFR+. Neither player can do better by changing their own strategy, and the strategy is unexploitable to within 2.9e-07 of a game.

## Who wins?

| outcome | probability |
|---|---|
| first player wins | **49.5%** |
| second player wins | **49.7%** |
| draw | 0.8% |

- Score each game as +1 win, 0 draw, −1 loss. The first player then expects **-0.0016** per game (= 49.5% − 49.7%), and the second player expects +0.0016. The game is almost exactly fair, with a very slight edge for the second player.
- Draws happen when the deck runs out (nobody called Cambio) with equal scores and equal numbers of cards.
- The expected score is the same in every equilibrium. The split between wins and draws is for this particular equilibrium. Another equilibrium could trade some wins and losses for draws and still have the same expected score.

## Starting hands

Each player looks at 2 of their 4 cards at the start. The table gives each player's chances given the two cards they looked at, with optimal play from both sides. "Chance of this hand" is how likely a player is to see this pair (the column sums to 100%).

| cards you looked at | chance of this hand | as first player: win / draw / loss | as second player: win / draw / loss |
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

"How often" is the chance the situation comes up in a game. The last column says how often the player takes each option when it does.

### First player

| situation | how often | what they do |
|---|---|---|
| start of turn | 100.0% | draw 100.0%, call Cambio 0.0% |
| drew a Joker | 20.0% | discard it 0.0%, keep it (swap into hand) 100.0% |
| drew an Ace | 20.0% | discard it 0.0%, keep it (swap into hand) 100.0% |
| drew a 7 | 20.0% | discard it 51.3%, keep it (swap into hand) 48.7% |
| drew a 9 | 20.0% | discard it 61.1%, keep it (swap into hand) 38.9% |
| drew the black King | 10.0% | discard it 0.0%, keep it (swap into hand) 100.0% |
| drew the red King | 10.0% | discard it 94.4%, keep it (swap into hand) 5.6% |
| discarded a 7 (may peek at own card) | 10.3% | peek 100.0%, skip 0.0% |
| discarded a 9 (may peek at opponent's card) | 12.2% | peek 100.0%, skip 0.0% |

### Second player

| situation | how often | what they do |
|---|---|---|
| start of turn | 100.0% | draw 100.0%, call Cambio 0.0% |
| drew a Joker | 20.0% | discard it 0.4%, keep it (swap into hand) 99.6% |
| drew an Ace | 20.0% | discard it 2.7%, keep it (swap into hand) 97.3% |
| drew a 7 | 20.0% | discard it 31.2%, keep it (swap into hand) 68.8% |
| drew a 9 | 20.0% | discard it 52.7%, keep it (swap into hand) 47.3% |
| drew the black King | 10.0% | discard it 5.2%, keep it (swap into hand) 94.8% |
| drew the red King | 10.0% | discard it 90.1%, keep it (swap into hand) 9.9% |
| discarded a 7 (may peek at own card) | 6.2% | peek 82.3%, skip 17.7% |
| discarded a 9 (may peek at opponent's card) | 10.5% | peek 82.6%, skip 17.4% |

Takeaways: nobody ever calls Cambio. Low cards (Joker, Ace, black King) are always kept and the red King is almost always thrown away. A drawn 7 or 9 is a close call either way.

**Why does the second player sometimes skip a peek?** Peeking is never worse than skipping. After a 7 you might find the other 7 in your hand and snap it. After a 9 you might find the other 9 in the opponent's hand and snap it. With win/loss scoring, though, a better score only matters if it changes who wins. In every spot where the equilibrium skips, peeking gives exactly the same win chance. Example: you hold Joker + Ace + the other 7 + one unknown card, and the opponent's total is about 9 or 18. Snapping the 7 takes 7 points off your total, but your unknown card decides the game either way: a Joker wins both ways and a 9 loses both ways. Spots where skipping really costs something exist only after the player has already made a move the equilibrium never makes. Nash equilibrium does not constrain play there, and the chance of reaching them is below 1e-7 per game.

## Spots where optimal play mixes

These are the most common situations where the equilibrium splits between different kinds of action (e.g. 49% discard, 51% keep). Splits between interchangeable cards, such as two unseen slots, are left out, and so are mirror images (the same two cards looked at in the other order). Many of these are ties: with win/loss scoring, all the options are often exactly equally good.

### First player

- (comes up in 1.1% of games) You looked at Joker and 9. You draw a card. You drew a 7.  
  → discard it 49.3%, own slot 3 25.3%, own slot 4 25.3%
- (comes up in 0.3% of games) You looked at 7 and red King. You draw a card. You drew a 7.  
  → discard it 50.0%, own slot 2 9.1%, own slot 3 20.4%, own slot 4 20.4%

### Second player

- (comes up in 0.1% of games) You looked at Joker and Ace. Opponent draws a card. Opponent keeps the drawn card in slot 1 and discards the red King that was there. You draw a card. You drew a 9. You discard the drawn 9.  
  → skip 33.3%, opponent slot 1 33.3%, opponent slot 2 33.3%
- (comes up in 0.1% of games) You looked at Joker and Ace. Opponent draws a card. Opponent keeps the drawn card in slot 2 and discards the red King that was there. You draw a card. You drew a 9. You discard the drawn 9.  
  → skip 33.3%, opponent slot 1 33.3%, opponent slot 2 33.3%
- (comes up in 0.1% of games) You looked at Joker and Ace. Opponent draws a card. Opponent discards the drawn red King. You draw a card. You drew a 9. You discard the drawn 9.  
  → skip 33.3%, opponent slot 1 33.3%, opponent slot 2 33.3%
- (comes up in 0.1% of games) You looked at Joker and Ace. Opponent draws a card. Opponent keeps the drawn card in slot 2 and discards the red King that was there. You draw a card. You drew a 7. You discard the drawn 7.  
  → skip 20.0%, own slot 1 20.0%, own slot 2 20.0%, own slot 3 20.0%, own slot 4 20.0%
- (comes up in 0.1% of games) You looked at Joker and Ace. Opponent draws a card. Opponent keeps the drawn card in slot 1 and discards the red King that was there. You draw a card. You drew a 7. You discard the drawn 7.  
  → skip 20.0%, own slot 1 20.0%, own slot 2 20.0%, own slot 3 20.0%, own slot 4 20.0%
- (comes up in 0.1% of games) You looked at Joker and Ace. Opponent draws a card. Opponent discards the drawn red King. You draw a card. You drew a 7. You discard the drawn 7.  
  → skip 20.0%, own slot 1 20.0%, own slot 2 20.0%, own slot 3 20.0%, own slot 4 20.0%

## Technical details

- Game tree: 5,488,301 nodes, 3,874,278 terminal nodes, 66,348 information sets (40,507 first player / 25,841 second player), 278,822 infoset-actions.
- CFR+ iterations: 3000.
- Best response against the equilibrium: first player -0.001584, second player +0.001585. Exploitability 2.9e-07 (0 = exact equilibrium).
