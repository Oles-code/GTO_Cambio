import numpy as np
import pytest

from cambio import engine as E
from cambio.engine import CARD_TYPE, CARD_VALUE, CambioGame, MAX_SLOTS
from cambio.policies import HeuristicPolicy, RandomPolicy
from cambio.evaluate import play_game, play_match, solve_zero_sum

SPADES, CLUBS, HEARTS, DIAMONDS = range(4)


def card(rank: int, suit: int) -> int:
    """Card id: rank 1..13 (A..K), suit 0..3. Jokers are ids 0 and 1."""
    return 2 + 13 * suit + (rank - 1)


def make_deck(h0, h1, draws):
    """Deck order such that hand0=h0, hand1=h1 and the next draws are `draws`."""
    seq = list(h0) + list(h1) + list(draws)
    rest = [c for c in range(E.N_CARDS) if c not in seq]
    return rest + seq[::-1]


def check_invariants(g: CambioGame):
    cards = list(g.deck) + g.hands[0] + g.hands[1] + g.discard
    if g.drawn is not None:
        cards.append(g.drawn)
    assert sorted(cards) == list(range(E.N_CARDS))
    assert all(len(h) <= MAX_SLOTS for h in g.hands)
    if not g.is_terminal:
        assert g.legal_mask().any()


def test_deck():
    assert len(CARD_VALUE) == 54
    assert CARD_VALUE.sum() == 350
    assert np.isclose(E.DECK_MEAN, 350 / 54)
    assert (CARD_TYPE == E.KING_RED).sum() == 2 and (CARD_TYPE == E.KING_BLACK).sum() == 2
    assert card(13, SPADES) == 14 and CARD_TYPE[14] == E.KING_BLACK
    assert CARD_TYPE[card(13, HEARTS)] == E.KING_RED


def test_initial_knowledge():
    g = CambioGame(seed=3)
    for p in (0, 1):
        assert g.known[p] == set(g.hands[p][:2])
        assert len(g.hands[p]) == 4


@pytest.mark.parametrize("seed", range(300))
def test_random_games_invariants(seed):
    g = CambioGame()
    g.reset(seed=seed)
    pols = (RandomPolicy(seed), RandomPolicy(seed + 10_000))
    steps = 0
    while not g.is_terminal:
        check_invariants(g)
        g.step(pols[g.to_act](g, g.to_act))
        steps += 1
        assert steps < 5000
    check_invariants(g)


def test_cambio_freezes_caller_hand():
    for seed in range(300):
        g = CambioGame()
        g.reset(seed=seed)
        pols = (HeuristicPolicy(call_threshold=15, call_margin=0), RandomPolicy(seed))
        frozen = None
        while not g.is_terminal:
            if g.caller is not None and frozen is None:
                frozen = list(g.hands[g.caller])
            g.step(pols[g.to_act](g, g.to_act))
        if g.caller is not None:
            assert g.hands[g.caller] == frozen


def test_final_turn_queen_has_no_ability():
    h0 = [card(1, SPADES), card(2, SPADES), card(3, SPADES), card(4, SPADES)]
    h1 = [card(1, CLUBS), card(2, CLUBS), card(3, CLUBS), card(4, CLUBS)]
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, [card(12, HEARTS)]))
    g.step(E.A_CALL)
    assert g.to_act == 1 and g.final_turn and g.phase == E.START
    assert not g.legal_mask()[E.A_CALL]
    g.step(E.A_DRAW)
    g.step(E.A_DISCARD)
    assert g.is_terminal


def test_final_turn_seven_still_peeks():
    h0 = [card(1, SPADES), card(2, SPADES), card(3, SPADES), card(4, SPADES)]
    h1 = [card(1, CLUBS), card(2, CLUBS), card(3, CLUBS), card(4, CLUBS)]
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, [card(7, HEARTS)]))
    g.step(E.A_CALL)
    g.step(E.A_DRAW)
    g.step(E.A_DISCARD)
    assert g.phase == E.PEEK_OWN
    g.step(E.own(3))
    assert g.is_terminal and card(4, CLUBS) in g.known[1]


def test_snap_own_known_card():
    h0 = [card(5, SPADES), card(2, SPADES), card(3, SPADES), card(4, SPADES)]
    h1 = [card(1, CLUBS), card(2, CLUBS), card(3, CLUBS), card(4, CLUBS)]
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, [card(5, HEARTS)]))
    g.step(E.A_DRAW)
    g.step(E.A_DISCARD)
    assert len(g.hands[0]) == 3 and card(5, SPADES) not in g.hands[0]
    assert g.discard[-1] == card(5, SPADES)
    assert g.current == 1 and g.phase == E.START


def test_snap_race_discarder_who_saw_card_wins():
    h0 = [card(7, SPADES), card(2, SPADES), card(3, SPADES), card(4, SPADES)]
    h1 = [card(7, CLUBS), card(1, CLUBS), card(3, CLUBS), card(4, CLUBS)]
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, [card(7, HEARTS)]))
    g.step(E.A_DRAW)
    g.step(E.A_DISCARD)            # both know a 7; P0 saw the discard -> P0 wins
    assert len(g.hands[0]) == 3
    assert len(g.hands[1]) == 5    # loser's penalty card
    assert g.hands[1][-1] not in g.known[0] | g.known[1]
    assert g.phase == E.PEEK_OWN and g.to_act == 0   # the 7's ability follows


def test_snap_opponent_card_then_give():
    h0 = [card(1, SPADES), card(2, SPADES), card(3, SPADES), card(5, SPADES)]
    h1 = [card(10, CLUBS), card(9, CLUBS), card(4, SPADES), card(6, CLUBS)]
    draws = [card(8, SPADES), 0, card(4, HEARTS)]   # 0 = joker
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, draws))
    g.step(E.A_DRAW); g.step(E.A_DISCARD)            # P0 discards 8
    assert g.phase == E.PEEK_OPP
    g.step(E.opp(2))                                  # sees 4 of spades
    g.step(E.A_DRAW); g.step(E.A_DISCARD)            # P1 discards joker
    g.step(E.A_DRAW); g.step(E.A_DISCARD)            # P0 discards 4 of hearts
    assert g.phase == E.GIVE and g.to_act == 0
    assert card(4, SPADES) not in g.hands[1]
    g.step(E.own(3))                                  # give the 5 of spades
    assert card(5, SPADES) in g.hands[1]
    assert len(g.hands[0]) == 3 and len(g.hands[1]) == 4
    assert g.current == 1 and g.phase == E.START


def test_ten_swaps_hands_and_knowledge_follows_cards():
    h0 = [card(1, SPADES), card(2, SPADES), card(3, SPADES), card(5, SPADES)]
    h1 = [card(12, CLUBS), card(9, CLUBS), card(4, CLUBS), card(6, CLUBS)]
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, [card(10, HEARTS)]))
    g.step(E.A_DRAW); g.step(E.A_DISCARD)
    assert g.phase == E.SWAP_HANDS
    g.step(E.A_USE)
    assert g.hands[0] == h1 and g.hands[1] == h0
    assert card(1, SPADES) in g.known[0]          # P0 still knows its old cards


def test_jack_blind_swap():
    h0 = [card(1, SPADES), card(2, SPADES), card(3, SPADES), card(5, SPADES)]
    h1 = [card(12, CLUBS), card(9, CLUBS), card(4, CLUBS), card(6, CLUBS)]
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, [card(11, HEARTS)]))
    g.step(E.A_DRAW); g.step(E.A_DISCARD)
    assert g.phase == E.JACK_OWN
    g.step(E.own(3)); g.step(E.opp(2))
    assert g.hands[0][3] == card(4, CLUBS) and g.hands[1][2] == card(5, SPADES)
    assert card(4, CLUBS) not in g.known[0]


def test_winner_tiebreaks():
    g = CambioGame(seed=0)
    g.hands = [[card(2, SPADES), card(3, SPADES)], [card(5, CLUBS)]]   # 5 vs 5
    g._finish()
    assert g.winner == 0            # equal score, more cards wins
    g.phase = E.START
    g.hands = [[card(5, SPADES)], [card(5, CLUBS)]]
    g.caller = 1
    g._finish()
    assert g.winner == 0            # all equal: caller loses
    g.phase = E.START
    g.caller = None
    g._finish()
    assert g.winner is None         # deck ran out: draw


def test_heuristic_beats_random():
    r = play_match(HeuristicPolicy(), RandomPolicy(0), n_deals=300, seed=1)
    assert r.mean > 0.2


def test_zero_sum_solver():
    rps = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=float)
    p, v = solve_zero_sum(rps)
    assert np.allclose(p, 1 / 3, atol=1e-6) and abs(v) < 1e-8
    M = np.array([[3, 0], [1, 2]], dtype=float)  # value 1.5 at p = (1/4, 3/4)
    p, v = solve_zero_sum(M)
    assert np.allclose(p, [0.25, 0.75]) and np.isclose(v, 1.5)


def test_heuristic_queen_swap_with_empty_own_hand():
    """P0's only card is a known Queen; P0 draws and discards another Queen,
    snaps its own Queen (hand now empty), then uses the discarded Queen's
    look. At QUEEN_SWAP only SKIP is legal and the heuristic must return it
    (it used to crash on argmax of an empty hand)."""
    h0 = [card(12, SPADES), card(2, SPADES), card(3, SPADES), card(4, SPADES)]
    h1 = [card(1, CLUBS), card(2, CLUBS), card(3, CLUBS), card(4, CLUBS)]
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, [card(12, HEARTS)]))
    g.discard.extend(g.hands[0][1:])          # keep card conservation
    g.hands[0] = g.hands[0][:1]
    pol = HeuristicPolicy(call_threshold=-100)
    for _ in range(3):                         # DRAW, DISCARD (snap), QUEEN_LOOK
        g.step(pol(g, g.to_act))
    assert g.phase == E.QUEEN_SWAP and g.hands[0] == []
    a = pol(g, g.to_act)
    assert a == E.A_SKIP
    g.step(a)
    check_invariants(g)


def test_snap_after_peek_on_final_turn():
    """Logged game: agent calls Cambio; on the final turn the human discards a
    drawn 7, peeks at their own unseen 7 -> it is snapped (the 7 is still on top)."""
    h0 = [card(4, SPADES), card(5, SPADES), card(7, SPADES), card(3, SPADES)]   # slot 2: unseen 7
    h1 = [card(1, HEARTS), card(2, HEARTS), card(3, HEARTS), card(6, HEARTS)]
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, [card(7, HEARTS)]), first_player=1)
    g.step(E.A_CALL)                        # P1 calls; P0 gets the final turn
    assert g.final_turn and g.to_act == 0
    g.step(E.A_DRAW); g.step(E.A_DISCARD)   # discard the 7: nobody knows a 7 yet
    assert g.phase == E.PEEK_OWN and len(g.hands[0]) == 4
    g.step(E.own(2))                        # peek at own 7 -> snapped
    assert g.is_terminal
    assert sorted(CARD_TYPE[c] for c in g.hands[0]) == [3, 4, 5]
    assert g.discard[-1] == card(7, SPADES)


def test_snap_after_peek_opp_then_give_and_caller_protected():
    h0 = [card(4, SPADES), card(5, SPADES), card(10, CLUBS), card(3, SPADES)]
    h1 = [card(1, HEARTS), card(2, HEARTS), card(9, HEARTS), card(6, HEARTS)]
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, [card(9, SPADES)]))
    g.step(E.A_DRAW); g.step(E.A_DISCARD)   # 9: peek at an opponent card
    g.step(E.opp(2))                        # it is a 9 -> P0 snaps it, then gives a card
    assert g.phase == E.GIVE and g.to_act == 0 and len(g.hands[1]) == 3
    g.step(E.own(0))
    assert len(g.hands[0]) == 3 and len(g.hands[1]) == 4 and g.current == 1
    # the caller's cards can never be snapped, even when learned by a peek
    g2 = CambioGame()
    g2.reset(deck=make_deck(h0, h1, [card(9, SPADES)]), first_player=1)
    g2.step(E.A_CALL)
    g2.step(E.A_DRAW); g2.step(E.A_DISCARD)
    assert g2.is_terminal                   # 8/9 are dead on the final turn anyway
    g3 = CambioGame()                       # peek own on final turn, but the match is in the caller's hand
    h1b = [card(1, HEARTS), card(7, HEARTS), card(9, HEARTS), card(6, HEARTS)]
    g3.reset(deck=make_deck([card(4, SPADES), card(5, SPADES), card(2, CLUBS), card(3, SPADES)],
                            h1b, [card(7, SPADES)]), first_player=1)
    g3.step(E.A_CALL)                       # P1 (knows its 7 in slot 1) calls
    g3.step(E.A_DRAW); g3.step(E.A_DISCARD); g3.step(E.own(2))
    assert g3.is_terminal and len(g3.hands[1]) == 4 and len(g3.hands[0]) == 4


def test_black_king_never_snapped_from_own_hand():
    # P0 knows its own black King (slot 0) and the opponent's black King (via peek)
    bk_own, bk_opp = card(13, SPADES), card(13, CLUBS)
    h0 = [bk_own, card(5, SPADES), card(4, SPADES), card(3, SPADES)]
    h1 = [card(1, HEARTS), card(2, HEARTS), bk_opp, card(6, HEARTS)]
    g = CambioGame()
    # P0 discards a drawn red King: only P0 knows a King (its own black one) -> no snap
    g.reset(deck=make_deck(h0, h1, [card(13, HEARTS)]))
    g.step(E.A_DRAW); g.step(E.A_DISCARD)
    assert len(g.hands[0]) == 4 and g.current == 1
    # opponent's black King is snapped when known: P0 peeks it with a 9 after a King discard
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, [card(9, SPADES), card(5, HEARTS), card(13, DIAMONDS)]))
    g.step(E.A_DRAW); g.step(E.A_DISCARD); g.step(E.opp(2))     # P0 now knows P1's black King
    g.step(E.A_DRAW); g.step(E.A_DISCARD)                         # P1 discards a 5
    g.step(E.A_DRAW); g.step(E.A_DISCARD)                         # P0 discards a red King
    assert bk_opp in g.discard and bk_own in g.hands[0]
    assert g.phase == E.GIVE and g.to_act == 0


def test_joker_never_snapped_from_own_hand():
    # Jokers are card ids 0 and 1. P0 knows its own Joker (slot 0).
    jk_own, jk_opp = 0, 1
    h0 = [jk_own, card(5, SPADES), card(4, SPADES), card(3, SPADES)]
    h1 = [card(1, HEARTS), card(2, HEARTS), jk_opp, card(6, HEARTS)]
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, [card(9, SPADES), card(7, HEARTS)]))
    g.step(E.A_DRAW); g.step(E.A_DISCARD); g.step(E.opp(2))     # P0 now knows P1's Joker
    # P1 replaces its (unseen) Joker with a drawn 7: Joker discarded face-up.
    # P0 knows only its own Joker -> no snap from own hand.
    g.step(E.A_DRAW); g.step(E.own(2))
    assert jk_opp in g.discard and jk_own in g.hands[0] and len(g.hands[0]) == 4
    assert g.current == 0 and g.phase == E.START
    # opponent's Joker is snapped when known: P0 knows P1's Joker, P1 discards the other Joker
    h0b = [card(1, SPADES), card(5, SPADES), card(4, SPADES), card(3, SPADES)]
    h1b = [card(1, HEARTS), card(2, HEARTS), jk_opp, card(6, HEARTS)]
    g = CambioGame()
    g.reset(deck=make_deck(h0b, h1b, [card(9, SPADES), jk_own]))
    g.step(E.A_DRAW); g.step(E.A_DISCARD); g.step(E.opp(2))     # P0 now knows P1's Joker
    g.step(E.A_DRAW); g.step(E.A_DISCARD)                         # P1 discards a drawn Joker
    assert jk_opp in g.discard and len(g.hands[1]) == 3
    assert g.phase == E.GIVE and g.to_act == 0
