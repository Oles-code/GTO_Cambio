"""Terminal UI for heads-up Cambio against an agent.

Card boxes, a table layout, a running event log, highlighted slots and
single-key actions. Any policy(game, player) -> action can be the opponent.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from typing import Optional

from cambio import engine as E
from cambio.engine import CARD_TYPE, CARD_VALUE, CambioGame

if os.name == "nt":                      # enable ANSI escape codes on Windows terminals
    os.system("")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RST, BOLD, DIM, REV = "\033[0m", "\033[1m", "\033[2m", "\033[7m"
RED, GREEN, YEL, BLUE, MAG, CYAN, GREY = ("\033[31m", "\033[32m", "\033[33m", "\033[34m",
                                          "\033[35m", "\033[36m", "\033[90m")
SUITS = "♠♣♥♦"
RANKS = {0: "JK", 11: "J", 12: "Q", 13: "K", 14: "K"}
ABILITY = {6: "peek at one of your own cards", 7: "peek at one of your own cards",
           8: "peek at one of the agent's cards", 9: "peek at one of the agent's cards",
           10: "swap entire hands with the agent", 11: "blind-swap one of your cards with one of the agent's",
           12: "look at one of the agent's cards, then optionally swap it with one of yours"}
PROMPT = {
    E.START: "Your turn: draw a card, or call CAMBIO (the agent then gets one last turn).",
    E.DRAWN: "Keep the drawn card by choosing a slot to replace, or discard it.",
    E.PEEK_OWN: "Peek: choose one of YOUR cards to look at.",
    E.PEEK_OPP: "Peek: choose one of the AGENT's cards to look at.",
    E.SWAP_HANDS: "Ten: swap your whole hand with the agent's?",
    E.JACK_OWN: "Jack: choose YOUR card to swap away (blind), or skip.",
    E.JACK_OPP: "Jack: choose the AGENT's card to take.",
    E.QUEEN_LOOK: "Queen: choose an AGENT card to look at.",
    E.QUEEN_SWAP: "Queen: swap that card with one of YOURS, or keep things as they are.",
    E.SNAP_CHOOSE: "Snap! Choose which matching card to snap.",
    E.GIVE: "You snapped an agent card: choose one of YOUR cards to give the agent.",
}
RULES = f"""{BOLD}How to play{RST}
  Lowest total wins.  Values: Joker 0 · A 1 · 2-10 face · J 11 · Q 12 · {BOLD}black K −1{RST} · {RED}{BOLD}red K 20{RST}
  You start with 4 face-down cards and have looked at the two on the left (slots 0 and 1).
  {BOLD}Each turn{RST}: draw a card, then either put it into one of your slots (the old card is
  discarded face-up) or discard it. Discarding a drawn special card lets you use it:
     6/7 peek at your card · 8/9 peek at an agent card · 10 swap whole hands
     J blind-swap one of yours with one of theirs · Q look at an agent card, optionally swap
  {BOLD}Snapping{RST}: whenever a card is discarded, anyone who has SEEN a card of the same rank
  (in either hand) snaps it automatically: that card is thrown away too. This includes a card
  you only see through the discarded card's own power (discard a 7, peek, find a 7 → snapped).
  Snapping one of the agent's cards makes you give them one of yours. Kings match each other
  (any colour), but nobody snaps their OWN black King (−1) or Joker (0); the other player's are fair game.
  The Cambio caller's cards can't be snapped, and the caller can't snap.
  {BOLD}Cambio{RST}: instead of drawing, call Cambio. Your hand is frozen; the agent gets one last
  turn (8, 9, 10, J and Q have no power on it), then all cards are revealed.
  Ties: more cards wins; if still tied, whoever called Cambio loses.
"""


def visible_len(s: str) -> int:
    return len(re.sub(r"\033\[[0-9;]*m", "", s))


def card_parts(c: int):
    t = CARD_TYPE[c]
    if c < 2:
        return "JK", "★", MAG
    suit = (c - 2) // 13
    rank = RANKS.get(t, "A" if t == 1 else str(t))
    return rank, SUITS[suit], (RED if suit >= 2 else "")


def short(c: int) -> str:
    r, s, col = card_parts(c)
    return f"{col}{r}{s}{RST}"


def box(c: Optional[int], face_up: bool, label: str = "", hl: bool = False,
        note: str = "") -> list[str]:
    edge = YEL + BOLD if hl else GREY
    top, bot = f"{edge}┌─────┐{RST}", f"{edge}└─────┘{RST}"
    side = f"{edge}│{RST}"
    if c is None:                               # empty / placeholder
        mid = [f"{GREY}│     │{RST}"] * 3
        top, bot = f"{GREY}┌ ─ ─ ┐{RST}", f"{GREY}└ ─ ─ ┘{RST}"
    elif face_up:
        r, s, col = card_parts(c)
        v = CARD_VALUE[c]
        mid = [f"{side}{col}{BOLD}{r:<2}{RST}  {col}{s}{RST}{side}",
               f"{side}     {side}",
               f"{side}{DIM}{('=' + str(v)):>5}{RST}{side}"]
    else:
        mid = [f"{side}{BLUE}░░░░░{RST}{side}"] * 3
    lab = f"{label:^7}"
    return [top] + mid + [bot, (YEL + BOLD if hl else GREY) + lab + RST, f"{note:^7}"]


def row(boxes: list[list[str]], gap: str = " ") -> str:
    if not boxes:
        return f"   {GREY}(no cards){RST}"
    return "\n".join("   " + gap.join(b[i] for b in boxes) for i in range(len(boxes[0])))


class Narrator:
    def __init__(self, human: int):
        self.h = human

    def who(self, p):
        return f"{GREEN}You{RST}" if p == self.h else f"{CYAN}Agent{RST}"

    def describe(self, g: CambioGame, a: int):
        """-> (message, set of highlighted (owner, slot))"""
        p, o, ph = g.to_act, 1 - g.to_act, g.phase
        w, you = self.who(p), p == self.h
        their = "your" if not you else "the agent's"
        if ph == E.START:
            if a == E.A_CALL:
                return f"{w} called {BOLD}{YEL}CAMBIO!{RST}", set()
            return f"{w} drew a card.", set()
        if ph == E.DRAWN:
            if a == E.A_DISCARD:
                return f"{w} discarded the drawn {short(g.drawn)}.", set()
            i = a - E.OWN0
            old = g.hands[p][i]
            return (f"{w} kept the drawn card in slot {i} and discarded {short(old)}"
                    + ("" if you else " from there") + ".", {(p, i)})
        if a == E.A_SKIP:
            return f"{w} chose not to use the ability.", set()
        if ph == E.PEEK_OWN:
            return f"{w} peeked at {'your' if you else 'their'} own slot {a - E.OWN0}.", {(p, a - E.OWN0)}
        if ph == E.PEEK_OPP:
            return f"{w} peeked at {their} slot {a - E.OPP0}.", {(o, a - E.OPP0)}
        if ph == E.SWAP_HANDS:
            return f"{w} {BOLD}swapped entire hands!{RST}", {(q, i) for q in (0, 1) for i in range(12)}
        if ph == E.JACK_OWN:
            return f"{w} picked own slot {a - E.OWN0} for a Jack swap…", {(p, a - E.OWN0)}
        if ph == E.JACK_OPP:
            i = g.pending_own
            return (f"{w} blind-swapped own slot {i} with {their} slot {a - E.OPP0}.",
                    {(p, i), (o, a - E.OPP0)})
        if ph == E.QUEEN_LOOK:
            return f"{w} looked at {their} slot {a - E.OPP0} with the Queen.", {(o, a - E.OPP0)}
        if ph == E.QUEEN_SWAP:
            j = g.pending_opp
            return (f"{w} swapped it with own slot {a - E.OWN0}.", {(p, a - E.OWN0), (o, j)})
        if ph == E.SNAP_CHOOSE:
            return f"{w} chose which card to snap.", set()
        if ph == E.GIVE:
            return (f"{w} handed over own slot {a - E.OWN0} "
                    f"({'to the agent' if you else 'to you'}).", set())
        return f"{w}: {E.action_name(a)}", set()


def action_keys(g: CambioGame) -> dict[str, int]:
    acts = g.legal_actions()
    has_own = any(E.OWN0 <= a < E.OPP0 for a in acts)
    has_opp = any(a >= E.OPP0 for a in acts)
    keys = {}
    for a in acts:
        if a == E.A_DRAW: k = "d"
        elif a == E.A_CALL: k = "c"
        elif a == E.A_DISCARD: k = "x"
        elif a == E.A_USE: k = "w"
        elif a == E.A_SKIP: k = "s"
        elif a < E.OPP0: k = ("y" if has_opp else "") + str(a - E.OWN0)
        else: k = ("a" if has_own else "") + str(a - E.OPP0)
        keys[k] = a
    return keys


class Screen:
    def __init__(self, human: int, score: list[int], game_no: int, agent_name: str):
        self.h = human
        self.events: list[str] = []
        self.score, self.game_no, self.agent_name = score, game_no, agent_name

    def log(self, msg: str):
        self.events.append(msg)

    def draw(self, g: CambioGame, hl=frozenset(), reveal: bool = False, menu: str = ""):
        h, o = self.h, 1 - self.h
        k = g.known[h]
        width = min(shutil.get_terminal_size((100, 40)).columns, 100)
        out = ["\033[2J\033[H"]
        title = f" CAMBIO · you vs {self.agent_name} "
        sc = f" game {self.game_no} · you {self.score[0]} – {self.score[2]} agent" + \
             (f" · {self.score[1]} draws" if self.score[1] else "") + " "
        out.append(f"{REV}{BOLD}{title}{RST}{GREY}{sc:>{max(0, width - len(title))}}{RST}")
        status = f"turn {g.turn} · deck {len(g.deck)} cards"
        if g.caller is not None:
            status += f" · {YEL}{BOLD}CAMBIO called by {'you' if g.caller == h else 'the agent'}" \
                      f"{' – last turn!' if not g.is_terminal else ''}{RST}"
        out.append(GREY + status + RST + "\n")
        mu = g.unseen_mean(h)

        def hand(owner, name):
            n = len(g.hands[owner])
            est = g.estimated_total(h, owner, mu)
            head = f" {BOLD}{name}{RST} {GREY}· {n} card{'s' if n != 1 else ''}"
            head += f" · total = {g.score(owner)}" if reveal else f" · your estimate ≈ {est:.1f}"
            out.append(head + RST)
            boxes = []
            for i, c in enumerate(g.hands[owner]):
                up = reveal or c in k
                note = ""
                if reveal and c not in k:
                    note = f"{GREY}unseen{RST}"
                elif owner == o and c in k:
                    note = f"{GREY}peeked{RST}"
                boxes.append(box(c, up, f"[{i}]", (owner, i) in hl, note))
            out.append(row(boxes))

        hand(o, f"{CYAN}AGENT{RST}")
        # middle row: deck, discard, drawn card
        mid = [box(0, False, f"deck {len(g.deck)}"),
               box(g.discard[-1] if g.discard else None, True, "discard")]
        drawn_txt = ""
        if g.drawn is not None and g.current == h and not reveal:
            mid += [[" " * 3] * 7, box(g.drawn, True, "drawn", True)]
            t = CARD_TYPE[g.drawn]
            ab = ABILITY.get(t)
            if ab and g.final_turn and t >= 8:
                ab = None
            drawn_txt = (f"   You drew {short(g.drawn)} (value {CARD_VALUE[g.drawn]})."
                         + (f"  Discard it to {ab}." if ab else ""))
        elif g.drawn is not None and not reveal:
            mid += [[" " * 3] * 7, box(0, False, "agent's")]
        out.append("")
        out.append(row(mid, gap="  "))
        if drawn_txt:
            out.append(drawn_txt)
        out.append("")
        hand(h, f"{GREEN}YOU{RST}")
        out.append(f"\n {GREY}── what happened ──────────────────────────────────────{RST}")
        for e in self.events[-7:]:
            out.append("   • " + e)
        if menu:
            out.append(f"\n {GREY}── your move ──────────────────────────────────────────{RST}")
            out.append(menu)
        print("\n".join(out), flush=True)


def menu_text(g: CambioGame) -> tuple[str, dict]:
    keys = action_keys(g)
    p, o = g.to_act, 1 - g.to_act
    lines = ["   " + BOLD + PROMPT.get(g.phase, E.PHASE_NAMES[g.phase]) + RST]
    simple, slots_own, slots_opp = [], [], []
    for k, a in keys.items():
        if a == E.A_DRAW: simple.append(f"[{k}] draw a card")
        elif a == E.A_CALL: simple.append(f"[{k}] call CAMBIO")
        elif a == E.A_DISCARD:
            ab = g._ability_phase(g.drawn) != E._END_TURN
            simple.append(f"[{k}] discard {short(g.drawn)}" + (" and use its power" if ab else ""))
        elif a == E.A_USE: simple.append(f"[{k}] swap hands")
        elif a == E.A_SKIP: simple.append(f"[{k}] skip")
        elif a < E.OPP0:
            c = g.hands[p][a - E.OWN0]
            slots_own.append(f"[{k}] " + (short(c) if c in g.known[p] else "??"))
        else:
            c = g.hands[o][a - E.OPP0]
            slots_opp.append(f"[{k}] " + (short(c) if c in g.known[p] else "??"))
    verb = {E.DRAWN: "replace your card", E.PEEK_OWN: "your card", E.JACK_OWN: "your card",
            E.QUEEN_SWAP: "your card", E.SNAP_CHOOSE: "your card", E.GIVE: "give"}
    if slots_own:
        lines.append(f"   {verb.get(g.phase, 'your card')}: " + "   ".join(slots_own))
    if slots_opp:
        lines.append("   agent's card: " + "   ".join(slots_opp))
    if simple:
        lines.append("   " + "    ".join(simple))
    lines.append(f"   {GREY}[h] rules   [q] quit{RST}")
    return "\n".join(lines), keys


def game_record(g: CambioGame, human: int, seed: int, actions: list, agent_name: str,
                member: Optional[str], agent_desc: Optional[str] = None) -> dict:
    """One finished game as a JSON-able dict. (seed, actions) replay it exactly:
    CambioGame(); reset(seed=seed, first_player=0); then step(a) for each [actor, a]."""
    a = 1 - human
    return dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), seed=seed, human_seat=human,
                rules=getattr(E, "RULES_VERSION", 1),
                agent=agent_name, agent_desc=agent_desc, agent_member=member,
                result=int(g.returns()[human]),            # +1 human win, -1 loss, 0 draw
                human_score=g.score(human), agent_score=g.score(a),
                human_cards=len(g.hands[human]), agent_cards=len(g.hands[a]),
                caller=None if g.caller is None else ("human" if g.caller == human else "agent"),
                turns=g.turn, actions=actions)


def append_record(path: str, rec: dict) -> None:
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def play_game(opponent, human: int, seed: int, score: list[int], game_no: int,
              agent_name: str = "the agent", delay: float = 0.9, input_fn=input,
              record: Optional[list] = None) -> int:
    """Play one game. If `record` is a list, the finished game's game_record() is appended."""
    g = CambioGame(log=True)
    g.reset(seed=seed, first_player=0)
    if hasattr(opponent, "new_game"):
        try:
            opponent.new_game(g)
        except TypeError:
            opponent.new_game()
    nar = Narrator(human)
    scr = Screen(human, score, game_no, agent_name)
    scr.log(f"New game. You {'go first' if human == 0 else 'go second'}; "
            f"you have looked at your slots 0 and 1.")
    seen_log, hl = 0, frozenset()
    actions = []
    while not g.is_terminal:
        if g.to_act == human:
            menu, keys = menu_text(g)
            scr.draw(g, hl, menu=menu)
            while True:
                s = input_fn("   > ").strip().lower()
                if s == "q":
                    raise KeyboardInterrupt
                if s == "h":
                    print(RULES); continue
                if s in keys:
                    a = keys[s]; break
                if s.isdigit() and ("y" + s) in keys and ("a" + s) not in keys:
                    a = keys["y" + s]; break
                print(f"   {GREY}type one of: {', '.join(keys)}  (h = rules, q = quit){RST}")
        else:
            a = opponent(g, g.to_act)
        msg, hl = nar.describe(g, a)
        actor = g.to_act
        g.step(a)
        actions.append([actor, int(a)])
        scr.log(msg)
        for line in g.log[seen_log:]:
            m = re.match(r"P(\d) snaps (\S+) from P(\d)", line)
            if m:
                sn, ow = int(m[1]), int(m[3])
                c = g.discard[-1]
                whose = ("their own" if sn != human else "your own") if sn == ow else \
                        ("your" if ow == human else "the agent's")
                scr.log(f"{YEL}Snap!{RST} {nar.who(sn)} matched and threw away {whose} {short(c)}.")
            elif "penalty" in line:
                q = int(line[1])
                scr.log(f"{nar.who(q)} lost the snap race and took a face-down penalty card.")
        seen_log = len(g.log)
        if actor != human and not g.is_terminal and delay > 0:
            scr.draw(g, hl)
            time.sleep(delay)
    r = g.returns()[human]
    s0, s1 = g.score(human), g.score(1 - human)
    if r > 0:
        verdict = f"{GREEN}{BOLD}You win!{RST} ({s0} vs {s1})"
    elif r < 0:
        verdict = f"{RED}{BOLD}The agent wins.{RST} ({s1} vs your {s0})"
    else:
        verdict = f"{BOLD}Draw.{RST}"
    if s0 == s1 and r != 0:
        verdict += f" {GREY}— tie on points, decided by "
        verdict += ("card count" if len(g.hands[0]) != len(g.hands[1]) else "the Cambio caller losing")
        verdict += RST
    score[{1: 0, 0: 1, -1: 2}[int(r)]] += 1
    scr.log(f"Game over after {g.turn} turns. " + verdict)
    scr.draw(g, frozenset(), reveal=True)
    if record is not None:
        record.append(game_record(g, human, seed, actions, agent_name,
                                  getattr(opponent, "current_name", None),
                                  getattr(opponent, "description", None) or repr(opponent)[:120]))
    return int(r)


def run(opponent, agent_name: str = "the agent", seat: Optional[int] = None,
        seed: Optional[int] = None, delay: float = 0.9, log_path: Optional[str] = None):
    """log_path: append every finished game to this JSON-lines file (None = no log)."""
    import random
    score = [0, 0, 0]
    # OS entropy, not the global `random`: loading an sb3 model reseeds the global
    # RNG with its training seed, which made every session replay the same deals.
    seed = seed if seed is not None else random.SystemRandom().randrange(10**9)
    print("\033[2J\033[H" + RULES)
    input(f"   {GREY}press Enter to start…{RST}")
    game = 0
    try:
        while True:
            s = seat if seat is not None else game % 2
            rec: list = []
            play_game(opponent, s, seed + game, score, game + 1, agent_name, delay, record=rec)
            if log_path and rec:
                try:
                    append_record(log_path, rec[0])
                except OSError as e:
                    print(f"   {GREY}(could not save the game log: {e}){RST}")
            name = getattr(opponent, "current_name", None)
            if name:
                print(f"   {GREY}(the agent played with its '{name}' network this game){RST}")
            if input("\n   Play again? [Y/n] ").strip().lower().startswith("n"):
                break
            game += 1
    except (KeyboardInterrupt, EOFError):
        pass
    print(f"\n   Final score — you {score[0]}, agent {score[2]}" +
          (f", draws {score[1]}" if score[1] else "") + ". Thanks for playing!")
    if log_path:
        print(f"   {GREY}Games are saved to {log_path}{RST}")
