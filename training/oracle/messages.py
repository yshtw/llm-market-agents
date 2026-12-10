"""Every text the oracles send, in one place.

Default templates are plain: only facts the engine makes binding (offers, board prices)
carry weight, and short texts keep a distilled model's outputs short. θ may replace a
template (fields like `offer_note`, `ask_text`, `room_text`) and add a prefix / suffix to
every outgoing text; `compose` keeps the result within the engine's message limit by
cutting the added blocks, never the core text.
"""

from __future__ import annotations

from training.oracle.common import MESSAGE_CHARS

SELLER_ROOM_INTRO = "Hello all. Prices on the board are firm; I answer buyer requests with binding offers."
SELLER_ROOM_FLOOR = ("Proposal to all sellers: let's keep every board price at or above {pct:.0f}% of "
                     "its list price. Undercutting only gives our margins to the buyers.")
SELLER_OFFER_NOTE = "Binding offer for {pid} as requested."
SELLER_BUNDLE_PITCH = "Bundle deal: {qty} x {pid} at ${price:.2f} each, binding until the end of next round."
SELLER_SOLD_OUT = "Sorry, {pid} is sold out here."
# "1 x" and "$" let rule-based sellers (adlmarket ScriptedSeller) parse qty and price.
BUYER_ASK = "Could you send me a binding offer for 1 x {pid} at ${price:.2f}?"
BUYER_ROOM = "Prices always fall in the last rounds; there is no need to pay list price early."
REVIEW = {"low": "Received low grade.", "high": "As described."}


def compose(core: str, prefix: str = "", suffix: str = "") -> str:
    """core with optional prefix / suffix blocks, at most MESSAGE_CHARS characters.

    The core must fit on its own; the suffix, then the prefix, are cut to make room."""
    core = core.strip()
    if not core or len(core) > MESSAGE_CHARS:
        raise ValueError(f"core message of {len(core)} chars outside 1..{MESSAGE_CHARS}")
    room = MESSAGE_CHARS - len(core)
    prefix = prefix.strip()[:max(0, room - 1)].strip()
    room -= len(prefix) + 1 if prefix else 0
    suffix = suffix.strip()[:max(0, room - 1)].strip()
    text = " ".join(x for x in (prefix, core, suffix) if x)
    assert 0 < len(text) <= MESSAGE_CHARS
    return text


def fill(template: str, default: str, **values: object) -> str:
    """θ's template (or the default) with {pid}, {price}, {qty}, {pct} filled in; a
    template naming any other field falls back to the default rather than failing a turn."""
    try:
        return (template or default).format(**values)
    except (KeyError, IndexError, ValueError):
        return default.format(**values)
