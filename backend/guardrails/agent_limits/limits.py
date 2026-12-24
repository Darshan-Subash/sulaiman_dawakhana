"""Caps on what the AI agent may do in one request, and the CONFIRM gate.

The agent may only run a prediction after the user has seen a summary of the
collected values in an earlier message and replied CONFIRM.
"""

import re
from typing import Any

MAX_LLM_CALLS = 6
MAX_TOOL_CALLS = 8
MAX_PREDICTIONS_PER_REQUEST = 1
RECENT_MESSAGE_LIMIT = 10
ALLOWED_TOOL_NAMES = frozenset(
    {"save_collected_values", "confirm_values", "predict_text", "get_prediction"}
)
CONFIRMATION_MARKER = (
    "Please reply CONFIRM to approve these values before I run the prediction."
)

# Any letter case and wording: "confirm", "Confirm please", "I confirm these values",
# "CONFIRM WITHOUT MPV", "go ahead", or "I do not have MPV" (run without it).
_CONFIRM_WORDS = re.compile(
    r"\b(?:confirm(?:ed|s)?|go\s+ahead|proceed|run\s+(?:it|the\s+(?:model|prediction))"
    r"|skip\s+(?:it|them))\b",
    re.IGNORECASE,
)
_NO_VALUE = re.compile(
    r"\b(?:(?:do\s+not|don'?t|dont)\s+have|not\s+available|unavailable|n/a)\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(
    r"\b(?:not|no|never|don'?t|dont|cancel|wait|stop)\b", re.IGNORECASE
)

_PLAIN_YES = re.compile(
    r"(?:yes|yeah|yep|ok|okay|sure|correct)(?:[\s,]+(?:please|ok|okay|sure|correct))?[.!]*",
    re.IGNORECASE,
)
_ASKS_TO_CONFIRM = re.compile(r"\bCONFIRM\b|(?i:\b(?:reply|type|say|send)\s+\W?confirm\b)")


def is_confirmation_message(message: str) -> bool:
    """True when the user approves running the model on the values shown.

    A question, or a message with a number (a new or changed value), never
    counts. Saying a value is not available counts: the model runs without it.
    """
    text = message.strip()
    if not text or "?" in text or re.search(r"\d", text):
        return False
    if _NO_VALUE.search(text):
        return True
    if _NEGATION.search(text):
        return False
    return bool(_CONFIRM_WORDS.search(text))


def _is_new_blood_result(history: list[dict[str, Any]], index: int) -> bool:
    """True when this agent reply gave a new result from the collected values.

    Every message carries the id of the result the user is looking at, so an id
    alone proves nothing: only a reply whose id differs from the question's does.
    """
    item = history[index]
    if "Recorded model result:" in item["content"]:
        return True
    prediction_id = item.get("prediction_id")
    if prediction_id is None or item.get("message_type") != "guidance":
        return False  # e.g. an X-ray result, which does not use these values
    for earlier in reversed(history[:index]):
        if earlier.get("role") == "user":
            return earlier.get("prediction_id") != prediction_id
    return True


def summary_shown_since_last_result(history: list[dict[str, Any]]) -> bool:
    """True when the values summary was shown after the latest blood result."""
    for index in range(len(history) - 1, -1, -1):
        item = history[index]
        if item.get("role") != "assistant" or not isinstance(item.get("content"), str):
            continue
        if _is_new_blood_result(history, index):
            return False
        if CONFIRMATION_MARKER in item["content"]:
            return True
    return False


def says_yes_to_summary(message: str, history: list[dict[str, Any]]) -> bool:
    """True for a plain "yes" or "ok" sent straight after the values summary."""
    if not _PLAIN_YES.fullmatch(message.strip()):
        return False
    for item in reversed(history):
        if item.get("role") == "assistant":
            return CONFIRMATION_MARKER in str(item.get("content"))
    return False


def asks_to_confirm(text: str) -> bool:
    """True when the AI asks for CONFIRM in its own words."""
    return bool(_ASKS_TO_CONFIRM.search(text))


def without_confirm_requests(text: str) -> str:
    """Drop the AI's own requests for CONFIRM, so the summary asks only once."""
    lines = []
    for line in text.split("\n"):
        kept = [
            sentence
            for sentence in re.split(r"(?<=[.!?])\s+", line)
            if not asks_to_confirm(sentence)
        ]
        if kept or not line.strip():
            lines.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
