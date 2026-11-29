"""Crisis support. Shown independently of any model score."""
import re

HELP_TEXT = (
    "**You don't have to handle this alone.**\n\n"
    "- **Tele-MANAS** (Govt. of India, 24x7, free): **14416** or **1-800-891-4416**\n"
    "- **Emergency** (India): **112**\n"
    "- Outside India, contact your local emergency number.\n\n"
    "If you may be in immediate danger, call now or ask someone nearby to stay with you."
)

# A simple safety net, not a risk detector. It can miss things.
_PATTERNS = [
    r"suicid", r"kill(ing)? myself", r"end(ing)? my life", r"want(ed)? to die",
    r"better off dead", r"self[- ]?harm", r"(hurt|cut)(ting)? myself",
    r"no reason to live", r"(don'?t|do not) want to (live|be alive)",
]


def mentions_self_harm(text):
    text = (text or "").lower().replace("’", "'")
    return any(re.search(p, text) for p in _PATTERNS)
