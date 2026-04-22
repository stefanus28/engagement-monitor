# classifier.py — Application activity classifier
# =================================================
"""
Classifies an active window title + process name into:
  'productive' | 'non-productive' | 'unknown'

Uses pattern lists defined in config.py so they can be extended
without touching this file.
"""

from config import PRODUCTIVE_PATTERNS, NON_PRODUCTIVE_PATTERNS


def classify_app(window_title: str, process_name: str = "") -> str:
    """
    Returns 'productive', 'non-productive', or 'unknown'.
    Both arguments are lowercased before matching.
    """
    text = f"{window_title or ''} {process_name or ''}".lower()

    for pattern in PRODUCTIVE_PATTERNS:
        if pattern in text:
            return "productive"

    for pattern in NON_PRODUCTIVE_PATTERNS:
        if pattern in text:
            return "non-productive"

    return "unknown"
