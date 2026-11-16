"""SenseVoice (sherpa-onnx) result -> Ahn `words`.

SenseVoice gives CTC token emit times only (no token ends, no per-syllable spans), and
tokens can span several syllables (' 생각을'). So no Hangul syllable can be marked
`aligned`: every word is styled as `word_fallback`, never split into invented syllable times.

Word end is a PROVISIONAL estimate: min(next word start, last token start + 0.2 s per
Hangul syllable of the last token). It is not a measured boundary; pause (gap) and
extension (duration) decisions inherit that error.
"""
from __future__ import annotations

SECONDS_PER_SYLLABLE = 0.2


def _hangul(text):
    return sum("가" <= c <= "힣" for c in text)


def words_from_sensevoice(tokens, timestamps, duration):
    """tokens/timestamps: parallel lists from the recognizer result; duration in seconds.

    A token with a leading space starts a new word; others continue the previous one
    (punctuation attaches without moving the word's last-token time).
    """
    if len(tokens) != len(timestamps):
        return []
    groups = []  # [text, first_ts, last_ts, last_token_body]
    for token, ts in zip(tokens, timestamps):
        body = token.strip()
        if not body:
            continue
        spoken = body.isalnum()
        if groups and not token[:1].isspace():
            groups[-1][0] += body
            if spoken:
                groups[-1][2], groups[-1][3] = ts, body
        else:
            groups.append([body, ts, ts, body])
    words = []
    for i, (text, first, last, last_body) in enumerate(groups):
        next_start = groups[i + 1][1] if i + 1 < len(groups) else duration
        end = min(next_start, last + SECONDS_PER_SYLLABLE * max(1, _hangul(last_body)), duration)
        if end > first:
            words.append(dict(text=text, start=float(first), end=float(end), units=[]))
    return words
