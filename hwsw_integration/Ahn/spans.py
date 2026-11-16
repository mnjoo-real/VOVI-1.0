"""Caption rendering: styled spans (port of live-core.js liveSpans) and OLED style tokens."""
from __future__ import annotations
from .config import MappingConfig

WHITE = {"color": "#FFFFFF", "font_weight": 500}


def live_spans(words, condition="ahn", elapsed=None, partial_text=None, mapping=None):
    """Spans for a finalized utterance. `elapsed` = seconds since the first word starts;
    None shows every word. Words appear whole, at their start time, not syllable by syllable.

    condition: 'stt' -> plain white 500; 'ahn' (and Ahn+Emotion) -> full style.
    Markers: ~ right after the unit, ! once at word end, … before the separating space.
    """
    mapping = mapping or MappingConfig()
    if partial_text is not None:  # unconfirmed partial caption
        return [dict(text=partial_text, **WHITE)]
    if not words:
        return []
    first = words[0]["start"]
    shown = [w for w in words if elapsed is None or w["start"] - first <= elapsed + 1e-6]
    if condition == "stt":
        text = "".join((w.get("separator", " ") if i else "") + w["text"] for i, w in enumerate(shown))
        return [dict(text=text, **WHITE)]
    spans = []
    for word in shown:
        if word.get("pause"):
            spans.append(dict(text=mapping.pause_before, **WHITE))
        if spans and word.get("separator", " ") != "":
            spans.append(dict(text=word.get("separator", " ")))
        units = word.get("display_units") or [dict(text=word["text"])]
        for unit in units:
            spans.append(dict(unit))
            if unit.get("extension"):
                spans.append({**unit, "text": mapping.extension})
        if word.get("emphasis"):
            spans.append({**units[-1], "text": mapping.emphasis})
    return spans


def to_style_tokens(words):
    """Convert styled words to the CPU pipeline's Caption.style_tokens (1-bit OLED approximation).

    The OLED cannot show color; weight >= 700 maps to bold and ~ ! … come from the flags.
    render_caption appends ~ / ! / … after each token, so the pause flag is placed on the
    previous token to keep the marker before the separating space.
    """
    tokens = []
    for index, word in enumerate(words):
        if index:
            if word.get("pause"):
                tokens[-1]["pause"] = True  # last unit of previous word, before the space
            separator = word.get("separator", " ")
            if separator:
                tokens.append(dict(text=separator, weight=500))
        units = word.get("display_units") or [dict(text=word["text"])]
        for pos, unit in enumerate(units):
            tokens.append(dict(text=unit["text"], weight=unit.get("font_weight", 500),
                               extension=bool(unit.get("extension")),
                               emphasis=bool(word.get("emphasis")) and pos == len(units) - 1))
    return tokens
