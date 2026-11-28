"""Normalize and tokenize Turkish text for word-based features.

Use with TfidfVectorizer(preprocessor=preprocess_text, tokenizer=tokenize,
                         lowercase=False, token_pattern=None).
"""

import re
from html import unescape
from unicodedata import normalize


_TURKISH_CASE = str.maketrans({"I": "ı", "İ": "i"})
_KEYCAP = r"[0-9#*]\ufe0f?\u20e3"
_WORD = rf"(?:(?!{_KEYCAP})\w)+"
_URL = re.compile(
    rf"\b(?:https?://|ftp://|www\.)[\w\[]"
    rf"(?:(?!{_KEYCAP})[\w:/?#\[\]@!$&()*+,;=%.~\-])*",
    re.IGNORECASE,
)
_MENTION = re.compile(rf"(?<![\w@])@{_WORD}")
_HASHTAG = re.compile(r"[#＃]+(?=\w)")
_BRACKETS = {")": "(", "]": "["}

# Keep emoji presentation selectors, skin tones, and joined sequences together.
_SYMBOL = r"[^\w\s][\ufe0e\ufe0f]?[\U0001f3fb-\U0001f3ff]?"
_TOKENS = re.compile(
    rf"{_KEYCAP}|[\U0001f1e6-\U0001f1ff]{{2}}"
    rf"|{_SYMBOL}(?:\u200d{_SYMBOL})*|{_WORD}"
)


def _remove_url(match):
    url = match.group()
    end = len(url)
    while end:
        char = url[end - 1]
        if char not in ".,!?;:" and not (
            char in _BRACKETS and url.count(char, 0, end) > url.count(_BRACKETS[char], 0, end)
        ):
            break
        end -= 1
    return " " + url[end:]


def preprocess_text(text):
    """Decode entities, lowercase in Turkish, and remove social text markup."""
    text = normalize("NFC", unescape(text))
    text = _URL.sub(_remove_url, text)
    text = _MENTION.sub(" ", text)
    text = _HASHTAG.sub(" ", text)
    text = text.translate(_TURKISH_CASE).lower()
    return normalize("NFC", " ".join(text.split()))


def tokenize(text):
    """Split normalized text into words, emoji sequences, and punctuation."""
    return _TOKENS.findall(text)
