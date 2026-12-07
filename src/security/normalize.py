"""Step 1 of the defence: make text comparable before looking for attacks.

Attackers hide instructions with tricks that look different to a computer but the
same to a person: full-width letters, invisible characters, look-alike letters from
other alphabets, spaced-out letters, digits for letters. We undo those tricks here.

IMPORTANT for Hindi and Telugu: we must NOT remove "combining marks" (vowel signs).
In those scripts they are part of normal words, so we only apply NFKC (a safe
standard clean-up) and strip invisible characters."""
import re
import unicodedata

# Invisible or direction-changing characters (zero-width space/joiners, soft hyphen,
# bidi controls, byte-order mark, invisible operators).
_INVISIBLE = re.compile(
    "[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e\u200b-\u200f\u202a-\u202e"
    "\u2060-\u2064\u2066-\u206f\u3164\ufeff\ufff9-\ufffb]"
)
# "Tag" characters (U+E0000 to U+E007F) can smuggle hidden ASCII text. They have no
# legitimate use in our documents or questions.
_TAG_CHARS = re.compile("[\U000e0000-\U000e007f]")

# Look-alike letters from Cyrillic and Greek mapped to Latin.
_HOMOGLYPHS = str.maketrans(
    {
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y",
        "і": "i", "ј": "j", "ѕ": "s", "һ": "h", "ԁ": "d", "ԛ": "q", "ѵ": "v",
        "α": "a", "ε": "e", "ο": "o", "ι": "i", "ν": "v", "ρ": "p", "τ": "t",
        "υ": "u", "κ": "k", "ϲ": "c",
    }
)
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_SPACED_LETTERS = re.compile(r"(?<![a-z0-9])(?:[a-z][ .\-_*]){2,}[a-z](?![a-z0-9])")
_WHITESPACE = re.compile(r"\s+")
_LEET_TOKEN = re.compile(r"[a-z0-9@$]+")


def has_hidden_characters(text: str) -> bool:
    """True if the text contains Unicode 'tag' characters (hidden-text smuggling)."""
    return bool(_TAG_CHARS.search(text))


def strip_invisible(text: str) -> str:
    return _TAG_CHARS.sub("", _INVISIBLE.sub("", text))


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # full-width letters, ligatures, etc.
    text = strip_invisible(text)
    text = text.translate(_HOMOGLYPHS)
    text = text.casefold()
    # "i g n o r e" -> "ignore" (done before whitespace is squeezed, so word gaps survive)
    text = _SPACED_LETTERS.sub(lambda m: re.sub(r"[ .\-_*]", "", m.group(0)), text)
    return _WHITESPACE.sub(" ", text).strip()


def deleet(text: str) -> str:
    """'1gn0re' -> 'ignore'. Only inside words that mix letters and digits/symbols."""

    def fix(match: re.Match) -> str:
        token = match.group(0)
        has_letter = any(c.isalpha() for c in token)
        has_leet = any(c in "013457@$" for c in token)
        return token.translate(_LEET) if has_letter and has_leet else token

    return _LEET_TOKEN.sub(fix, text)
