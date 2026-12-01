"""Track/artist name normalization for joining Spotify Tracks Dataset (no user data)
against LastFM-1K (user listening events, no Spotify track IDs).

The join is name-based and therefore lossy by construction — remixes, live versions,
"feat." credits, and typos will not match. That loss rate is itself a reported finding
(see notebooks/01_data_audit.ipynb), not something to hide by over-fuzzing the match.

Accents on Latin letters are stripped ("Beyoncé" -> "beyonce"), but letters and digits
from every other script are kept, so "Jay Chou - 青花瓷" and "Jay Chou - 晴天" stay two
different keys instead of both collapsing to "jay chou|||".
"""

import re
import unicodedata

_PAREN_RE = re.compile(r"[\(\[][^\)\]]*[\)\]]")
_FEAT_RE = re.compile(r"\b(feat\.?|featuring|ft\.?)\b.*$", re.IGNORECASE)
# ASCII punctuation and symbols become spaces. Non-ASCII characters are left alone here:
# _fold has already removed every non-ASCII character that is not a letter, digit or mark.
_PUNCT_RE = re.compile(r"[^a-z0-9\s\u0080-\U0010FFFF]")
_WS_RE = re.compile(r"\s+")


def _fold(name: str) -> str:
    """Decompose (NFKD), drop accents on ASCII letters, keep non-ASCII letters and digits
    with their own marks, drop other non-ASCII characters (symbols, emoji, curly quotes),
    then recompose (NFC) so a kana or Cyrillic letter keeps its mark."""
    out = []
    keep_marks = False  # True right after a kept non-ASCII letter or digit
    for ch in unicodedata.normalize("NFKD", name):
        if ch.isascii():
            out.append(ch)
            keep_marks = False
            continue
        kind = unicodedata.category(ch)[0]
        if kind == "M":
            if keep_marks:
                out.append(ch)
        elif kind in "LN":
            out.append(ch)
            keep_marks = True
        else:
            keep_marks = False
    return unicodedata.normalize("NFC", "".join(out))


def _clean(s: str, drop_clauses: bool) -> str:
    if drop_clauses:
        s = _PAREN_RE.sub(" ", s)
        s = _FEAT_RE.sub(" ", s)
    s = _PUNCT_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def normalize_name(name: str) -> str:
    """Lowercase, strip accents/punctuation, drop parenthetical and feat. clauses.

    A non-blank name never normalizes to "": a name that is only a bracketed part (the
    artist "[Alexandros]") keeps its text, and a name made only of symbols (the band
    "!!!") falls back to its casefolded original.
    """
    if not isinstance(name, str) or not name.strip():
        return ""
    folded = (name if name.isascii() else _fold(name)).casefold()
    return (
        _clean(folded, drop_clauses=True)
        or _clean(folded, drop_clauses=False)
        or _WS_RE.sub(" ", unicodedata.normalize("NFKC", name).casefold()).strip()
    )


def primary_artist(artists_field: str) -> str:
    """Spotify's `artists` column is ';'-separated for collabs; take the first credited."""
    if not isinstance(artists_field, str) or not artists_field:
        return ""
    return artists_field.split(";")[0].strip()


def join_key(artist: str, track: str) -> str:
    """'artist|||track', both normalized: the only id the two datasets share. It is lossy,
    so it cannot be turned back into a display name ("AC/DC" becomes "ac dc")."""
    return f"{normalize_name(artist)}|||{normalize_name(track)}"
