"""Piecewise BPE: where a tokenizer hands its BPE model whole texts, the model's merges are re-run over every repeated
word. A text cut where no vocabulary token spans the cut encodes piece by piece to the same ids, so each distinct piece
goes through the model once and every text is a join of remembered ids."""

import itertools
import json
import re
from array import array
from dataclasses import dataclass

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE

# The width ``datasets`` stores a map's ``input_ids`` at.
TOKEN_ID_DTYPE = np.dtype(np.int32)
# Distinct pieces a worker remembers before it starts over, which bounds its memory on a corpus of any size.
_MEMO_PIECES = 1 << 20
# The token a BPE model with ``byte_fallback`` emits for one byte of a character outside its vocabulary.
_BYTE_TOKEN_END = re.compile(r"<0x[0-9A-Fa-f]{2}>$")
_ID_CODE = TOKEN_ID_DTYPE.char


@dataclass(frozen=True)
class PieceSplit:
    """How a tokenizer's texts cut into pieces its BPE model encodes independently: the literal replacement that is
    its whole normalizer, the delimiter it prepends (to every part of a text between added tokens, or only where
    ``prepends_once`` and ``prepends_before_delimiter`` say), the delimiter a piece starts with and the pattern of a
    delimiter a normalized text is cut at. ``added_tokens`` captures an added token a text is cut around first, as the
    tokenizer does; a text matching ``stripping_tokens``, the ones that also take the spaces beside them or need a
    word's edge, is left to the tokenizer. A raw text holding none of ``split_traps`` cuts at every space with no
    pattern at all; None where spaces are not the only delimiters."""

    replaced: str | None
    replacement: str | None
    prepended: str
    prepends_before_delimiter: bool
    prepends_once: bool
    delimiter: str
    cut: re.Pattern
    added_tokens: re.Pattern | None
    stripping_tokens: re.Pattern | None
    split_traps: tuple[str, ...] | None

    def find_prepended(self, text: str, at_start: bool) -> str:
        """What the tokenizer puts before ``text``, a whole text or what stands between two added tokens of one
        (``at_start`` for the part a text starts with); ``text`` is not empty."""
        if self.prepends_once and not at_start:
            return ""
        if not self.prepends_before_delimiter and text[0] in (" ", self.delimiter):
            return ""
        return self.prepended


def _component_state(component) -> dict | None:
    return None if component is None else json.loads(component.__getstate__())


def _space_replacement(backend: Tokenizer) -> dict | None:
    """The :class:`PieceSplit` fields of a tokenizer that only replaces one character by a literal and hands its model
    the whole text: a ``Replace`` normalizer (after a ``Prepend`` of that literal, SentencePiece's dummy prefix), a
    ``Metaspace`` pre-tokenizer that does not split, or nothing at all. None for any other normalizer or
    pre-tokenizer."""
    normalizer, pre_tokenizer = _component_state(backend.normalizer), _component_state(backend.pre_tokenizer)
    fields = {"replaced": None, "replacement": None, "prepended": ""}
    fields.update(prepends_before_delimiter=True, prepends_once=False)
    if normalizer is None and pre_tokenizer is not None and pre_tokenizer.get("type") == "Metaspace":
        scheme = pre_tokenizer.get("prepend_scheme")
        if pre_tokenizer.get("split") is not False or scheme not in ("always", "first", "never"):
            return None
        replacement = pre_tokenizer.get("replacement")
        prepended = "" if scheme == "never" else replacement
        fields.update(replaced=" ", replacement=replacement, prepended=prepended)
        fields.update(prepends_before_delimiter=False, prepends_once=scheme == "first")
        return fields if isinstance(replacement, str) and " " not in replacement else None
    if normalizer is not None:
        steps = normalizer.get("normalizers", [])
        if normalizer.get("type") == "Sequence" and len(steps) == 2 and steps[0].get("type") == "Prepend":
            fields.update(prepended=str(steps[0].get("prepend")))
            normalizer = steps[1]
        replaced, replacement = normalizer.get("pattern", {}).get("String"), normalizer.get("content")
        if normalizer.get("type") != "Replace" or not isinstance(replaced, str) or len(replaced) != 1:
            return None
        if not isinstance(replacement, str) or replaced in replacement:
            return None
        if fields["prepended"] and (replaced != " " or fields["prepended"] != replacement):
            return None
        fields.update(replaced=replaced, replacement=replacement)
    if pre_tokenizer is not None:
        # A split on the character the normalizer has just removed never fires; anything else may.
        if pre_tokenizer.get("type") != "Split" or fields["replaced"] is None:
            return None
        if pre_tokenizer.get("pattern", {}).get("String") != fields["replaced"]:
            return None
    return fields


def _cut_blockers(vocabulary: dict[str, int], unknown: str, delimiter: str) -> set[str] | None:
    """The characters some token of ``vocabulary`` holds right before ``delimiter``: a cut between such a character
    and the delimiter could split a merge. None when a token holds the unknown or a byte-fallback token there, since
    the character before such a cut is then not the one the text shows."""
    blockers = set()
    for token in vocabulary:
        at = token.find(delimiter, 1)
        while at > 0:
            if token[at - 1] != delimiter:
                if token.endswith(unknown, 0, at) or _BYTE_TOKEN_END.search(token, 0, at):
                    return None
                blockers.add(token[at - 1])
            at = token.find(delimiter, at + 1)
    return blockers


def find_piece_split(backend: Tokenizer) -> PieceSplit | None:
    """The :class:`PieceSplit` of a tokenizer whose ids provably do not change when its texts are encoded piece by
    piece, else None. It needs a BPE model that merges by rank alone and maps every character to a symbol, a
    normalizer that at most replaces one character by a literal, no pre-tokenization, and added tokens matched in the
    raw text. A piece then starts at each run of the delimiter (the normalized space) unless a vocabulary token spans
    that boundary: a merge across a cut would be such a token, so none can happen."""
    model = backend.model
    if not isinstance(model, BPE) or model.dropout or model.ignore_merges or backend.encode_special_tokens:
        return None
    if model.continuing_subword_prefix or model.end_of_word_suffix or not model.unk_token:
        return None
    fields = _space_replacement(backend)
    if fields is None:
        return None
    replaced, replacement = fields["replaced"], fields["replacement"]
    delimiter = replacement if replaced == " " else " "
    added = list(backend.get_added_tokens_decoder().values())
    if len(delimiter) != 1 or any(token.normalized for token in added):
        return None
    if backend.token_to_id(delimiter) is None or backend.token_to_id(model.unk_token) is None:
        return None
    vocabulary = backend.get_vocab()
    blockers = _cut_blockers(vocabulary, model.unk_token, delimiter)
    if blockers is None:
        return None
    cut, held = re.escape(delimiter), "".join(map(re.escape, sorted(blockers)))
    # Longest first, as the tokenizer matches them.
    added.sort(key=lambda token: len(token.content), reverse=True)
    contents = "|".join(re.escape(token.content) for token in added)
    stripping = "|".join(
        re.escape(token.content) for token in added if token.lstrip or token.rstrip or token.single_word
    )
    # A run of spaces, a delimiter the text holds itself and a blocker before a space each need the pattern.
    traps = ("  ", *({delimiter} - {" "}), *(blocker + " " for blocker in sorted(blockers)))
    return PieceSplit(
        **fields,
        delimiter=delimiter,
        # One delimiter alone, after no blocker: a run of them stays inside the piece it follows.
        cut=re.compile(f"(?<![{cut}{held}]){cut}(?!{cut})"),
        added_tokens=re.compile(f"({contents})") if contents else None,
        stripping_tokens=re.compile(stripping) if stripping else None,
        split_traps=traps if replaced in (None, " ") else None,
    )


class _PieceIds(dict):
    """The ids of ``prefix + piece`` as ``TOKEN_ID_DTYPE`` bytes, taken from the BPE model the first time a piece is
    looked up."""

    def __init__(self, model: BPE, prefix: str) -> None:
        super().__init__()
        self._tokenize = model.tokenize
        self._prefix = prefix

    def __missing__(self, piece: str) -> bytes:
        ids = array(_ID_CODE, [token.id for token in self._tokenize(self._prefix + piece)]).tobytes()
        self[piece] = ids
        return ids


class PieceEncoder:
    """Encodes texts through :class:`PieceSplit`. A text holding an added token that strips takes the tokenizer's own
    batch encoder, and so does the first other text of every call, as a check on the pieces."""

    def __init__(self, backend: Tokenizer, split: PieceSplit) -> None:
        self._backend = backend
        self._split = split
        # Keyed by the piece, and by the word a piece holds after its one delimiter.
        self._pieces = _PieceIds(backend.model, "")
        self._words = _PieceIds(backend.model, split.delimiter)
        self._added = {
            token.content: array(_ID_CODE, [token_id]).tobytes()
            for token_id, token in backend.get_added_tokens_decoder().items()
        }

    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """The ids of every text end to end, and each text's count."""
        stripping = self._split.stripping_tokens
        rows, checked = [], False
        for text in texts:
            if stripping is not None and stripping.search(text):
                rows.append(self._encode_whole(text))
                continue
            rows.append(self._encode_segments(text))
            if not checked:
                self._verify(text, rows[-1])
                checked = True
        for memo in (self._pieces, self._words):
            if len(memo) > _MEMO_PIECES:
                memo.clear()
        lengths = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows)) // TOKEN_ID_DTYPE.itemsize
        return np.frombuffer(b"".join(rows), dtype=TOKEN_ID_DTYPE), lengths

    def _encode_segments(self, text: str) -> bytes:
        """The text's added tokens as their ids, and each segment between them as a text of its own."""
        added = self._split.added_tokens
        segments = [text] if added is None else added.split(text)
        if len(segments) == 1:
            return self._encode_pieces(text, True)
        segments[0] = self._encode_pieces(segments[0], True)
        segments[2::2] = map(self._encode_pieces, segments[2::2], itertools.repeat(False))
        segments[1::2] = map(self._added.__getitem__, segments[1::2])
        return b"".join(segments)

    def _encode_pieces(self, text: str, at_start: bool) -> bytes:
        split = self._split
        if not text:
            return b""
        prepended = split.find_prepended(text, at_start)
        # A leading space makes a run of delimiters with a prepended one.
        trapped = split.split_traps is None or (prepended and text[0] == " ")
        if trapped or any(trap in text for trap in split.split_traps):
            text = text if split.replaced is None else text.replace(split.replaced, split.replacement)
            start, *words = split.cut.split(prepended + text)
        elif prepended:
            # Single spaces alone, behind the prepended delimiter: every piece is a delimiter and a word.
            start, words = "", text.split(" ")
        else:
            # Without it the text's start is a piece of its own.
            start, *words = text.split(" ")
        body = b"".join(map(self._words.__getitem__, words))
        return self._pieces[start] + body if start else body

    def _encode_whole(self, text: str) -> bytes:
        return array(_ID_CODE, self._backend.encode_batch_fast([text], add_special_tokens=False)[0].ids).tobytes()

    def _verify(self, text: str, row: bytes) -> None:
        if row != self._encode_whole(text):
            raise RuntimeError(
                "Piecewise BPE encoding disagrees with the tokenizer's own encoder on a text starting "
                f"{text[:80]!r}: find_piece_split accepted a tokenizer whose pieces are not independent."
            )
