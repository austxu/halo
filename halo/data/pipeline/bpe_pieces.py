"""Piecewise BPE: where a tokenizer hands its BPE model whole texts, the model's merges are re-run over every repeated
word. A text cut where no vocabulary token spans the cut encodes piece by piece to the same ids, so each distinct piece
goes through the model once and every text is a join of remembered ids."""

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
    its whole normalizer, the delimiter a piece starts with, the patterns matching one piece of a normalized text, and
    the pattern of a text that needs the careful one. A raw text holding none of ``split_traps`` cuts at every space
    with no pattern at all; None where spaces are not the only delimiters."""

    replaced: str | None
    replacement: str | None
    delimiter: str
    pieces: re.Pattern
    careful_pieces: re.Pattern
    needs_care: re.Pattern | None
    added_tokens: re.Pattern | None
    split_traps: tuple[str, ...] | None

    def normalize(self, text: str) -> str:
        return text if self.replaced is None else text.replace(self.replaced, self.replacement)


def _component_state(component) -> dict | None:
    return None if component is None else json.loads(component.__getstate__())


def _literal_replacement(backend: Tokenizer) -> tuple[str | None, str | None] | None:
    """The ``(replaced, replacement)`` of a normalizer that only replaces one character by a literal, ``(None, None)``
    without a normalizer, None for any other normalizer or a pre-tokenizer that could split the normalized text."""
    normalizer, pre_tokenizer = _component_state(backend.normalizer), _component_state(backend.pre_tokenizer)
    replaced = replacement = None
    if normalizer is not None:
        replaced, replacement = normalizer.get("pattern", {}).get("String"), normalizer.get("content")
        if normalizer.get("type") != "Replace" or not isinstance(replaced, str) or len(replaced) != 1:
            return None
        if not isinstance(replacement, str) or replaced in replacement:
            return None
    if pre_tokenizer is not None:
        # A split on the character the normalizer has just removed never fires; anything else may.
        if pre_tokenizer.get("type") != "Split" or replaced is None:
            return None
        if pre_tokenizer.get("pattern", {}).get("String") != replaced:
            return None
    return replaced, replacement


def _cut_blockers(backend: Tokenizer, delimiter: str) -> set[str] | None:
    """The characters some vocabulary token holds right before ``delimiter``: a cut between such a character and the
    delimiter could split a merge. None when a token holds the unknown or a byte-fallback token there, since the
    character before such a cut is then not the one the text shows."""
    unknown = backend.model.unk_token
    blockers = set()
    for token in backend.get_vocab():
        if delimiter not in token:
            continue
        for at in range(1, len(token)):
            if token[at] == delimiter and token[at - 1] != delimiter:
                if token.endswith(unknown, 0, at) or _BYTE_TOKEN_END.search(token, 0, at):
                    return None
                blockers.add(token[at - 1])
    return blockers


def find_piece_split(backend: Tokenizer) -> PieceSplit | None:
    """The :class:`PieceSplit` of a tokenizer whose ids provably do not change when its texts are encoded piece by
    piece, else None. It needs a BPE model that merges by rank alone and maps every character to a symbol, a
    normalizer that at most replaces one character by a literal, no pre-tokenization, and added tokens matched in the
    raw text. A piece then starts at each run of the delimiter (the normalized space) unless a vocabulary token spans
    that boundary: a merge across a cut would be such a token, so none can happen."""
    model = backend.model
    if not isinstance(model, BPE) or model.dropout or model.ignore_merges:
        return None
    if model.continuing_subword_prefix or model.end_of_word_suffix or not model.unk_token:
        return None
    literal = _literal_replacement(backend)
    if literal is None:
        return None
    replaced, replacement = literal
    delimiter = replacement if replaced == " " else " "
    added = list(backend.get_added_tokens_decoder().values())
    if len(delimiter) != 1 or any(token.normalized for token in added):
        return None
    if backend.token_to_id(delimiter) is None or backend.token_to_id(model.unk_token) is None:
        return None
    blockers = _cut_blockers(backend, delimiter)
    if blockers is None:
        return None
    cut, held = re.escape(delimiter), "".join(map(re.escape, sorted(blockers)))
    unit = f"(?:[^{cut}{held}]|[{held}]{cut}*)" if held else f"[^{cut}]"
    contents = sorted((re.escape(token.content) for token in added), key=len, reverse=True)
    # A run of spaces, a delimiter the text holds itself and a blocker before a space each need the patterns.
    traps = ("  ", *({delimiter} - {" "}), *(blocker + " " for blocker in sorted(blockers)))
    return PieceSplit(
        replaced=replaced,
        replacement=replacement,
        delimiter=delimiter,
        pieces=re.compile(f"{cut}+[^{cut}]*|[^{cut}]+"),
        careful_pieces=re.compile(f"{cut}+{unit}*|{unit}+"),
        needs_care=re.compile(f"[{held}]{cut}") if held else None,
        added_tokens=re.compile("|".join(contents)) if contents else None,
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
    """Encodes texts through :class:`PieceSplit`. A text holding an added token's content takes the tokenizer's own
    batch encoder, and so does the first other text of every call, as a check on the pieces."""

    def __init__(self, backend: Tokenizer, split: PieceSplit) -> None:
        self._backend = backend
        self._split = split
        # Keyed by the piece, and by the word a piece holds after its one delimiter.
        self._pieces = _PieceIds(backend.model, "")
        self._words = _PieceIds(backend.model, split.delimiter)

    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """The ids of every text end to end, and each text's count."""
        added = self._split.added_tokens
        rows, checked = [], False
        for text in texts:
            if added is not None and added.search(text):
                rows.append(self._encode_whole(text))
                continue
            rows.append(self._encode_pieces(text))
            if not checked:
                self._verify(text, rows[-1])
                checked = True
        for memo in (self._pieces, self._words):
            if len(memo) > _MEMO_PIECES:
                memo.clear()
        lengths = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows)) // TOKEN_ID_DTYPE.itemsize
        return np.frombuffer(b"".join(rows), dtype=TOKEN_ID_DTYPE), lengths

    def _encode_pieces(self, text: str) -> bytes:
        split = self._split
        if split.split_traps is not None and not any(trap in text for trap in split.split_traps):
            # Single spaces alone: every piece is a space and the word after it, the text's start a piece of its own.
            start, *words = text.split(" ")
            body = b"".join(map(self._words.__getitem__, words))
            return self._pieces[start] + body if start else body
        normalized = split.normalize(text)
        if split.needs_care is not None and split.needs_care.search(normalized):
            pieces = split.careful_pieces.findall(normalized)
        else:
            pieces = split.pieces.findall(normalized)
        return b"".join(map(self._pieces.__getitem__, pieces))

    def _encode_whole(self, text: str) -> bytes:
        return array(_ID_CODE, self._backend.encode_batch_fast([text], add_special_tokens=False)[0].ids).tobytes()

    def _verify(self, text: str, row: bytes) -> None:
        if row != self._encode_whole(text):
            raise RuntimeError(
                "Piecewise BPE encoding disagrees with the tokenizer's own encoder on a text starting "
                f"{text[:80]!r}: find_piece_split accepted a tokenizer whose pieces are not independent."
            )
