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
    its whole normalizer, the patterns matching one piece, and the pattern of a text that needs the careful one."""

    replaced: str | None
    replacement: str | None
    pieces: re.Pattern
    careful_pieces: re.Pattern
    needs_care: re.Pattern | None
    added_tokens: re.Pattern | None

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
    return PieceSplit(
        replaced=replaced,
        replacement=replacement,
        pieces=re.compile(f"{cut}+[^{cut}]*|[^{cut}]+"),
        careful_pieces=re.compile(f"{cut}+{unit}*|{unit}+"),
        needs_care=re.compile(f"[{held}]{cut}") if held else None,
        added_tokens=re.compile("|".join(contents)) if contents else None,
    )


class PieceEncoder:
    """Encodes texts through :class:`PieceSplit`. A text holding an added token's content takes the tokenizer's own
    batch encoder, and so does the first other text of every call, as a check on the pieces."""

    def __init__(self, backend: Tokenizer, split: PieceSplit) -> None:
        self._backend = backend
        self._split = split
        self._memo: dict[str, bytes] = {}  # a piece's ids as TOKEN_ID_DTYPE bytes

    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """The ids of every text end to end, and each text's count."""
        pieces = [self._cut(text) for text in texts]
        model, memo = self._backend.model, self._memo
        for piece in set().union(*(cut for cut in pieces if cut is not None)) - memo.keys():
            memo[piece] = array(_ID_CODE, [token.id for token in model.tokenize(piece)]).tobytes()
        rows = [
            self._encode_whole(text) if cut is None else b"".join(map(memo.__getitem__, cut))
            for text, cut in zip(texts, pieces, strict=True)
        ]
        self._verify_first(texts, pieces, rows)
        if len(memo) > _MEMO_PIECES:
            memo.clear()
        lengths = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows)) // TOKEN_ID_DTYPE.itemsize
        return np.frombuffer(b"".join(rows), dtype=TOKEN_ID_DTYPE), lengths

    def _cut(self, text: str) -> list[str] | None:
        """The pieces of ``text``, None for a text an added token may match."""
        split = self._split
        if split.added_tokens is not None and split.added_tokens.search(text):
            return None
        normalized = split.normalize(text)
        if split.needs_care is not None and split.needs_care.search(normalized):
            return split.careful_pieces.findall(normalized)
        return split.pieces.findall(normalized)

    def _encode_whole(self, text: str) -> bytes:
        return array(_ID_CODE, self._backend.encode_batch_fast([text], add_special_tokens=False)[0].ids).tobytes()

    def _verify_first(self, texts: list[str], pieces: list[list[str] | None], rows: list[bytes]) -> None:
        for text, cut, row in zip(texts, pieces, rows, strict=True):
            if cut is not None:
                if row != self._encode_whole(text):
                    raise RuntimeError(
                        "Piecewise BPE encoding disagrees with the tokenizer's own encoder on a text starting "
                        f"{text[:80]!r}: find_piece_split accepted a tokenizer whose pieces are not independent."
                    )
                return
