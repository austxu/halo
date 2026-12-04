"""Tiny tokenizers trained in memory for the bulk text encoder's tests: BPE models fed whole texts the way Gemma's is
(a literal space replacement and no working pre-tokenizer), and a word-level one that pre-tokenizes."""

import json

from tokenizers import AddedToken, Regex, Tokenizer, normalizers, pre_tokenizers, trainers
from tokenizers.models import BPE, Unigram, WordLevel
from transformers import PreTrainedTokenizerFast

CORPUS = [
    "the quick brown fox jumps over the lazy dog",
    "<p> the dog </p> <p> the fox </p>",
    "a list: <li> one </li> <li> two </li> and then the end",
    "the the the quick quick dog dog fox fox over over",
    "日本語 の テキスト と the dog",
    "numbers 12345 and 67890, then 12345 again",
    "wide  gaps  between  the  words  and   wider   ones",
] * 8

# Texts a row map sees: rejected ones, runs of spaces, markup that crosses a space, scripts off the vocabulary, the
# tokenizers' own special and delimiter characters, and rows past any small max_length.
EDGE_TEXTS = [
    "",
    None,
    " ",
    "   ",
    "a",
    " the",
    "the ",
    "the  quick   brown    fox",
    "\n\n\n",
    "tab\there\n new  line \n",
    "<eos>",
    "the <eos> dog<pad>",
    "<p> </p>",
    "> </",
    ">  </p> </",
    "日本語のテキスト です。 スペース",
    "emoji 🚀🔥 ok",
    "\x00\x01 ctrl",
    "the▁dog ▁ fox",
    "▁",
    "the quick brown fox " * 40,
    "x" * 300,
]

_SPECIALS = ["<pad>", "<eos>", "<unk>"]


def _wrap(backend: Tokenizer) -> PreTrainedTokenizerFast:
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")


def _trained_bpe(pre_tokenizer) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """The vocabulary and merges BPE learns from :data:`CORPUS` with spaces as ``▁``, words cut by ``pre_tokenizer``."""
    backend = Tokenizer(BPE(unk_token="<unk>"))
    backend.normalizer = normalizers.Replace(" ", "▁")
    backend.pre_tokenizer = pre_tokenizer
    backend.train_from_iterator(CORPUS, trainers.BpeTrainer(vocab_size=400, special_tokens=_SPECIALS))
    model = json.loads(backend.to_str())["model"]
    return model["vocab"], [tuple(merge) for merge in model["merges"]]


def build_whole_text_bpe(
    *, merges_across_spaces: bool, prepend: str | None = None, **model_kwargs
) -> PreTrainedTokenizerFast:
    """A BPE tokenizer handing its model whole texts. ``merges_across_spaces`` trains it that way too, so its
    vocabulary holds tokens with a character before a ``▁``; otherwise only ``>▁</`` does, added by hand. ``prepend``
    gives it a SentencePiece conversion's form: ``"normalizer"`` puts a ``▁`` before every text, any other value is
    the prepend scheme of a ``Metaspace`` pre-tokenizer that does not split."""
    if merges_across_spaces:
        vocab, merges = _trained_bpe(None)
    else:
        vocab, merges = _trained_bpe(pre_tokenizers.Split(Regex("▁+[^▁]*"), "isolated"))
        for left, right in (("▁", "<"), ("▁<", "/"), (">", "▁</")):
            vocab.setdefault(left + right, len(vocab))
            merges.append((left, right))
    backend = Tokenizer(BPE(vocab, merges, unk_token="<unk>", **model_kwargs))
    if prepend == "normalizer":
        backend.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    elif prepend is not None:
        backend.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme=prepend, split=False)
    else:
        backend.normalizer = normalizers.Replace(" ", "▁")
        backend.pre_tokenizer = pre_tokenizers.Split(" ", "merged_with_previous")
    backend.add_special_tokens([AddedToken(token, normalized=False, special=True) for token in _SPECIALS])
    return _wrap(backend)


def build_word_level_tokenizer() -> PreTrainedTokenizerFast:
    words = sorted({word for text in CORPUS for word in text.split()})
    backend = Tokenizer(WordLevel({token: i for i, token in enumerate(_SPECIALS + words)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.add_special_tokens([AddedToken(token, normalized=False, special=True) for token in _SPECIALS])
    return _wrap(backend)


def build_unigram_tokenizer() -> PreTrainedTokenizerFast:
    """A Unigram tokenizer over the same corpus, whose scores are floats."""
    backend = Tokenizer(Unigram())
    backend.pre_tokenizer = pre_tokenizers.Metaspace()
    backend.train_from_iterator(
        CORPUS, trainers.UnigramTrainer(vocab_size=120, special_tokens=_SPECIALS, unk_token="<unk>")
    )
    return _wrap(backend)
