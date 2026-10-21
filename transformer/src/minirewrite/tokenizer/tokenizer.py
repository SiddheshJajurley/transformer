"""A byte-level BPE tokenizer shared by the encoder (source) and the decoder (target).

Sequence formats (docs/DESIGN_DECISIONS.md, D-014):
    source: <task:T> <tone:N> <style:S> source tokens... <eos>
    target: <bos> target tokens... <eos>

Byte-level BPE starts from all 256 byte values, so any text, including emoji and scripts never
seen in training, can be encoded without an unknown token.
"""

from collections.abc import Iterable
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from minirewrite.data.schema import ALLOWED_STYLES, ALLOWED_TASKS, ALLOWED_TONES

PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"
TOKENIZER_FILE = "tokenizer.json"


def control_token(kind: str, label: str) -> str:
    return f"<{kind}:{label}>"


# Order fixes the token IDs: pad=0, bos=1, eos=2, then the control tokens.
CONTROL_TOKENS = tuple(
    control_token(kind, label)
    for kind, labels in (
        ("task", ALLOWED_TASKS),
        ("tone", ALLOWED_TONES),
        ("style", ALLOWED_STYLES),
    )
    for label in sorted(labels)
)
SPECIAL_TOKENS = (PAD, BOS, EOS, *CONTROL_TOKENS)
_NUM_CONTROLS = 3  # one task, one tone, one style token per source


class RewriteTokenizer:
    """Wraps a Hugging Face `Tokenizer` and adds the source/target formats above."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        missing = [token for token in SPECIAL_TOKENS if tokenizer.token_to_id(token) is None]
        if missing:
            raise ValueError(
                f"tokenizer lacks special tokens {missing}; it was probably trained with "
                "different label sets, so retrain it"
            )
        for expected_id, token in enumerate((PAD, BOS, EOS)):
            if tokenizer.token_to_id(token) != expected_id:
                raise ValueError(f"{token} must have id {expected_id}")
        # Treat "<eos>" typed by a user as plain text. Without this, the literal string would
        # become the real end-of-sequence token and cut the sequence short.
        tokenizer.encode_special_tokens = True
        self._tokenizer = tokenizer
        self.pad_id, self.bos_id, self.eos_id = 0, 1, 2

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int) -> "RewriteTokenizer":
        """Learn BPE merges from `texts`. Use training-split text only, never validation/test."""
        if vocab_size <= len(SPECIAL_TOKENS) + 256:
            raise ValueError(
                f"vocab_size must exceed {len(SPECIAL_TOKENS) + 256} (specials + bytes)"
            )
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes: no unknowns
            show_progress=False,
        )
        tokenizer.train_from_iterator(texts, trainer)
        return cls(tokenizer)

    @classmethod
    def load(cls, directory: str | Path) -> "RewriteTokenizer":
        path = Path(directory) / TOKENIZER_FILE
        if not path.is_file():
            raise FileNotFoundError(f"no tokenizer at {path}; run scripts/train_tokenizer.py")
        return cls(Tokenizer.from_file(str(path)))

    def save(self, directory: str | Path) -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(path / TOKENIZER_FILE))
        return path / TOKENIZER_FILE

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    def encode_text(self, text: str) -> list[int]:
        return self._tokenizer.encode(text).ids

    def encode_source(
        self, source: str, task: str, tone: str, style: str, max_length: int
    ) -> list[int]:
        """Control tokens, then the text, then <eos>. Long text is cut; controls and <eos> stay."""
        if max_length < _NUM_CONTROLS + 2:
            raise ValueError(f"max_length must be at least {_NUM_CONTROLS + 2}")
        controls = [
            self._special_id(control_token("task", task)),
            self._special_id(control_token("tone", tone)),
            self._special_id(control_token("style", style)),
        ]
        text_ids = self.encode_text(source)[: max_length - _NUM_CONTROLS - 1]
        return [*controls, *text_ids, self.eos_id]

    def encode_target(self, target: str, max_length: int) -> list[int]:
        """<bos>, the text, then <eos>. Long text is cut; <bos> and <eos> stay."""
        if max_length < 3:
            raise ValueError("max_length must be at least 3")
        return [self.bos_id, *self.encode_text(target)[: max_length - 2], self.eos_id]

    def decode(self, ids: Iterable[int]) -> str:
        """Decode up to the first <eos>, dropping <bos>, <pad>, and control tokens."""
        kept: list[int] = []
        for token_id in ids:
            if token_id == self.eos_id:
                break
            kept.append(token_id)
        return self._tokenizer.decode(kept, skip_special_tokens=True)

    def _special_id(self, token: str) -> int:
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"unknown control token {token}")
        return token_id
