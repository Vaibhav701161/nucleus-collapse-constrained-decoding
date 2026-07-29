import json
from collections import defaultdict

import torch


def expand_bitmask(bitmask: torch.Tensor, vocab_size: int) -> torch.Tensor:
    words = bitmask.reshape(-1).to(torch.int64)
    token_ids = torch.arange(vocab_size, dtype=torch.int64)
    values = words[token_ids // 32]
    return ((values >> (token_ids % 32)) & 1) == 1


class XGrammarMasker:
    def __init__(
        self,
        tokenizer,
        vocab_size: int,
        schema: dict,
        *,
        any_whitespace: bool = True,
    ):
        import xgrammar as xgr

        self.xgr = xgr
        self.vocab_size = vocab_size
        self.tokenizer_info = xgr.TokenizerInfo.from_huggingface(
            tokenizer,
            vocab_size=vocab_size,
        )
        compiler = xgr.GrammarCompiler(self.tokenizer_info)
        self.compiled = compiler.compile_json_schema(
            schema,
            any_whitespace=any_whitespace,
            separators=(",", ":") if not any_whitespace else None,
            strict_mode=True,
        )
        self.matcher = xgr.GrammarMatcher(self.compiled)
        self.bitmask = xgr.allocate_token_bitmask(1, vocab_size)

    def allowed_mask(self) -> torch.Tensor:
        self.matcher.fill_next_token_bitmask(self.bitmask)
        return expand_bitmask(self.bitmask[0], self.vocab_size)

    def packed_mask(self) -> torch.Tensor:
        return self.bitmask[0].clone()

    def accept(self, token_id: int) -> None:
        if not self.matcher.accept_token(token_id):
            raise ValueError(f"xgrammar rejected sampled token {token_id}")

    def reset(self) -> None:
        self.matcher.reset()

    def is_finished(self) -> bool:
        return self.matcher.is_terminated()

    def fork(self):
        other = object.__new__(XGrammarMasker)
        other.xgr = self.xgr
        other.vocab_size = self.vocab_size
        other.tokenizer_info = self.tokenizer_info
        other.compiled = self.compiled
        other.matcher = self.xgr.GrammarMatcher(self.compiled)
        other.bitmask = self.xgr.allocate_token_bitmask(1, self.vocab_size)
        return other


class OutlinesMasker:
    def __init__(self, tokenizer, vocab_size: int, schema: dict):
        from outlines_core import Guide, Index, Vocabulary
        from outlines_core.json_schema import build_regex_from_schema

        grouped = defaultdict(list)
        for token, token_id in tokenizer.get_vocab().items():
            text = tokenizer.convert_tokens_to_string([token])
            # TODO: replace this heuristic with tokenizer decoder metadata.
            if token.startswith("\u2581") or token == "<0x20>":
                text = " " + text
            grouped[text].append(token_id)

        eos_text = tokenizer.convert_tokens_to_string([tokenizer.eos_token])
        grouped.pop(eos_text, None)
        vocabulary = Vocabulary(tokenizer.eos_token_id, dict(grouped))
        regex = build_regex_from_schema(
            json.dumps(schema),
            whitespace_pattern=r"[ \n\t]*",
        )
        self.guide = Guide(Index(regex, vocabulary))
        self.vocab_size = vocab_size

    def allowed_mask(self) -> torch.Tensor:
        allowed = torch.zeros(self.vocab_size, dtype=torch.bool)
        token_ids = self.guide.get_tokens()
        allowed[torch.tensor(token_ids, dtype=torch.long)] = True
        return allowed

    def accept(self, token_id: int) -> None:
        if not self.guide.accepts_tokens([token_id]):
            raise ValueError(f"outlines rejected sampled token {token_id}")
        self.guide.advance(token_id, return_tokens=False)

    def reset(self) -> None:
        self.guide.reset()

    def is_finished(self) -> bool:
        return self.guide.is_finished()


class TinyIntegerRecognizer:
    """Hand-written recognizer for the exact string {"a":<integer>}."""

    def __init__(self, tokenizer_info, tokenizer_vocab_size: int):
        self.decoded_vocab = tokenizer_info.decoded_vocab
        self.stop_token_ids = set(tokenizer_info.stop_token_ids)
        self.special_token_ids = set(tokenizer_info.special_token_ids)
        self.tokenizer_vocab_size = tokenizer_vocab_size
        self.vocab_size = tokenizer_info.vocab_size
        self.state = 0

    @staticmethod
    def _step(state: int, byte: int) -> int | None:
        if state == 0:
            return 1 if byte == ord("{") else None
        if state == 1:
            return 2 if byte == ord('"') else None
        if state == 2:
            return 3 if byte == ord("a") else None
        if state == 3:
            return 4 if byte == ord('"') else None
        if state == 4:
            return 5 if byte == ord(":") else None
        if state == 5:
            if byte == ord("-"):
                return 6
            if byte == ord("0"):
                return 7
            if ord("1") <= byte <= ord("9"):
                return 8
            return None
        if state == 6:
            if byte == ord("0"):
                return 7
            if ord("1") <= byte <= ord("9"):
                return 8
            return None
        if state == 7:
            return 9 if byte == ord("}") else None
        if state == 8:
            if ord("0") <= byte <= ord("9"):
                return 8
            return 9 if byte == ord("}") else None
        return None

    def _walk(self, state: int, token_id: int) -> int | None:
        if token_id in self.stop_token_ids:
            return state if state == 9 else None
        if (
            token_id >= self.tokenizer_vocab_size
            or token_id in self.special_token_ids
            or not self.decoded_vocab[token_id]
        ):
            return None

        current = state
        for byte in self.decoded_vocab[token_id]:
            current = self._step(current, byte)
            if current is None:
                return None
        return current

    def allowed_mask(self) -> torch.Tensor:
        mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        for token_id in range(self.vocab_size):
            mask[token_id] = self._walk(self.state, token_id) is not None
        return mask

    def accept(self, token_id: int) -> None:
        next_state = self._walk(self.state, token_id)
        if next_state is None:
            raise ValueError(f"hand recognizer rejected token {token_id}")
        self.state = next_state

    def is_finished(self) -> bool:
        return self.state == 9


def verify_tiny_integer_mask(tokenizer, vocab_size: int) -> list[dict]:
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    xgrammar = XGrammarMasker(
        tokenizer,
        vocab_size,
        schema,
        any_whitespace=False,
    )
    hand = TinyIntegerRecognizer(xgrammar.tokenizer_info, len(tokenizer))
    token_ids = _grammar_token_ids(
        tokenizer,
        xgrammar.tokenizer_info,
        '{"a":12}',
    )
    checks = []

    for step in range(len(token_ids) + 1):
        actual = xgrammar.allowed_mask()
        expected = hand.allowed_mask()
        mismatch = torch.nonzero(actual != expected).flatten().tolist()
        checks.append(
            {
                "step": step,
                "prefix": tokenizer.decode(token_ids[:step]),
                "mismatch_count": len(mismatch),
                "first_mismatch_ids": mismatch[:20],
            }
        )
        if step < len(token_ids):
            token_id = token_ids[step]
            xgrammar.accept(token_id)
            hand.accept(token_id)

    return checks


def compare_tiny_schema_backends(tokenizer, vocab_size: int) -> list[dict]:
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    xgrammar = XGrammarMasker(tokenizer, vocab_size, schema)
    outlines = OutlinesMasker(tokenizer, vocab_size, schema)
    token_ids = _grammar_token_ids(
        tokenizer,
        xgrammar.tokenizer_info,
        '{"a":12}',
    )
    checks = []

    for step in range(len(token_ids) + 1):
        left = xgrammar.allowed_mask()
        right = outlines.allowed_mask()
        mismatch = torch.nonzero(left != right).flatten().tolist()
        checks.append(
            {
                "step": step,
                "prefix": tokenizer.decode(token_ids[:step]),
                "mismatch_count": len(mismatch),
                "first_mismatch_ids": mismatch[:20],
            }
        )
        if step < len(token_ids):
            token_id = token_ids[step]
            xgrammar.accept(token_id)
            outlines.accept(token_id)

    return checks


def _grammar_token_ids(tokenizer, tokenizer_info, text: str) -> list[int]:
    target = text.encode()
    direct = tokenizer.encode(text, add_special_tokens=False)
    if b"".join(tokenizer_info.decoded_vocab[i] for i in direct) == target:
        return direct

    for marker in ["x", "\n", "0"]:
        ids = tokenizer.encode(marker + text, add_special_tokens=False)
        for start in range(1, len(ids)):
            decoded = b"".join(tokenizer_info.decoded_vocab[i] for i in ids[start:])
            if decoded == target:
                return ids[start:]
    raise ValueError("could not find a tokenization with the requested grammar bytes")
