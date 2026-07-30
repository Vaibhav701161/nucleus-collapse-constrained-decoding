from types import SimpleNamespace

import torch

from src.instrument import _prompt_text, generate_output, generate_output_batch


class ToyTokenizer:
    chat_template = None
    eos_token_id = 3

    def __call__(self, text, return_tensors):
        return {
            "input_ids": torch.tensor([[0, 1]]),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
        }

    def decode(self, token_ids, skip_special_tokens):
        return " ".join(
            str(token_id)
            for token_id in token_ids
            if not skip_special_tokens or token_id != self.eos_token_id
        )


def test_prompt_can_withhold_the_schema():
    tokenizer = ToyTokenizer()
    schema = {"type": "object", "required": ["label"]}

    visible = _prompt_text(tokenizer, "Return a record.", schema)
    withheld = _prompt_text(
        tokenizer,
        "Return a record.",
        schema,
        include_schema=False,
    )

    assert '"required": [' in visible
    assert "Return only JSON matching this schema:" in visible
    assert withheld.endswith("\n\nReturn a record.\n")
    assert "required" not in withheld


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, input_ids, attention_mask, past_key_values, use_cache):
        batch, length = input_ids.shape
        logits = torch.tensor([2.0, 1.2, 0.4, -2.0], device=input_ids.device)
        logits = logits.repeat(batch, length, 1)
        return SimpleNamespace(logits=logits, past_key_values=None)


def test_batch_and_sequential_sampling_use_the_same_seed_stream():
    model = ToyModel()
    tokenizer = ToyTokenizer()
    schema = {"type": "object"}
    seeds = [4, 11, 29]

    sequential = [
        generate_output(
            model,
            tokenizer,
            "prompt",
            schema,
            temperature=0.7,
            top_p=0.9,
            max_new_tokens=6,
            seed=seed,
        )
        for seed in seeds
    ]
    batched = generate_output_batch(
        model,
        tokenizer,
        "prompt",
        schema,
        temperature=0.7,
        top_p=0.9,
        max_new_tokens=6,
        seeds=seeds,
    )

    assert batched == sequential
