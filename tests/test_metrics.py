import math

import pytest
import torch

from src.metrics import (
    AllMaskedError,
    entropy,
    nucleus_size,
    step_grid,
    temperature_distribution,
)


def test_nucleus_uses_smallest_prefix():
    probs = torch.tensor([0.50, 0.30, 0.20])
    assert nucleus_size(probs, 0.50) == 1
    assert nucleus_size(probs, 0.80) == 2
    assert nucleus_size(probs, 0.81) == 3


def test_nucleus_handles_ties_and_p_one():
    probs = torch.full((4,), 0.25)
    assert nucleus_size(probs, 0.50) == 2
    assert nucleus_size(probs, 1.0, support_size=4) == 4


def test_entropy_matches_two_equal_outcomes():
    value = entropy(torch.tensor([0.5, 0.5, 0.0]))
    assert value == pytest.approx(math.log(2), abs=1e-7)


def test_single_allowed_token_is_forced():
    logits = torch.tensor([1.2, -0.4, 3.0])
    allowed = torch.tensor([False, True, False])
    rows = step_grid(logits, allowed, [0.7], [0.9])
    assert rows[0]["forced"] is True
    assert rows[0]["collapse"] is True
    assert rows[0]["retention"] == 1.0
    assert rows[0]["H_cons"] == 0.0


def test_all_masked_is_an_error():
    logits = torch.tensor([0.0, 1.0])
    with pytest.raises(AllMaskedError):
        temperature_distribution(logits, 1.0, torch.zeros(2, dtype=torch.bool))
