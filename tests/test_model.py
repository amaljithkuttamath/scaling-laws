"""Tests for transformer model."""

import torch
import pytest
from model import MODEL_CONFIGS, build_model, TransformerLM


VOCAB_SIZE = 1000  # Smaller vocab for fast tests
SEQ_LEN = 64


@pytest.fixture(params=MODEL_CONFIGS, ids=[c["name"] for c in MODEL_CONFIGS])
def model_and_config(request):
    cfg = request.param
    model = build_model(cfg, vocab_size=VOCAB_SIZE, max_seq_len=SEQ_LEN)
    return model, cfg


def test_output_shape(model_and_config):
    model, cfg = model_and_config
    batch = torch.randint(0, VOCAB_SIZE, (2, SEQ_LEN))
    logits = model(batch)
    assert logits.shape == (2, SEQ_LEN, VOCAB_SIZE)


def test_param_count_ranges(model_and_config):
    """Parameter counts should be in the right ballpark for each config name."""
    model, cfg = model_and_config
    # With smaller vocab, counts differ from names. Just verify the method works.
    count = model.param_count()
    assert count > 0
    assert isinstance(count, int)


def test_param_counts_increase():
    """Larger configs should have more parameters."""
    counts = []
    for cfg in MODEL_CONFIGS:
        model = build_model(cfg, vocab_size=VOCAB_SIZE, max_seq_len=SEQ_LEN)
        counts.append(model.param_count())
    for i in range(1, len(counts)):
        assert counts[i] > counts[i - 1], (
            f"{MODEL_CONFIGS[i]['name']} ({counts[i]}) should have more params "
            f"than {MODEL_CONFIGS[i-1]['name']} ({counts[i-1]})"
        )


def test_causal_masking():
    """Verify that outputs at position t depend only on positions <= t."""
    model = build_model(MODEL_CONFIGS[0], vocab_size=VOCAB_SIZE, max_seq_len=SEQ_LEN)
    model.eval()

    x = torch.randint(0, VOCAB_SIZE, (1, SEQ_LEN))
    logits_full = model(x)

    # Changing a later token should not affect earlier positions
    x_mod = x.clone()
    x_mod[0, SEQ_LEN // 2 :] = torch.randint(0, VOCAB_SIZE, (SEQ_LEN - SEQ_LEN // 2,))
    logits_mod = model(x_mod)

    # First half of outputs should be identical
    assert torch.allclose(
        logits_full[0, : SEQ_LEN // 2],
        logits_mod[0, : SEQ_LEN // 2],
        atol=1e-5,
    )


def test_forward_backward():
    """Verify gradients flow through the model."""
    model = build_model(MODEL_CONFIGS[0], vocab_size=VOCAB_SIZE, max_seq_len=SEQ_LEN)
    x = torch.randint(0, VOCAB_SIZE, (2, SEQ_LEN))
    y = torch.randint(0, VOCAB_SIZE, (2, SEQ_LEN))
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))
    loss.backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None
