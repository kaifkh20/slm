# test_attention.py

import math

import pytest
import torch
import torch.nn as nn

from slm.attention.attention import SLMAttention


@pytest.fixture
def attention():
    """
    Standard SLMAttention instance reused by multiple tests.
    """
    torch.manual_seed(42)
    return SLMAttention(in_dim=10, out_dim=15)


# ============================================================
# 1. Output shape
# ============================================================

def test_output_shape(attention):
    """
    Input:
        (B, T, in_dim) = (2, 5, 10)

    Expected output:
        (B, T, out_dim) = (2, 5, 15)
    """
    x = torch.randn(2, 5, 10)

    output = attention(x)

    assert output.shape == (2, 5, 15)


# ============================================================
# 2. Q, K, V projection shapes
# ============================================================

def test_qkv_projection_shapes(attention):
    x = torch.randn(2, 5, 10)

    q = attention.wq(x)
    k = attention.wk(x)
    v = attention.wv(x)

    assert q.shape == (2, 5, 15)
    assert k.shape == (2, 5, 15)
    assert v.shape == (2, 5, 15)


# ============================================================
# 3. Test arbitrary batch / sequence sizes
# ============================================================

@pytest.mark.parametrize(
    "batch_size, seq_len",
    [
        (1, 1),
        (1, 5),
        (2, 5),
        (4, 3),
        (8, 10),
    ],
)
def test_different_batch_and_sequence_sizes(
    batch_size,
    seq_len,
):
    model = SLMAttention(in_dim=10, out_dim=15)

    x = torch.randn(batch_size, seq_len, 10)

    output = model(x)

    assert output.shape == (
        batch_size,
        seq_len,
        15,
    )


# ============================================================
# 4. Single-token attention
# ============================================================

def test_single_token_attention():
    """
    With only one token, that token can attend only to itself.

    Therefore:

        attention_weights = [1]

    and output should equal the projected Value vector.
    """
    model = SLMAttention(in_dim=10, out_dim=15)

    x = torch.randn(2, 1, 10)

    output = model(x)
    expected = model.wv(x)

    assert torch.allclose(
        output,
        expected,
        atol=1e-6,
    )


# ============================================================
# 5. First token cannot see future tokens
# ============================================================

def test_first_token_only_attends_to_itself():
    """
    Under causal attention, token 0 can only attend to token 0.

    Therefore its output must exactly equal V[0].
    """
    model = SLMAttention(in_dim=10, out_dim=15)

    x = torch.randn(2, 5, 10)

    output = model(x)
    v = model.wv(x)

    assert torch.allclose(
        output[:, 0, :],
        v[:, 0, :],
        atol=1e-6,
    )


# ============================================================
# 6. Changing future tokens must NOT affect past outputs
# ============================================================

def test_future_tokens_do_not_affect_past():
    """
    This is the most important causal-mask test.

    Change tokens 3 and 4 dramatically.

    Outputs for tokens 0, 1 and 2 must remain unchanged.
    """
    torch.manual_seed(42)

    model = SLMAttention(in_dim=10, out_dim=15)
    model.eval()

    x1 = torch.randn(1, 5, 10)

    x2 = x1.clone()

    # Completely change future tokens.
    x2[:, 3:, :] = torch.randn_like(
        x2[:, 3:, :]
    ) * 100

    output1 = model(x1)
    output2 = model(x2)

    assert torch.allclose(
        output1[:, :3, :],
        output2[:, :3, :],
        atol=1e-6,
    )


# ============================================================
# 7. Earlier tokens CAN affect later tokens
# ============================================================

def test_past_tokens_can_affect_future():
    """
    Token 4 is allowed to attend to tokens 0...4.

    Therefore changing token 0 should normally change
    token 4's output.
    """
    torch.manual_seed(42)

    model = SLMAttention(in_dim=10, out_dim=15)
    model.eval()

    x1 = torch.randn(1, 5, 10)

    x2 = x1.clone()

    x2[:, 0, :] += 100

    output1 = model(x1)
    output2 = model(x2)

    assert not torch.allclose(
        output1[:, 4, :],
        output2[:, 4, :],
    )


# ============================================================
# 8. Verify attention weights sum to one
# ============================================================

def test_attention_weights_sum_to_one():
    torch.manual_seed(42)

    model = SLMAttention(in_dim=10, out_dim=15)

    x = torch.randn(2, 5, 10)

    q = model.wq(x)
    k = model.wk(x)

    similarity = torch.matmul(
        q,
        k.transpose(-2, -1),
    )

    scaled_similarity = (
        similarity / math.sqrt(model.out_dim)
    )

    T = x.shape[1]

    mask = torch.tril(
        torch.ones(
            T,
            T,
            dtype=torch.bool,
            device=x.device,
        )
    )

    scaled_similarity = scaled_similarity.masked_fill(
        ~mask,
        float("-inf"),
    )

    weights = torch.softmax(
        scaled_similarity,
        dim=-1,
    )

    sums = weights.sum(dim=-1)

    assert torch.allclose(
        sums,
        torch.ones_like(sums),
        atol=1e-6,
    )


# ============================================================
# 9. Future attention weights must be zero
# ============================================================

def test_future_attention_weights_are_zero():
    torch.manual_seed(42)

    model = SLMAttention(in_dim=10, out_dim=15)

    x = torch.randn(2, 5, 10)

    q = model.wq(x)
    k = model.wk(x)

    scores = torch.matmul(
        q,
        k.transpose(-2, -1),
    )

    scores = scores / math.sqrt(model.out_dim)

    T = x.shape[1]

    mask = torch.tril(
        torch.ones(
            T,
            T,
            dtype=torch.bool,
        )
    )

    scores = scores.masked_fill(
        ~mask,
        float("-inf"),
    )

    weights = torch.softmax(
        scores,
        dim=-1,
    )

    # Upper triangular region = future tokens
    future_mask = torch.triu(
        torch.ones(T, T, dtype=torch.bool),
        diagonal=1,
    )

    future_weights = weights[:, future_mask]

    assert torch.all(
        future_weights == 0
    )


# ============================================================
# 10. Compare implementation with manual calculation
# ============================================================

def test_output_matches_manual_attention():
    """
    Reimplement the mathematical formula separately:

        softmax(QK^T / sqrt(d_k) + mask) V

    and verify the result equals SLMAttention.forward().
    """
    torch.manual_seed(42)

    model = SLMAttention(in_dim=10, out_dim=15)

    x = torch.randn(2, 5, 10)

    actual = model(x)

    q = model.wq(x)
    k = model.wk(x)
    v = model.wv(x)

    scores = q @ k.transpose(-2, -1)

    scores = scores / math.sqrt(model.out_dim)

    T = x.shape[1]

    mask = torch.tril(
        torch.ones(
            T,
            T,
            dtype=torch.bool,
            device=x.device,
        )
    )

    scores = scores.masked_fill(
        ~mask,
        float("-inf"),
    )

    weights = torch.softmax(
        scores,
        dim=-1,
    )

    expected = weights @ v

    assert torch.allclose(
        actual,
        expected,
        atol=1e-6,
    )


# ============================================================
# 11. Verify gradients flow
# ============================================================

def test_gradients_flow():
    """
    SLMAttention must remain differentiable for training.
    """
    model = SLMAttention(in_dim=10, out_dim=15)

    x = torch.randn(
        2,
        5,
        10,
        requires_grad=True,
    )

    output = model(x)

    loss = output.sum()
    loss.backward()

    assert x.grad is not None

    assert model.wq.weight.grad is not None
    assert model.wk.weight.grad is not None
    assert model.wv.weight.grad is not None


# ============================================================
# 12. Gradients contain finite values
# ============================================================

def test_gradients_are_finite():
    model = SLMAttention(in_dim=10, out_dim=15)

    x = torch.randn(
        2,
        5,
        10,
        requires_grad=True,
    )

    output = model(x)

    output.mean().backward()

    assert torch.isfinite(x.grad).all()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


# ============================================================
# 13. Output should contain no NaN or infinity
# ============================================================

def test_output_is_finite(attention):
    x = torch.randn(2, 5, 10)

    output = attention(x)

    assert torch.isfinite(output).all()


# ============================================================
# 14. Batch samples should be independent
# ============================================================

def test_batch_samples_are_independent():
    """
    Running samples together as a batch should give the same
    result as running each sample separately.
    """
    torch.manual_seed(42)

    model = SLMAttention(in_dim=10, out_dim=15)
    model.eval()

    x = torch.randn(2, 5, 10)

    batch_output = model(x)

    output_0 = model(x[0:1])
    output_1 = model(x[1:2])

    assert torch.allclose(
        batch_output[0:1],
        output_0,
        atol=1e-6,
    )

    assert torch.allclose(
        batch_output[1:2],
        output_1,
        atol=1e-6,
    )


# ============================================================
# 15. Deterministic forward pass
# ============================================================

def test_forward_is_deterministic(attention):
    """
    There is no dropout in this implementation, so identical
    inputs should produce identical outputs.
    """
    x = torch.randn(2, 5, 10)

    output1 = attention(x)
    output2 = attention(x)

    assert torch.equal(output1, output2)


# ============================================================
# 16. Projection layers have expected dimensions
# ============================================================

def test_projection_layer_dimensions():
    model = SLMAttention(in_dim=10, out_dim=15)

    assert model.wq.in_features == 10
    assert model.wq.out_features == 15

    assert model.wk.in_features == 10
    assert model.wk.out_features == 15

    assert model.wv.in_features == 10
    assert model.wv.out_features == 15


# ============================================================
# 17. Q, K and V must use independent parameters
# ============================================================

def test_qkv_have_independent_parameters():
    model = SLMAttention(in_dim=10, out_dim=15)

    assert model.wq.weight is not model.wk.weight
    assert model.wq.weight is not model.wv.weight
    assert model.wk.weight is not model.wv.weight


# ============================================================
# 18. Default out_dim
# ============================================================

def test_default_out_dim():
    model = SLMAttention(in_dim=10)

    x = torch.randn(2, 5, 10)

    output = model(x)

    assert model.out_dim == 15
    assert output.shape == (2, 5, 15)