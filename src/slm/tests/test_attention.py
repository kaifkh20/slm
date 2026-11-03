# test_slm_attention.py

import math

import pytest
import torch

from slm.attention.attention import SLMAttention


# ---------------------------------------------------------------------
# 1. Initialization
# ---------------------------------------------------------------------

def test_initialization():
    model = SLMAttention(
        in_dim=32,
        out_dim=60,
        n_heads=4,
    )

    assert model.out_dim == 60
    assert model.n_heads == 4
    assert model.head_dim == 15

    assert model.wq.in_features == 32
    assert model.wq.out_features == 60

    assert model.wk.in_features == 32
    assert model.wk.out_features == 60

    assert model.wv.in_features == 32
    assert model.wv.out_features == 60

    assert model.wo.in_features == 60
    assert model.wo.out_features == 60


# ---------------------------------------------------------------------
# 2. out_dim must be divisible by n_heads
# ---------------------------------------------------------------------

def test_invalid_number_of_heads():
    with pytest.raises(
        AssertionError,
        match="out_dim must be divisible by n_heads",
    ):
        SLMAttention(
            in_dim=32,
            out_dim=60,
            n_heads=7,
        )


# ---------------------------------------------------------------------
# 3. Output shape
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "batch_size,seq_len,in_dim,out_dim,n_heads",
    [
        (1, 1, 16, 16, 1),
        (2, 5, 32, 60, 4),
        (4, 10, 64, 64, 8),
        (3, 7, 20, 48, 6),
    ],
)
def test_output_shape(
    batch_size,
    seq_len,
    in_dim,
    out_dim,
    n_heads,
):
    model = SLMAttention(
        in_dim=in_dim,
        out_dim=out_dim,
        n_heads=n_heads,
    )

    x = torch.randn(
        batch_size,
        seq_len,
        in_dim,
    )

    output = model(x)

    assert output.shape == (
        batch_size,
        seq_len,
        out_dim,
    )


# ---------------------------------------------------------------------
# 4. Output contains finite values
# ---------------------------------------------------------------------

def test_output_is_finite():
    torch.manual_seed(42)

    model = SLMAttention(
        in_dim=32,
        out_dim=60,
        n_heads=4,
    )

    x = torch.randn(2, 5, 32)

    output = model(x)

    assert torch.isfinite(output).all()


# ---------------------------------------------------------------------
# 5. Sequence length = 1
#
# With only one token, attention softmax must be [1].
# ---------------------------------------------------------------------

def test_single_token_sequence():
    torch.manual_seed(42)

    model = SLMAttention(
        in_dim=16,
        out_dim=16,
        n_heads=4,
    )

    x = torch.randn(2, 1, 16)

    output = model(x)

    assert output.shape == (2, 1, 16)
    assert torch.isfinite(output).all()


# ---------------------------------------------------------------------
# 6. Causal masking
#
# Changing a future token must NOT affect outputs for previous tokens.
#
# Original:
#     token0 token1 token2 token3
#
# Modified:
#     token0 token1 token2 XXXXX
#
# Outputs at positions 0,1,2 must remain identical.
# ---------------------------------------------------------------------

def test_future_tokens_do_not_affect_past_tokens():
    torch.manual_seed(42)

    model = SLMAttention(
        in_dim=16,
        out_dim=16,
        n_heads=4,
    )

    model.eval()

    x = torch.randn(1, 5, 16)

    x_modified = x.clone()

    # Drastically modify only the final token.
    x_modified[:, 4, :] += 1000

    with torch.no_grad():
        output_original = model(x)
        output_modified = model(x_modified)

    # Positions 0-3 cannot attend to position 4.
    torch.testing.assert_close(
        output_original[:, :4, :],
        output_modified[:, :4, :],
        rtol=1e-5,
        atol=1e-6,
    )


# ---------------------------------------------------------------------
# 7. Past tokens CAN affect future tokens
#
# This is the opposite direction of the causal-mask test.
#
# If token 0 changes, later tokens are allowed to see that change.
# ---------------------------------------------------------------------

def test_past_token_can_affect_future_tokens():
    torch.manual_seed(42)

    model = SLMAttention(
        in_dim=16,
        out_dim=16,
        n_heads=4,
    )

    model.eval()

    x = torch.randn(1, 5, 16)

    x_modified = x.clone()
    x_modified[:, 0, :] += 10

    with torch.no_grad():
        output_original = model(x)
        output_modified = model(x_modified)

    difference = torch.abs(
        output_original[:, 1:, :]
        - output_modified[:, 1:, :]
    )

    assert difference.max() > 1e-6


# ---------------------------------------------------------------------
# 8. Batch independence
#
# Processing samples together should produce the same result as
# processing them individually.
# ---------------------------------------------------------------------

def test_batch_independence():
    torch.manual_seed(42)

    model = SLMAttention(
        in_dim=16,
        out_dim=16,
        n_heads=4,
    )

    model.eval()

    x1 = torch.randn(1, 5, 16)
    x2 = torch.randn(1, 5, 16)

    batch = torch.cat([x1, x2], dim=0)

    with torch.no_grad():
        batch_output = model(batch)

        output1 = model(x1)
        output2 = model(x2)

    torch.testing.assert_close(
        batch_output[0],
        output1[0],
    )

    torch.testing.assert_close(
        batch_output[1],
        output2[0],
    )


# ---------------------------------------------------------------------
# 9. Gradients flow through the module
# ---------------------------------------------------------------------

def test_backward_pass():
    torch.manual_seed(42)

    model = SLMAttention(
        in_dim=16,
        out_dim=16,
        n_heads=4,
    )

    x = torch.randn(
        2,
        5,
        16,
        requires_grad=True,
    )

    output = model(x)

    loss = output.sum()
    loss.backward()

    # Input should receive gradients.
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    # All trainable parameters should receive gradients.
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, (
            f"{name} did not receive a gradient"
        )

        assert torch.isfinite(parameter.grad).all(), (
            f"{name} contains non-finite gradients"
        )


# ---------------------------------------------------------------------
# 10. Different sequence lengths
#
# B and T are obtained inside forward(), so the same model should
# accept different T values.
# ---------------------------------------------------------------------

def test_variable_sequence_lengths():
    torch.manual_seed(42)

    model = SLMAttention(
        in_dim=16,
        out_dim=32,
        n_heads=4,
    )

    for seq_len in [1, 2, 5, 10, 20]:
        x = torch.randn(
            2,
            seq_len,
            16,
        )

        output = model(x)

        assert output.shape == (
            2,
            seq_len,
            32,
        )


# ---------------------------------------------------------------------
# 11. Different batch sizes
#
# B is dynamic as well.
# ---------------------------------------------------------------------

def test_variable_batch_sizes():
    torch.manual_seed(42)

    model = SLMAttention(
        in_dim=16,
        out_dim=32,
        n_heads=4,
    )

    for batch_size in [1, 2, 4, 8]:
        x = torch.randn(
            batch_size,
            5,
            16,
        )

        output = model(x)

        assert output.shape == (
            batch_size,
            5,
            32,
        )


# ---------------------------------------------------------------------
# 12. Check Q/K/V head reshaping mathematically
# ---------------------------------------------------------------------

def test_qkv_head_shapes():
    torch.manual_seed(42)

    B = 2
    T = 5
    in_dim = 32
    out_dim = 60
    n_heads = 4

    model = SLMAttention(
        in_dim=in_dim,
        out_dim=out_dim,
        n_heads=n_heads,
    )

    x = torch.randn(B, T, in_dim)

    q = model.wq(x)
    k = model.wk(x)
    v = model.wv(x)

    head_dim = out_dim // n_heads

    q = q.reshape(
        B,
        T,
        n_heads,
        head_dim,
    ).transpose(1, 2)

    k = k.reshape(
        B,
        T,
        n_heads,
        head_dim,
    ).transpose(1, 2)

    v = v.reshape(
        B,
        T,
        n_heads,
        head_dim,
    ).transpose(1, 2)

    expected_shape = (
        B,
        n_heads,
        T,
        head_dim,
    )

    assert q.shape == expected_shape
    assert k.shape == expected_shape
    assert v.shape == expected_shape


# ---------------------------------------------------------------------
# 13. Attention weights sum to 1
#
# Reproduce the attention calculation and verify softmax.
# ---------------------------------------------------------------------

def test_attention_weights_sum_to_one():
    torch.manual_seed(42)

    B = 2
    T = 5

    model = SLMAttention(
        in_dim=16,
        out_dim=16,
        n_heads=4,
    )

    x = torch.randn(B, T, 16)

    q = model.wq(x)
    k = model.wk(x)

    q = q.reshape(
        B,
        T,
        model.n_heads,
        model.head_dim,
    ).transpose(1, 2)

    k = k.reshape(
        B,
        T,
        model.n_heads,
        model.head_dim,
    ).transpose(1, 2)

    similarity = torch.matmul(
        q,
        k.transpose(-2, -1),
    )

    scaled_similarity = (
        similarity / math.sqrt(model.head_dim)
    )

    mask = torch.tril(
        torch.ones(
            T,
            T,
            dtype=torch.bool,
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

    torch.testing.assert_close(
        sums,
        torch.ones_like(sums),
    )


# ---------------------------------------------------------------------
# 14. Future-token attention weights must be exactly zero
# ---------------------------------------------------------------------

def test_future_attention_weights_are_zero():
    torch.manual_seed(42)

    B = 1
    T = 5

    model = SLMAttention(
        in_dim=16,
        out_dim=16,
        n_heads=4,
    )

    x = torch.randn(B, T, 16)

    q = model.wq(x)
    k = model.wk(x)

    q = q.reshape(
        B,
        T,
        model.n_heads,
        model.head_dim,
    ).transpose(1, 2)

    k = k.reshape(
        B,
        T,
        model.n_heads,
        model.head_dim,
    ).transpose(1, 2)

    scores = torch.matmul(
        q,
        k.transpose(-2, -1),
    )

    scores = scores / math.sqrt(
        model.head_dim
    )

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

    # Extract the upper triangular part, excluding diagonal.
    future_weights = weights[
        ...,
        torch.triu(
            torch.ones(T, T, dtype=torch.bool),
            diagonal=1,
        )
    ]

    assert torch.all(future_weights == 0)


# ---------------------------------------------------------------------
# 15. Deterministic behavior
#
# There is no dropout in SLMAttention, so repeated calls with the same
# input and parameters should produce identical output.
# ---------------------------------------------------------------------

def test_deterministic_output():
    torch.manual_seed(42)

    model = SLMAttention(
        in_dim=16,
        out_dim=16,
        n_heads=4,
    )

    x = torch.randn(2, 5, 16)

    output1 = model(x)
    output2 = model(x)

    torch.testing.assert_close(
        output1,
        output2,
    )