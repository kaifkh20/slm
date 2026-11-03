from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from slm.transformer.transformer import SLMTransformer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class ConstantModule(nn.Module):
    """Returns a tensor filled with a fixed value."""

    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full_like(x, self.value)


class ScaleModule(nn.Module):
    """Multiplies its input by a fixed scalar."""

    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class RecordingModule(nn.Module):
    """Records the tensor passed to it and returns it unchanged."""

    def __init__(self):
        super().__init__()
        self.received = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.received = x.detach().clone()
        return x


class LearnableModule(nn.Module):
    """Simple learnable replacement for attention or FFN."""

    def __init__(self, d_model: int):
        super().__init__()
        self.linear = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def d_model():
    return 60


@pytest.fixture
def n_heads():
    return 4


@pytest.fixture
def batch_size():
    return 2


@pytest.fixture
def sequence_length():
    return 10


@pytest.fixture
def model(d_model, n_heads):
    return SLMTransformer(d_model=d_model, n_heads=n_heads)


@pytest.fixture
def input_tensor(batch_size, sequence_length, d_model):
    torch.manual_seed(42)
    return torch.randn(batch_size, sequence_length, d_model)


# ---------------------------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------------------------

def test_transformer_is_nn_module(model):
    assert isinstance(model, nn.Module)


def test_transformer_initializes_required_components(model):
    assert hasattr(model, "attention")
    assert hasattr(model, "ffn")
    assert hasattr(model, "layer_norm1")
    assert hasattr(model, "layer_norm2")

    assert isinstance(model.attention, nn.Module)
    assert isinstance(model.ffn, nn.Module)
    assert isinstance(model.layer_norm1, nn.LayerNorm)
    assert isinstance(model.layer_norm2, nn.LayerNorm)


def test_layer_norm_dimensions(model, d_model):
    assert model.layer_norm1.normalized_shape == (d_model,)
    assert model.layer_norm2.normalized_shape == (d_model,)


def test_layer_norms_are_independent(model):
    assert model.layer_norm1 is not model.layer_norm2

    assert (
        model.layer_norm1.weight.data_ptr()
        != model.layer_norm2.weight.data_ptr()
    )
    assert (
        model.layer_norm1.bias.data_ptr()
        != model.layer_norm2.bias.data_ptr()
    )


def test_default_constructor_values():
    model = SLMTransformer()

    assert model.layer_norm1.normalized_shape == (60,)
    assert model.layer_norm2.normalized_shape == (60,)


@pytest.mark.parametrize(
    "d_model,n_heads",
    [
        (32, 1),
        (32, 2),
        (32, 4),
        (64, 8),
        (128, 8),
    ],
)
def test_valid_model_configurations(d_model, n_heads):
    model = SLMTransformer(d_model=d_model, n_heads=n_heads)

    assert model.layer_norm1.normalized_shape == (d_model,)
    assert model.layer_norm2.normalized_shape == (d_model,)


# ---------------------------------------------------------------------------
# Shape tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "batch_size,sequence_length,d_model,n_heads",
    [
        (1, 1, 16, 1),
        (1, 10, 32, 4),
        (2, 5, 60, 4),
        (4, 32, 64, 8),
        (8, 7, 128, 8),
    ],
)
def test_output_shape_matches_input_shape(
    batch_size,
    sequence_length,
    d_model,
    n_heads,
):
    model = SLMTransformer(d_model=d_model, n_heads=n_heads)
    x = torch.randn(batch_size, sequence_length, d_model)

    output = model(x)

    assert output.shape == x.shape


def test_supports_single_token_sequence(model, d_model):
    x = torch.randn(2, 1, d_model)

    output = model(x)

    assert output.shape == x.shape


def test_supports_single_item_batch(model, d_model):
    x = torch.randn(1, 10, d_model)

    output = model(x)

    assert output.shape == x.shape


# ---------------------------------------------------------------------------
# Exact forward-pass tests
# ---------------------------------------------------------------------------

def test_exact_forward_computation_with_identity_modules(
    model,
    input_tensor,
):
    model.attention = nn.Identity()
    model.ffn = nn.Identity()

    output = model(input_tensor)

    normalized_input = model.layer_norm1(input_tensor)
    first_residual = input_tensor + normalized_input

    normalized_residual = model.layer_norm2(first_residual)
    expected = first_residual + normalized_residual

    assert torch.allclose(output, expected, atol=1e-6, rtol=1e-5)


def test_attention_residual_connection(model, input_tensor):
    model.attention = ConstantModule(value=2.0)
    model.ffn = ConstantModule(value=0.0)

    output = model(input_tensor)

    expected = input_tensor + 2.0

    assert torch.allclose(output, expected, atol=1e-6)


def test_ffn_residual_connection(model, input_tensor):
    model.attention = ConstantModule(value=0.0)
    model.ffn = ConstantModule(value=3.0)

    output = model(input_tensor)

    expected = input_tensor + 3.0

    assert torch.allclose(output, expected, atol=1e-6)


def test_both_residual_connections(model, input_tensor):
    model.attention = ConstantModule(value=2.0)
    model.ffn = ConstantModule(value=3.0)

    output = model(input_tensor)

    expected = input_tensor + 2.0 + 3.0

    assert torch.allclose(output, expected, atol=1e-6)


def test_input_is_not_modified_in_place(model, input_tensor):
    original_input = input_tensor.clone()

    _ = model(input_tensor)

    assert torch.equal(input_tensor, original_input)


# ---------------------------------------------------------------------------
# Pre-normalization order tests
# ---------------------------------------------------------------------------

def test_attention_receives_normalized_input(model, input_tensor):
    attention_recorder = RecordingModule()

    model.attention = attention_recorder
    model.ffn = ConstantModule(value=0.0)

    _ = model(input_tensor)

    expected_attention_input = model.layer_norm1(input_tensor)

    assert attention_recorder.received is not None
    assert torch.allclose(
        attention_recorder.received,
        expected_attention_input,
        atol=1e-6,
    )


def test_ffn_receives_normalized_first_residual(model, input_tensor):
    model.attention = ScaleModule(scale=2.0)

    ffn_recorder = RecordingModule()
    model.ffn = ffn_recorder

    _ = model(input_tensor)

    normalized_input = model.layer_norm1(input_tensor)
    attention_output = normalized_input * 2.0
    first_residual = input_tensor + attention_output
    expected_ffn_input = model.layer_norm2(first_residual)

    assert ffn_recorder.received is not None
    assert torch.allclose(
        ffn_recorder.received,
        expected_ffn_input,
        atol=1e-6,
    )


def test_second_layer_norm_is_applied_after_first_residual(
    model,
    input_tensor,
):
    model.attention = ConstantModule(value=5.0)

    ffn_recorder = RecordingModule()
    model.ffn = ffn_recorder

    _ = model(input_tensor)

    first_residual = input_tensor + 5.0
    expected = model.layer_norm2(first_residual)

    assert torch.allclose(ffn_recorder.received, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# Invocation tests
# ---------------------------------------------------------------------------

def test_attention_and_ffn_are_called_once(model, input_tensor):
    model.attention.forward = MagicMock(
        wraps=model.attention.forward
    )
    model.ffn.forward = MagicMock(
        wraps=model.ffn.forward
    )

    _ = model(input_tensor)

    model.attention.forward.assert_called_once()
    model.ffn.forward.assert_called_once()


def test_layer_norms_are_called_once(model, input_tensor):
    model.layer_norm1.forward = MagicMock(
        wraps=model.layer_norm1.forward
    )
    model.layer_norm2.forward = MagicMock(
        wraps=model.layer_norm2.forward
    )

    _ = model(input_tensor)

    model.layer_norm1.forward.assert_called_once()
    model.layer_norm2.forward.assert_called_once()


# ---------------------------------------------------------------------------
# Output validity tests
# ---------------------------------------------------------------------------

def test_output_contains_only_finite_values(model, input_tensor):
    output = model(input_tensor)

    assert torch.isfinite(output).all()


def test_output_dtype_matches_input_dtype(model, input_tensor):
    output = model(input_tensor)

    assert output.dtype == input_tensor.dtype


def test_zero_input_produces_finite_output(model, d_model):
    x = torch.zeros(2, 10, d_model)

    output = model(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


def test_large_but_finite_input(model, d_model):
    x = torch.full((2, 10, d_model), 1e4)

    output = model(x)

    assert torch.isfinite(output).all()


def test_small_input_values(model, d_model):
    x = torch.full((2, 10, d_model), 1e-8)

    output = model(x)

    assert torch.isfinite(output).all()


# ---------------------------------------------------------------------------
# Determinism tests
# ---------------------------------------------------------------------------

def test_eval_mode_is_deterministic(model, input_tensor):
    model.eval()

    with torch.no_grad():
        output1 = model(input_tensor)
        output2 = model(input_tensor)

    assert torch.allclose(output1, output2, atol=1e-6)


def test_same_seed_produces_same_initialization(d_model, n_heads):
    torch.manual_seed(123)
    model1 = SLMTransformer(d_model=d_model, n_heads=n_heads)

    torch.manual_seed(123)
    model2 = SLMTransformer(d_model=d_model, n_heads=n_heads)

    parameters1 = list(model1.parameters())
    parameters2 = list(model2.parameters())

    assert len(parameters1) == len(parameters2)

    for parameter1, parameter2 in zip(parameters1, parameters2):
        assert torch.equal(parameter1, parameter2)


# ---------------------------------------------------------------------------
# Gradient-flow tests
# ---------------------------------------------------------------------------

def test_gradient_flows_to_input(model, d_model):
    x = torch.randn(
        2,
        10,
        d_model,
        requires_grad=True,
    )

    output = model(x)
    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert torch.isfinite(x.grad).all()


def test_gradient_flows_through_attention(d_model, n_heads):
    model = SLMTransformer(d_model=d_model, n_heads=n_heads)

    # Isolate the SLMTransformer block from the custom attention implementation.
    model.attention = LearnableModule(d_model)
    model.ffn = LearnableModule(d_model)

    x = torch.randn(2, 10, d_model, requires_grad=True)

    loss = model(x).square().mean()
    loss.backward()

    attention_weight = model.attention.linear.weight

    assert attention_weight.grad is not None
    assert torch.isfinite(attention_weight.grad).all()


def test_gradient_flows_through_ffn(d_model, n_heads):
    model = SLMTransformer(d_model=d_model, n_heads=n_heads)

    model.attention = LearnableModule(d_model)
    model.ffn = LearnableModule(d_model)

    x = torch.randn(2, 10, d_model, requires_grad=True)

    loss = model(x).square().mean()
    loss.backward()

    ffn_weight = model.ffn.linear.weight

    assert ffn_weight.grad is not None
    assert torch.isfinite(ffn_weight.grad).all()


def test_layer_norm_parameters_receive_gradients(model, input_tensor):
    output = model(input_tensor)
    loss = output.square().mean()

    loss.backward()

    for layer_norm in (model.layer_norm1, model.layer_norm2):
        assert layer_norm.weight.grad is not None
        assert layer_norm.bias.grad is not None

        assert torch.isfinite(layer_norm.weight.grad).all()
        assert torch.isfinite(layer_norm.bias.grad).all()


def test_optimizer_updates_parameters(d_model, n_heads):
    model = SLMTransformer(d_model=d_model, n_heads=n_heads)

    # Use simple learnable blocks so the test focuses on SLMTransformer training.
    model.attention = LearnableModule(d_model)
    model.ffn = LearnableModule(d_model)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x = torch.randn(2, 10, d_model)
    target = torch.randn_like(x)

    parameters_before = [
        parameter.detach().clone()
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer.zero_grad()

    output = model(x)
    loss = nn.functional.mse_loss(output, target)

    loss.backward()
    optimizer.step()

    parameters_after = [
        parameter.detach().clone()
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            parameters_before,
            parameters_after,
        )
    )


# ---------------------------------------------------------------------------
# Training and evaluation mode tests
# ---------------------------------------------------------------------------

def test_train_mode_propagates_to_children(model):
    model.train()

    assert model.training
    assert model.attention.training
    assert model.ffn.training
    assert model.layer_norm1.training
    assert model.layer_norm2.training


def test_eval_mode_propagates_to_children(model):
    model.eval()

    assert not model.training
    assert not model.attention.training
    assert not model.ffn.training
    assert not model.layer_norm1.training
    assert not model.layer_norm2.training


def test_forward_works_inside_no_grad(model, input_tensor):
    with torch.no_grad():
        output = model(input_tensor)

    assert output.requires_grad is False
    assert output.shape == input_tensor.shape


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------

def test_state_dict_round_trip(tmp_path, d_model, n_heads):
    torch.manual_seed(123)
    model1 = SLMTransformer(d_model=d_model, n_heads=n_heads)
    model1.eval()

    x = torch.randn(2, 10, d_model)

    with torch.no_grad():
        expected = model1(x)

    checkpoint_path = tmp_path / "transformer.pt"
    torch.save(model1.state_dict(), checkpoint_path)

    model2 = SLMTransformer(d_model=d_model, n_heads=n_heads)
    model2.load_state_dict(
        torch.load(checkpoint_path, weights_only=True)
    )
    model2.eval()

    with torch.no_grad():
        actual = model2(x)

    assert torch.allclose(actual, expected, atol=1e-6)


def test_state_dict_contains_layer_norm_parameters(model):
    state_dict = model.state_dict()

    assert "layer_norm1.weight" in state_dict
    assert "layer_norm1.bias" in state_dict
    assert "layer_norm2.weight" in state_dict
    assert "layer_norm2.bias" in state_dict


# ---------------------------------------------------------------------------
# Input-validation and failure tests
# ---------------------------------------------------------------------------

def test_wrong_embedding_dimension_raises_error(model):
    x = torch.randn(2, 10, 61)

    with pytest.raises((RuntimeError, ValueError)):
        model(x)


def test_non_tensor_input_raises_error(model):
    with pytest.raises((TypeError, AttributeError)):
        model([[1.0, 2.0, 3.0]])


def test_integer_input_raises_error(model, d_model):
    x = torch.ones(
        2,
        10,
        d_model,
        dtype=torch.long,
    )

    with pytest.raises(RuntimeError):
        model(x)


def test_nan_input_propagates_nan(model, d_model):
    x = torch.randn(2, 10, d_model)
    x[0, 0, 0] = float("nan")

    output = model(x)

    assert torch.isnan(output).any()


# ---------------------------------------------------------------------------
# Device tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_transformer_on_cuda(d_model, n_heads):
    device = torch.device("cuda")

    model = SLMTransformer(
        d_model=d_model,
        n_heads=n_heads,
    ).to(device)

    x = torch.randn(
        2,
        10,
        d_model,
        device=device,
    )

    output = model(x)

    assert output.device.type == "cuda"
    assert output.shape == x.shape
    assert torch.isfinite(output).all()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available",
)
def test_cuda_backward_pass(d_model, n_heads):
    device = torch.device("cuda")

    model = SLMTransformer(
        d_model=d_model,
        n_heads=n_heads,
    ).to(device)

    x = torch.randn(
        2,
        10,
        d_model,
        device=device,
        requires_grad=True,
    )

    loss = model(x).square().mean()
    loss.backward()

    assert x.grad is not None
    assert x.grad.device.type == "cuda"
    assert torch.isfinite(x.grad).all()