import pytest
import torch
import torch.nn as nn

from slm.embeddings.embeddings import SLMEmbedding


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def vocab_size():
    return 100


@pytest.fixture
def embedding_size():
    return 15


@pytest.fixture
def max_seq_len():
    return 32


@pytest.fixture
def model(vocab_size, embedding_size, max_seq_len):
    return SLMEmbedding(
        vocab_size=vocab_size,
        embedding_size=embedding_size,
        max_seq_len=max_seq_len,
    )


# ---------------------------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------------------------

def test_initialization(model):
    """Model should initialize token and position embedding layers."""

    assert isinstance(model.token_embedding, nn.Embedding)
    assert isinstance(model.position_embedding, nn.Embedding)


def test_token_embedding_dimensions(model, vocab_size, embedding_size):
    """Token embedding should have the requested vocabulary and dimension."""

    assert model.token_embedding.num_embeddings == vocab_size
    assert model.token_embedding.embedding_dim == embedding_size


def test_position_embedding_dimensions(model, max_seq_len, embedding_size):
    """Position embedding should have the requested max sequence length."""

    assert model.position_embedding.num_embeddings == max_seq_len
    assert model.position_embedding.embedding_dim == embedding_size


def test_token_embedding_weight_shape(model, vocab_size, embedding_size):
    assert model.token_embedding.weight.shape == (
        vocab_size,
        embedding_size,
    )


def test_position_embedding_weight_shape(
    model,
    max_seq_len,
    embedding_size,
):
    assert model.position_embedding.weight.shape == (
        max_seq_len,
        embedding_size,
    )


# ---------------------------------------------------------------------------
# Basic forward tests
# ---------------------------------------------------------------------------

def test_forward_output_shape(model, embedding_size):
    tokens = torch.tensor([
        [1, 2, 3, 4],
        [5, 6, 7, 8],
    ])

    output = model(tokens)

    assert output.shape == (2, 4, embedding_size)


@pytest.mark.parametrize(
    "batch_size,seq_len",
    [
        (1, 1),
        (1, 5),
        (2, 10),
        (4, 3),
        (8, 16),
    ],
)
def test_forward_multiple_input_shapes(
    model,
    embedding_size,
    batch_size,
    seq_len,
):
    tokens = torch.randint(
        low=0,
        high=100,
        size=(batch_size, seq_len),
    )

    output = model(tokens)

    assert output.shape == (
        batch_size,
        seq_len,
        embedding_size,
    )


def test_forward_output_dtype(model):
    tokens = torch.tensor(
        [[1, 2, 3]],
        dtype=torch.long,
    )

    output = model(tokens)

    assert output.dtype == model.token_embedding.weight.dtype


# ---------------------------------------------------------------------------
# Verify actual embedding calculation
# ---------------------------------------------------------------------------

def test_forward_equals_token_plus_position_embedding(model):
    """
    Forward should compute:

        token_embedding(tokens) + position_embedding(positions)
    """

    tokens = torch.tensor([
        [10, 20, 30],
        [40, 50, 60],
    ])

    output = model(tokens)

    positions = torch.arange(
        tokens.shape[1],
        device=tokens.device,
    )

    expected = (
        model.token_embedding(tokens)
        + model.position_embedding(positions)
    )

    assert torch.allclose(output, expected)


def test_known_embedding_values():
    """
    Set embedding weights manually so the expected result
    can be calculated exactly.
    """

    model = SLMEmbedding(
        vocab_size=5,
        embedding_size=2,
        max_seq_len=3,
    )

    with torch.no_grad():

        model.token_embedding.weight.copy_(
            torch.tensor([
                [1.0, 1.0],
                [2.0, 2.0],
                [3.0, 3.0],
                [4.0, 4.0],
                [5.0, 5.0],
            ])
        )

        model.position_embedding.weight.copy_(
            torch.tensor([
                [10.0, 10.0],
                [20.0, 20.0],
                [30.0, 30.0],
            ])
        )

    tokens = torch.tensor([
        [0, 1, 2],
    ])

    output = model(tokens)

    expected = torch.tensor([
        [
            [11.0, 11.0],
            [22.0, 22.0],
            [33.0, 33.0],
        ]
    ])

    assert torch.equal(output, expected)


# ---------------------------------------------------------------------------
# Position embedding tests
# ---------------------------------------------------------------------------

def test_positions_start_at_zero(model):
    """
    The first token should always receive position embedding 0.
    """

    tokens = torch.tensor([
        [5, 6, 7],
    ])

    output = model(tokens)

    expected_first_token = (
        model.token_embedding(torch.tensor(5))
        + model.position_embedding(torch.tensor(0))
    )

    assert torch.allclose(
        output[0, 0],
        expected_first_token,
    )


def test_correct_position_used_for_every_token(model):
    tokens = torch.tensor([
        [5, 6, 7, 8],
    ])

    output = model(tokens)

    for position, token_id in enumerate(tokens[0]):

        expected = (
            model.token_embedding(token_id)
            + model.position_embedding(
                torch.tensor(position)
            )
        )

        assert torch.allclose(
            output[0, position],
            expected,
        )


def test_same_position_embedding_shared_across_batch(model):
    """
    Position N should use the same positional vector for
    every sequence in the batch.
    """

    model.eval()

    tokens = torch.tensor([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ])

    with torch.no_grad():
        output = model(tokens)

        token_embeddings = model.token_embedding(tokens)

        positional_component = output - token_embeddings

    expected = positional_component[0].unsqueeze(0).expand_as(
        positional_component
    )

    assert torch.allclose(
        positional_component,
        expected,
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# Token embedding behavior
# ---------------------------------------------------------------------------

def test_same_token_same_position_produces_same_embedding(model):
    tokens = torch.tensor([
        [5, 10, 15],
        [5, 20, 25],
    ])

    output = model(tokens)

    # Same token ID 5 at position 0.
    assert torch.allclose(
        output[0, 0],
        output[1, 0],
    )


def test_same_token_different_position_changes_embedding(model):
    tokens = torch.tensor([
        [5, 5],
    ])

    output = model(tokens)

    # Same token but different positional embedding.
    assert not torch.allclose(
        output[0, 0],
        output[0, 1],
    )


def test_different_tokens_same_position(model):
    tokens = torch.tensor([
        [1],
        [2],
    ])

    output = model(tokens)

    expected_0 = (
        model.token_embedding(torch.tensor(1))
        + model.position_embedding(torch.tensor(0))
    )

    expected_1 = (
        model.token_embedding(torch.tensor(2))
        + model.position_embedding(torch.tensor(0))
    )

    assert torch.allclose(output[0, 0], expected_0)
    assert torch.allclose(output[1, 0], expected_1)


# ---------------------------------------------------------------------------
# Batch behavior
# ---------------------------------------------------------------------------

def test_batch_processing_equals_individual_processing(model):
    """
    Processing multiple sequences together should produce the
    same result as processing each sequence independently.
    """

    tokens = torch.tensor([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ])

    batch_output = model(tokens)

    for i in range(tokens.shape[0]):

        individual_output = model(
            tokens[i].unsqueeze(0)
        )

        assert torch.allclose(
            batch_output[i],
            individual_output[0],
        )


def test_batch_size_one(model, embedding_size):
    tokens = torch.tensor([
        [1, 2, 3],
    ])

    output = model(tokens)

    assert output.shape == (
        1,
        3,
        embedding_size,
    )


# ---------------------------------------------------------------------------
# Sequence length boundary tests
# ---------------------------------------------------------------------------

def test_single_token_sequence(model, embedding_size):
    tokens = torch.tensor([
        [3],
    ])

    output = model(tokens)

    assert output.shape == (
        1,
        1,
        embedding_size,
    )


def test_maximum_sequence_length(
    model,
    max_seq_len,
    embedding_size,
):
    tokens = torch.randint(
        0,
        100,
        (2, max_seq_len),
    )

    output = model(tokens)

    assert output.shape == (
        2,
        max_seq_len,
        embedding_size,
    )


def test_sequence_longer_than_max_seq_len_raises(model, max_seq_len):
    """
    Position IDs beyond max_seq_len should cause nn.Embedding
    to raise IndexError.
    """

    tokens = torch.randint(
        0,
        100,
        (1, max_seq_len + 1),
    )

    with pytest.raises(IndexError):
        model(tokens)


# ---------------------------------------------------------------------------
# Invalid token tests
# ---------------------------------------------------------------------------

def test_token_id_equal_to_vocab_size_raises(
    model,
    vocab_size,
):
    tokens = torch.tensor([
        [vocab_size],
    ])

    with pytest.raises(IndexError):
        model(tokens)


def test_token_id_greater_than_vocab_size_raises(
    model,
    vocab_size,
):
    tokens = torch.tensor([
        [vocab_size + 10],
    ])

    with pytest.raises(IndexError):
        model(tokens)


def test_negative_token_id_raises(model):
    tokens = torch.tensor([
        [-1],
    ])

    with pytest.raises(IndexError):
        model(tokens)


def test_float_tokens_raise_error(model):
    """
    nn.Embedding requires integer indices.
    """

    tokens = torch.tensor([
        [1.0, 2.0],
    ])

    with pytest.raises(RuntimeError):
        model(tokens)


# ---------------------------------------------------------------------------
# Accessor tests
# ---------------------------------------