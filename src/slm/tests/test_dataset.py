import pytest
import torch
from torch.utils.data import DataLoader

from slm.dataset.dataset import SLMDataset

@pytest.fixture
def token_data():
    """Sample encoded token sequence used by multiple tests."""
    return [10, 20, 30, 40, 50, 60, 70]


def test_dataset_stores_tokens_as_tensor(token_data):
    dataset = SLMDataset(
        dataset=token_data,
        context_length=3
    )

    assert isinstance(dataset.dataset, torch.Tensor)
    assert torch.equal(
        dataset.dataset,
        torch.tensor(token_data)
    )


def test_dataset_length(token_data):
    dataset = SLMDataset(
        dataset=token_data,
        context_length=3
    )

    # len(dataset) = number_of_tokens - context_length
    assert len(dataset) == 4


def test_first_item(token_data):
    dataset = SLMDataset(
        dataset=token_data,
        context_length=3
    )

    x, y = dataset[0]

    expected_x = torch.tensor([10, 20, 30])
    expected_y = torch.tensor([20, 30, 40])

    assert torch.equal(x, expected_x)
    assert torch.equal(y, expected_y)


def test_second_item(token_data):
    dataset = SLMDataset(
        dataset=token_data,
        context_length=3
    )

    x, y = dataset[1]

    expected_x = torch.tensor([20, 30, 40])
    expected_y = torch.tensor([30, 40, 50])

    assert torch.equal(x, expected_x)
    assert torch.equal(y, expected_y)


def test_last_item(token_data):
    dataset = SLMDataset(
        dataset=token_data,
        context_length=3
    )

    x, y = dataset[len(dataset) - 1]

    expected_x = torch.tensor([40, 50, 60])
    expected_y = torch.tensor([50, 60, 70])

    assert torch.equal(x, expected_x)
    assert torch.equal(y, expected_y)


def test_context_and_target_have_same_length(token_data):
    context_length = 3

    dataset = SLMDataset(
        dataset=token_data,
        context_length=context_length
    )

    x, y = dataset[0]

    assert len(x) == context_length
    assert len(y) == context_length


def test_target_is_shifted_by_one(token_data):
    dataset = SLMDataset(
        dataset=token_data,
        context_length=3
    )

    for i in range(len(dataset)):
        x, y = dataset[i]

        # y should be x shifted by one token
        assert torch.equal(x[1:], y[:-1])


@pytest.mark.parametrize(
    "context_length, expected_length",
    [
        (1, 6),
        (2, 5),
        (3, 4),
        (4, 3),
        (5, 2),
        (6, 1),
    ]
)
def test_different_context_lengths(
    token_data,
    context_length,
    expected_length
):
    dataset = SLMDataset(
        dataset=token_data,
        context_length=context_length
    )

    assert len(dataset) == expected_length


def test_dataloader(token_data):
    dataset = SLMDataset(
        dataset=token_data,
        context_length=3
    )

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=2,
        shuffle=False
    )

    x, y = next(iter(dataloader))

    assert x.shape == (2, 3)
    assert y.shape == (2, 3)

    expected_x = torch.tensor([
        [10, 20, 30],
        [20, 30, 40],
    ])

    expected_y = torch.tensor([
        [20, 30, 40],
        [30, 40, 50],
    ])

    assert torch.equal(x, expected_x)
    assert torch.equal(y, expected_y)


def test_original_dataset_values(token_data):
    dataset = SLMDataset(
        dataset=token_data,
        context_length=3
    )

    assert dataset.dataset.tolist() == token_data