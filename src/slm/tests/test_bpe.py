import pytest

from slm.tokenizer.bpe import BPE


large_text = (
    "Hello! My name is Kaif Khan. I am a software engineer passionate about "
    "natural language processing and tokenization techniques. Byte Pair Encoding, "
    "or BPE, is a simple yet powerful data compression technique that iteratively "
    "replaces the most frequent pair of bytes in a sequence with a single token. "
    "In modern NLP, BPE is widely used for subword tokenization in large language "
    "models because it effectively handles out-of-vocabulary words by breaking them "
    "down into smaller, meaningful subword units. Let's see how well it trains on "
    "this paragraph!"
)


@pytest.fixture
def trained_bpe():
    bpe = BPE(num_merges=50)
    bpe.train(text=large_text)
    return bpe


# ------------------------------------------------------------------
# Core correctness
# ------------------------------------------------------------------

def test_decoder(trained_bpe):
    text = "natural language tokenization using BPE"

    encoded = trained_bpe.encode(text=text)
    decoded = trained_bpe.decode(encoded_tokens=encoded)

    assert decoded == text


@pytest.mark.parametrize(
    "text",
    [
        "Hello world",
        "natural language processing",
        "BPE",
        "aaaaaa",
        "abcabcabcabc",
        "Hello, world!",
        "one two three",
        "multiple     spaces",
        " leading space",
        "trailing space ",
        "\tTabbed\ttext",
        "line1\nline2\nline3",
        "1234567890",
        "!@#$%^&*()",
        "",
    ],
)
def test_round_trip_various_strings(trained_bpe, text):
    encoded = trained_bpe.encode(text=text)
    decoded = trained_bpe.decode(encoded_tokens=encoded)

    assert decoded == text


# ------------------------------------------------------------------
# Merge behavior
# ------------------------------------------------------------------

def test_no_merge():
    bpe = BPE(num_merges=0)
    bpe.train(text=large_text)

    assert len(bpe.merge_rules) == 0


@pytest.mark.parametrize("num_merges", [0, 1, 5, 10, 50])
def test_merge_count_never_exceeds_requested(num_merges):
    bpe = BPE(num_merges=num_merges)
    bpe.train(text=large_text)

    assert len(bpe.merge_rules) <= num_merges


def test_single_merge():
    bpe = BPE(num_merges=1)
    bpe.train(text="abababababab")

    assert len(bpe.merge_rules) == 1


def test_repeated_text_learns_merge():
    bpe = BPE(num_merges=5)
    bpe.train(text="abababababababab")

    assert len(bpe.merge_rules) > 0


def test_merges_reduce_or_preserve_encoded_length():
    text = "natural language natural language natural language"

    baseline = BPE(num_merges=0)
    baseline.train(text=large_text)

    compressed = BPE(num_merges=50)
    compressed.train(text=large_text)

    baseline_encoded = baseline.encode(text=text)
    compressed_encoded = compressed.encode(text=text)

    assert len(compressed_encoded) <= len(baseline_encoded)


# ------------------------------------------------------------------
# Base encoding
# ------------------------------------------------------------------

def test_base_encoding_matches_utf8_bytes():
    bpe = BPE()

    text = "hello"

    assert bpe._base_encode(text) == list(text.encode("utf-8"))


def test_base_encoding_unicode_matches_utf8_bytes():
    bpe = BPE()

    text = "नमस्ते 🚀"

    assert bpe._base_encode(text) == list(text.encode("utf-8"))


# ------------------------------------------------------------------
# Losslessness
# ------------------------------------------------------------------

def test_encoding_does_not_change_original_text(trained_bpe):
    text = "Natural Language Processing!"

    encoded = trained_bpe.encode(text=text)

    assert trained_bpe.decode(encoded_tokens=encoded) == text


def test_repeated_encode_produces_same_output(trained_bpe):
    text = "tokenization using BPE"

    first = trained_bpe.encode(text=text)
    second = trained_bpe.encode(text=text)

    assert first == second


def test_repeated_decode_produces_same_output(trained_bpe):
    text = "natural language processing"

    encoded = trained_bpe.encode(text=text)

    first = trained_bpe.decode(encoded_tokens=encoded)
    second = trained_bpe.decode(encoded_tokens=encoded)

    assert first == text
    assert second == text


# ------------------------------------------------------------------
# Out-of-vocabulary text
# ------------------------------------------------------------------

def test_unseen_words_round_trip(trained_bpe):
    text = "supercalifragilisticexpialidocious"

    encoded = trained_bpe.encode(text=text)
    decoded = trained_bpe.decode(encoded_tokens=encoded)

    assert decoded == text


def test_completely_different_text_round_trip(trained_bpe):
    text = "xyzzy plugh 987654321"

    encoded = trained_bpe.encode(text=text)

    assert trained_bpe.decode(encoded_tokens=encoded) == text


# ------------------------------------------------------------------
# Unicode / UTF-8
# ------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "café",
        "नमस्ते",
        "こんにちは",
        "你好世界",
        "안녕하세요",
        "مرحبا",
        "Привет",
        "🚀🔥🎉",
        "Kaif 👨‍💻 codes",
    ],
)
def test_unicode_round_trip(trained_bpe, text):
    encoded = trained_bpe.encode(text=text)
    decoded = trained_bpe.decode(encoded_tokens=encoded)

    assert decoded == text


def test_train_on_unicode():
    text = "नमस्ते नमस्ते नमस्ते 🚀🚀🚀"

    bpe = BPE(num_merges=10)
    bpe.train(text=text)

    encoded = bpe.encode(text=text)
    decoded = bpe.decode(encoded_tokens=encoded)

    assert decoded == text


# ------------------------------------------------------------------
# Case sensitivity
# ------------------------------------------------------------------

def test_case_is_preserved(trained_bpe):
    text = "BPE bpe Bpe bPE"

    encoded = trained_bpe.encode(text=text)

    assert trained_bpe.decode(encoded_tokens=encoded) == text


# ------------------------------------------------------------------
# Whitespace preservation
# ------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        " ",
        "     ",
        "\t",
        "\n",
        "\r\n",
        "hello  world",
        " hello ",
        "\nhello\nworld\n",
    ],
)
def test_whitespace_preserved(trained_bpe, text):
    encoded = trained_bpe.encode(text=text)

    assert trained_bpe.decode(encoded_tokens=encoded) == text


# ------------------------------------------------------------------
# Training determinism
# ------------------------------------------------------------------

def test_training_is_deterministic():
    first = BPE(num_merges=50)
    second = BPE(num_merges=50)

    first.train(text=large_text)
    second.train(text=large_text)

    assert first.merge_rules == second.merge_rules


def test_encoding_is_deterministic_between_instances():
    first = BPE(num_merges=50)
    second = BPE(num_merges=50)

    first.train(text=large_text)
    second.train(text=large_text)

    text = "natural language tokenization"

    assert first.encode(text=text) == second.encode(text=text)


# ------------------------------------------------------------------
# Tiny training sets
# ------------------------------------------------------------------

def test_empty_training_text():
    bpe = BPE(num_merges=50)

    bpe.train(text="")

    assert bpe.merge_rules == {}
    assert bpe.encode(text="") == []
    assert bpe.decode(encoded_tokens=[]) == ""


def test_single_character_training():
    bpe = BPE(num_merges=50)
    bpe.train(text="a")

    encoded = bpe.encode(text="a")

    assert bpe.decode(encoded_tokens=encoded) == "a"


def test_two_character_training():
    bpe = BPE(num_merges=50)
    bpe.train(text="ab")

    encoded = bpe.encode(text="ab")

    assert bpe.decode(encoded_tokens=encoded) == "ab"


def test_repeated_single_character():
    bpe = BPE(num_merges=50)
    text = "a" * 1000

    bpe.train(text=text)

    encoded = bpe.encode(text=text)

    assert bpe.decode(encoded_tokens=encoded) == text
    assert len(encoded) < len(text.encode("utf-8"))


# ------------------------------------------------------------------
# Larger input
# ------------------------------------------------------------------

def test_large_input_round_trip(trained_bpe):
    text = (
        "natural language processing and tokenization "
        "using byte pair encoding. "
    ) * 1000

    encoded = trained_bpe.encode(text=text)
    decoded = trained_bpe.decode(encoded_tokens=encoded)

    assert decoded == text


# ------------------------------------------------------------------
# State
# ------------------------------------------------------------------

def test_state_dict_round_trip(trained_bpe):
    state = trained_bpe.state_dict()

    restored = BPE()
    restored.load_state_dict(state)

    text = "natural language processing using BPE"

    assert restored.encode(text=text) == trained_bpe.encode(text=text)

    encoded = restored.encode(text=text)

    assert restored.decode(encoded_tokens=encoded) == text


# ------------------------------------------------------------------
# Regression: inference must not mutate learned state
# ------------------------------------------------------------------

def test_encode_does_not_modify_merge_rules(trained_bpe):
    before = trained_bpe.merge_rules.copy()

    trained_bpe.encode(text="some completely new text")

    assert trained_bpe.merge_rules == before


def test_decode_does_not_modify_merge_rules(trained_bpe):
    before = trained_bpe.merge_rules.copy()

    encoded = trained_bpe.encode(text="natural language")
    trained_bpe.decode(encoded_tokens=encoded)

    assert trained_bpe.merge_rules == before