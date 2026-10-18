from slm.tokenizer.bpe import BPE

large_text = (
    "Hello! My name is Kaif Khan. I am a software engineer passionate about "
    "natural language processing and tokenization techniques. Byte Pair Encoding, "
    "or BPE, is a simple yet powerful data compression technique that iteratively "
    "replaces the most frequent pair of bytes in a sequence with a single, unused byte. "
    "In modern NLP, BPE is widely used for subword tokenization in large language models "
    "because it effectively handles out-of-vocabulary words by breaking them down into "
    "smaller, meaningful subword units. Let's see how well it trains on this paragraph!"
)

bpe = BPE(num_merges=50)

bpe.train(text=large_text)

def test_decoder():
    test_text = "natural language tokenization using BPE"
    encoded_output = bpe.encode(text=test_text)
    decoded_text = bpe.decode(encoded_bytes=encoded_output)

    assert test_text==decoded_text

