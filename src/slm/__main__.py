from .tokenizer.bpe import BPE

# 1. Expand with a much bigger and more diverse text dataset
large_text = (
    "Hello! My name is Kaif Khan. I am a software engineer passionate about "
    "natural language processing and tokenization techniques. Byte Pair Encoding, "
    "or BPE, is a simple yet powerful data compression technique that iteratively "
    "replaces the most frequent pair of bytes in a sequence with a single, unused byte. "
    "In modern NLP, BPE is widely used for subword tokenization in large language models "
    "because it effectively handles out-of-vocabulary words by breaking them down into "
    "smaller, meaningful subword units. Let's see how well it trains on this paragraph!"
)

# 2. Increase num_merges to allow BPE to learn more subwords/frequent pairs
# Moving from 5 to 50 allows the tokenizer to merge more frequent character sequences.
bpe = BPE(num_merges=50)

# 3. Train the BPE tokenizer on the expanded text
bpe.train(text=large_text)

# 4. Encode a completely new sample text to test its vocabulary generalisation
test_text = "natural language tokenization using BPE"
encoded_output = bpe.encode(text=test_text)

print(bpe.merge_rules)

print("Original Text:", test_text)
print("Encoded Tokens:", encoded_output)
print("Decoded Token:",bpe.decode(encoded_bytes=encoded_output))
