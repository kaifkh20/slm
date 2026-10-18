
from .tokenizer.bpe import BPE

bpe = BPE(num_merges=5)

text = "hi my name is kaif khan."

bpe.train(text=text)

print(bpe.encode(text='hi my name'))
