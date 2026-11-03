import pandas as pd

from slm.trainer.trainer import SLMTrainer


df = pd.read_csv(
    "train.csv",
    usecols=["text"],
    nrows=500
)

texts = (
    df["text"]
    .dropna()
    .astype(str)
)

texts = texts[
    texts.str.strip() != ""
]

training_text = "\n\n".join(
    texts.tolist()
)

print(f"Training samples: {len(texts):,}")
print(f"Training characters: {len(training_text):,}")


trainer = SLMTrainer(
    num_merges=100,
    context_length=64,
    d_model=128,
    n_heads=4,
    n_transformer_blocks=2,
    batch_size=32,
    epochs=1,
    learning_rate=3e-4
)

trainer.train(training_text)

trainer.save("slm.pt")