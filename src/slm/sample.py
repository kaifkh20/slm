from slm.trainer.trainer import SLMTrainer


trainer = SLMTrainer()

trainer.load("slm.pt")


prompt = "Once upon a time"

story = trainer.generate(
    prompt=prompt,
    max_new_tokens=200
)


print()
print("=" * 80)
print("GENERATED STORY")
print("=" * 80)
print()
print(story)
print()
print("=" * 80)