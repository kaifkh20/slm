from slm.trainer.trainer import SLMTrainer


trainer = SLMTrainer()

trainer.load("slm.pt")


while True:
    try:
        prompt = input("\nYou: ").strip()

        if not prompt:
            continue

        if prompt.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        generated_text = trainer.generate(
            prompt=prompt,
            max_new_tokens=50
        )

        print(f"SLM: {generated_text}")

    except KeyboardInterrupt:
        print("\nGoodbye!")
        break