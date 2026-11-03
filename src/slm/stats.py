from slm.trainer.trainer import SLMTrainer


trainer = SLMTrainer()
trainer.load("slm.pt")


# =================================================
# EACH PARAMETER / LAYER
# =================================================

print("\n" + "=" * 100)
print(
    f"{'Layer':<60}"
    f"{'Shape':<20}"
    f"{'Parameters':>15}"
)
print("=" * 100)


for name, parameter in trainer.model.named_parameters():

    shape = str(
        tuple(parameter.shape)
    )

    count = parameter.numel()

    print(
        f"{name:<60}"
        f"{shape:<20}"
        f"{count:>15,}"
    )


# =================================================
# TOTAL PARAMETERS
# =================================================

total_params = sum(
    p.numel()
    for p in trainer.model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in trainer.model.parameters()
    if p.requires_grad
)

model_size_mb = sum(
    p.numel() * p.element_size()
    for p in trainer.model.parameters()
) / (1024 ** 2)


print("=" * 100)

print(
    f"Total parameters:     "
    f"{total_params:,}"
)

print(
    f"Trainable parameters: "
    f"{trainable_params:,}"
)

print(
    f"Parameter memory:     "
    f"{model_size_mb:.2f} MB"
)