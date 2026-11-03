.PHONY: train run sample stats test

train:
	uv run python -m slm.train

run:
	uv run python -m slm.generate

sample:
	uv run python -m slm.sample

stats:
	uv run python -m slm.stats

test:
	uv run pytest src/slm/tests