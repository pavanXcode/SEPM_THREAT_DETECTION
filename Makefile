.PHONY: simulate features train run evaluate report test lint demo

PYTHON ?= python
SEED ?= 7
DETECTOR ?= rules
SPEEDUP ?= 30

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

simulate:
	$(PYTHON) -m src.simulator.engine --seed $(SEED)

features:
	$(PYTHON) -m src.features.dataset

train:
	$(PYTHON) -m src.pipeline.run --stage train

run:
	$(PYTHON) -m src.pipeline.run --seed $(SEED) --detector $(DETECTOR)

evaluate:
	$(PYTHON) -m src.evaluation.experiments

report:
	$(PYTHON) -m src.evaluation.report

demo:
	$(PYTHON) -m src.server.app --demo --seed $(SEED) --detector $(DETECTOR) --speedup $(SPEEDUP)
