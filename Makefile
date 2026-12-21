PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: setup demo test lint

setup:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install -e '.[headless,ui,dev]'

demo:
	PYTHONPATH=src $(PYTHON) -m factory_vision.cli demo --force

test:
	PYTHONPATH=src $(PYTHON) -m pytest

lint:
	.venv/bin/ruff check src tests
