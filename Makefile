SHELL := /bin/bash
CONDA_ENV ?= resolvenyc
PYTHON ?= python3
CONDA_PYTHON := $(shell conda run -n $(CONDA_ENV) which python 2>/dev/null)
ifeq ($(strip $(CONDA_PYTHON)),)
RUNPY := $(PYTHON)
else
RUNPY := conda run -n $(CONDA_ENV) python
endif

.PHONY: help create_environment install test lint format data notebook visual train-distilbert

help:
	@echo "Common Make targets:"
	@echo "  create_environment  Create the conda environment 'resolvenyc'"
	@echo "  install            Install the package in editable mode"
	@echo "  test               Run tests with pytest"
	@echo "  data               Run the data processing pipeline (CCDS-style: raw → interim/processed)"
	@echo "  notebook           Start Jupyter Lab"
	@echo "  train-distilbert   Target that invokes python -m resolve_nyc.models.train_distilbert with documented env vars"
	@echo "  PYTHON=<path>      Optional override if conda env is unavailable (default fallback: python3)"
	@echo "  CONDA_ENV=<name>   Conda env used automatically when available (default: resolvenyc)"

create_environment:
	conda env create -f environment.yml || conda env update -f environment.yml

install:
	$(RUNPY) -m pip install -e .

test:
	pytest

data:
	$(RUNPY) -m resolve_nyc.data.make_dataset

notebook:
	jupyter lab

visual:
	$(RUNPY) -m resolve_nyc.visualization.make_visuals

train-distilbert:
	$(RUNPY) -m resolve_nyc.models.train_distilbert
