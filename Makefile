PYTHON ?= python
VENV := .venv

PIP_INSTALL_ARGS ?=
PYTEST_ARGS ?=
SOURCES := jaxpsmc tests

ifeq ($(OS),Windows_NT)
VENV_PYTHON := $(VENV)/Scripts/python.exe
else
VENV_PYTHON := $(VENV)/bin/python
endif

# Use the local venv when present, or the active Python in Conda and CI.
RUN_PYTHON = $(if $(wildcard $(VENV_PYTHON)),$(VENV_PYTHON),$(PYTHON))

.DEFAULT_GOAL := lint
.PHONY: install uninstall check-venv fmt lint ruff codestyle type test check

# Install directly so branch switches need only this Makefile.
install: $(VENV_PYTHON)
	@$(VENV_PYTHON) -c "import sys; sys.exit(0) if sys.version_info >= (3, 12) else sys.exit('Error: Python 3.12 or newer is required for the full NFM test suite.')"
	$(VENV_PYTHON) -m pip install --upgrade pip
	$(VENV_PYTHON) -m pip install $(PIP_INSTALL_ARGS) \
		black isort ruff mypy pytest pytest-cov pytest-xdist chex absl-py numpy scipy jax==0.10.2 optax==0.2.8 matplotlib \
		"nfm @ git+https://github.com/francescoshox/NormalizingFlowMaps.git@af456b1242ae29e88348cde789136db407340ec3"

# GNU Make runs this recipe only when the venv interpreter is missing.
$(VENV_PYTHON):
	@$(PYTHON) -c "import sys; sys.exit(0) if sys.version_info >= (3, 12) else sys.exit('Error: Python 3.12 or newer is required for the full NFM test suite.')"
	$(PYTHON) -m venv $(VENV)

uninstall:
	@$(PYTHON) -c "import shutil; shutil.rmtree('$(VENV)', ignore_errors=True)"

check-venv:
	@test -f "$(VENV_PYTHON)" || (echo "Error: venv not found. Run 'make install' first." && exit 1)

fmt:
	$(RUN_PYTHON) -m isort --profile black $(SOURCES)
	$(RUN_PYTHON) -m black --workers 1 --target-version py311 $(SOURCES)

lint: ruff
	$(RUN_PYTHON) -m isort --profile black --check-only --diff $(SOURCES)
	$(RUN_PYTHON) -m black --workers 1 --target-version py311 --check $(SOURCES)

ruff:
	$(RUN_PYTHON) -m ruff check $(SOURCES)

codestyle: lint

type:
	$(RUN_PYTHON) -m mypy jaxpsmc

test: lint
	$(RUN_PYTHON) -m pytest tests $(PYTEST_ARGS)

check: type test
