# ACI-IoT Intrusion Detection System — Makefile
#
# Usage:
#   make test          Run all unit tests
#   make test-fast     Run the fast suite (skips the headless-Chromium tests)
#   make lint          Check code style
#   make docker-build  Build Docker image
#   make docker-run    Build + run (bind-mounts ./Datasets; DATASETS=... to override)
#   make clean         Remove generated files

PYTHON := python3.12
PIP    := $(PYTHON) -m pip
PYTEST := $(PYTHON) -m pytest

.PHONY: all test test-fast docs lint docker-build docker-run clean install

all: test

# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------
install:
	$(PIP) install -r requirements.txt
	$(PIP) install pytest pytest-cov

install-dev: install
	$(PIP) install pytest pytest-cov

# ---------------------------------------------------------------------------
# Testing
# ---------------------------------------------------------------------------
test:
	$(PYTEST) tests/ -v --tb=short

test-fast:
	$(PYTEST) tests/ -v --tb=short -m "not slow"

test-coverage:
	$(PYTEST) tests/ -v --tb=short --cov=. --cov-report=html --cov-report=term-missing

# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------
# Host directory with the ACI-IoT dataset (flow CSVs, pcaps, RAG stores). The
# data is too large for git/GitHub and ships out of band, so it is NOT baked
# into the image (the deployed model artifacts + KG under artifacts/ are); it
# is bind-mounted at /app/Datasets when the container runs.
# Override with: make docker-run DATASETS=/path/to/Datasets
DATASETS ?= $(CURDIR)/Datasets

docker-build:
	docker build -t aci-iot-id .

docker-run: docker-build
	@test -d "$(DATASETS)" || { \
	  echo "ERROR: dataset directory '$(DATASETS)' not found."; \
	  echo "Fetch the ACI-IoT data (README: Acquiring the data) or point at it:"; \
	  echo "  make docker-run DATASETS=/path/to/Datasets"; \
	  exit 1; }
	docker run -p 8787:8787 -v "$(DATASETS):/app/Datasets" aci-iot-id

docker-shell: docker-build
	docker run -it --rm -v "$(DATASETS):/app/Datasets" aci-iot-id /bin/bash

# ---------------------------------------------------------------------------
# Maintenance
# ---------------------------------------------------------------------------
clean:
	rm -rf htmlcov/ .pytest_cache/ .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

# ---------------------------------------------------------------------------
# Documentation
# ---------------------------------------------------------------------------
docs:
	@echo "Documentation:"
	@echo "  - README.md            (the project README)"
	@echo "  - gui/README.md        (the web console)"
