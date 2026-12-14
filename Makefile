# FraudShield developer tasks. Windows users without `make`: . .\scripts\dev.ps1 (same verbs).
.DEFAULT_GOAL := help
SHELL := /bin/bash

ifeq ($(OS),Windows_NT)
  VENV_PY := .venv/Scripts/python.exe
else
  VENV_PY := .venv/bin/python
endif
PYTHON ?= $(if $(wildcard $(VENV_PY)),$(VENV_PY),python3)
COMPOSE ?= docker compose

DATA_OUT   ?= data/raw/transactions.parquet
N_USERS    ?= 2000
DAYS       ?= 30
RATE       ?= 50
LIMIT      ?=
API_URL    ?= http://localhost:8000
LT_USERS   ?= 50
LT_SPAWN   ?= 10
LT_TIME    ?= 1m

.PHONY: help install test lint data train env up down logs ps demo demo-local consume loadtest clean

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv and install the package with all extras
	@test -x "$(VENV_PY)" || python3 -m venv .venv
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -e ".[ml,serving,streaming,monitoring,dev]"

test: ## Run the test suite
	$(PYTHON) -m pytest

lint: ## Ruff lint + format check + mypy
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests
	$(PYTHON) -m mypy src

data: ## Generate the synthetic dataset (N_USERS, DAYS, DATA_OUT)
	$(PYTHON) -m fraudshield.data.generator --n-users $(N_USERS) --days $(DAYS) --out $(DATA_OUT)

train: ## Train + register a model (needs explicit user approval: long-running)
	@echo ">>> REMINDER: full training runs need the project owner's approval (MEMORY.md section 7)."
	@echo ">>> Press Ctrl+C within 5s to abort..."; sleep 5
	$(PYTHON) -m fraudshield.training.train $(TRAIN_ARGS)

env: .env ## Create .env from .env.example if missing
.env:
	cp .env.example .env
	@echo "created .env - review GRAFANA_ADMIN_PASSWORD"

up: .env ## Build and start the stack (kafka, redis, mlflow, api, consumer, prometheus, grafana)
	$(COMPOSE) up -d --build
	@echo "API http://localhost:8000/docs | MLflow http://localhost:5000 | Prometheus http://localhost:9090 | Grafana http://localhost:3000"

down: ## Stop the stack (keeps volumes; use `$(COMPOSE) down -v` to wipe)
	$(COMPOSE) --profile demo down

logs: ## Follow logs (SERVICE=consumer to filter)
	$(COMPOSE) logs -f --tail=100 $(SERVICE)

ps: ## Show service status
	$(COMPOSE) ps

demo: .env ## Stream synthetic transactions into Kafka via the dockerised producer
	$(COMPOSE) --profile demo run --rm producer python -m fraudshield.streaming.producer \
		--rate $(RATE) --rebase-time --labels-out /app/data/stream_labels.csv $(if $(LIMIT),--limit $(LIMIT))

demo-local: ## Run the producer from the host venv against localhost:9092
	$(PYTHON) -m fraudshield.streaming.producer --rate $(RATE) --rebase-time \
		--labels-out data/stream_labels.csv $(if $(LIMIT),--limit $(LIMIT))

consume: ## Run the scoring consumer from the host venv
	$(PYTHON) -m fraudshield.streaming.consumer --api-url $(API_URL)

loadtest: ## Headless Locust load test against the API
	$(PYTHON) -m locust -f loadtest/locustfile.py --host $(API_URL) --headless \
		-u $(LT_USERS) -r $(LT_SPAWN) -t $(LT_TIME) --only-summary

clean: ## Remove caches
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -prune -not -path './.venv/*' -exec rm -rf {} +
