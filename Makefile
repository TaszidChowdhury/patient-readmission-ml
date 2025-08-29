.PHONY: help install clean data train dashboard test lint format

help: ## Show this help message
	@echo 'Usage: make [target]'
	@echo ''
	@echo 'Targets:'
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Install the package in development mode
	pip install -e .

clean: ## Clean up generated files
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf reports/*.png reports/*.html reports/*.csv reports/*.json
	rm -rf .pytest_cache

data: ## Generate synthetic data
	python -m src.data.generate_data

train: ## Train models with default parameters
	python -m src.train --model rf --seed 42

dashboard: ## Serve the dashboard
	python -m src.dashboard

test: ## Run tests
	pytest tests/ -v

lint: ## Run linting
	flake8 src/ tests/
	black --check src/ tests/

format: ## Format code
	black src/ tests/
	isort src/ tests/

all: clean install data train ## Run full pipeline
