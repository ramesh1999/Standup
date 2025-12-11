.PHONY: help install install-dev clean test test-cov lint format init-db run-example

help:
	@echo "Voice Cloning System - Makefile"
	@echo "==============================="
	@echo "Available targets:"
	@echo "  install        - Install dependencies"
	@echo "  install-dev    - Install dev dependencies"
	@echo "  clean          - Remove build artifacts"
	@echo "  test           - Run tests"
	@echo "  test-cov       - Run tests with coverage"
	@echo "  lint           - Run linting checks"
	@echo "  format         - Format code"
	@echo "  init-db        - Initialize database"
	@echo "  run-example    - Run example script"

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install pytest pytest-cov black flake8 mypy

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf build/ dist/ *.egg-info
	rm -rf .pytest_cache/ htmlcov/ .coverage

test:
	pytest tests/ -v

test-cov:
	pytest tests/ -v --cov=voice_cloning --cov-report=html
	@echo "Coverage report: htmlcov/index.html"

lint:
	flake8 voice_cloning tests
	mypy voice_cloning --ignore-missing-imports

format:
	black voice_cloning tests examples scripts

init-db:
	python scripts/init_db.py

run-example:
	python examples/basic_usage.py
