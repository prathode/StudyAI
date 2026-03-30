.PHONY: help install dev-install test lint format clean build docker

help:
	@echo "StudyAI - Production-grade multi-agent exam preparation system"
	@echo ""
	@echo "Available commands:"
	@echo "  make install          Install package and dependencies"
	@echo "  make dev-install     Install with development tools"
	@echo "  make test            Run tests with coverage"
	@echo "  make lint            Run linter (ruff)"
	@echo "  make format          Format code with black"
	@echo "  make format-check    Check code formatting"
	@echo "  make type-check      Run mypy type checking"
	@echo "  make clean           Clean build artifacts and cache"
	@echo "  make build           Build distribution packages"
	@echo "  make docker          Build Docker image"
	@echo "  make run             Run pipeline with example data"
	@echo ""

install:
	pip install -e .

dev-install:
	pip install -e ".[dev]"

test:
	pytest tests/ -v --cov=src/studyai --cov-report=html --cov-report=term

test-watch:
	pytest tests/ -v --cov=src/studyai -f

lint:
	ruff src/ tests/

format:
	black src/ tests/

format-check:
	black --check src/ tests/

type-check:
	mypy src/

clean:
	rm -rf build/ dist/ *.egg-info/
	rm -rf .coverage coverage.xml htmlcov/
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf output/ temp/ logs/ cache/
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

build: clean
	pip install --upgrade build
	python -m build

docker:
	docker build -t studyai:latest .

docker-run:
	docker run --rm -it \
		-v $(pwd)/data:/data \
		-v $(pwd)/output:/output \
		studyai:latest \
		studyai process --input /data/dataset.json --output /output

run:
	@echo "Running StudyAI pipeline..."
	@echo "Make sure you have set up your API keys in .env file"
	studyai process --input dataset.example.json --output output

run-test:
	studyai test-providers

validate:
	studyai validate-config

pdf:
	studyai pdf --input output --output output/pdfs

.PHONY: help install dev-install test lint format format-check type-check clean build docker run run-test validate pdf