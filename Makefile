.PHONY: install lint format test run

install:
	python -m pip install --upgrade pip
	pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

test:
	pytest -v

run:
	uvicorn gateway.main:app --host 0.0.0.0 --port 8000 --reload
