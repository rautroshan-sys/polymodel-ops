.PHONY: install lint format test run train-baseline train-encoder optimize-onnx

install:
	python3 -m pip install --upgrade pip
	pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

test:
	pytest -v

train-baseline:
	python3 -m ml.baseline

train-encoder:
	python3 -m ml.train_encoder

optimize-onnx:
	python3 -m ml.optimize_onnx

run:
	uvicorn gateway.main:app --host 0.0.0.0 --port 8000 --reload
