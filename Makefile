PYTHON ?= python

.PHONY: data train test run lint

data:
	$(PYTHON) scripts/download_data.py
	$(PYTHON) -m forecastwise.data

train:
	$(PYTHON) -m forecastwise.models
	$(PYTHON) -m forecastwise.evaluate
	$(PYTHON) -m forecastwise.explain

test:
	ruff check src tests scripts training
	pytest -v

run:
	uvicorn forecastwise.api:app --host 0.0.0.0 --port 8000
