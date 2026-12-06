.PHONY: run test bench docker-build docker-run clean

PYTHON ?= python

run:
	PYTHONPATH=src $(PYTHON) -m amm.cli --mode all

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

bench:
	PYTHONPATH=src $(PYTHON) -m amm.cli --mode bench

docker-build:
	docker build -t yubi-amm:latest .

docker-run: docker-build
	docker run --rm yubi-amm:latest

clean:
	rm -rf __pycache__ .pytest_cache build dist *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +
