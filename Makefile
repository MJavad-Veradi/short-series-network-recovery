PYTHON ?= python

.PHONY: setup test prepare benchmark analyze verify figures reproduce clean

setup:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

prepare:
	$(PYTHON) scripts/prepare_data.py

benchmark:
	$(PYTHON) scripts/run_benchmark.py

analyze:
	$(PYTHON) scripts/analyze_results.py --full

verify:
	$(PYTHON) scripts/verify_results.py

figures:
	$(PYTHON) scripts/make_figures.py

reproduce: prepare benchmark analyze verify figures

clean:
	rm -rf work .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
