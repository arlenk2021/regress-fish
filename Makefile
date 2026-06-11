# regress.fish — make targets wired to CI (.github/workflows/).
# Everything runs through `uv` against the pinned pyproject env.

REGION ?= norcal
DAYS   ?= 30
PORT   ?= 8000
PY     := uv run python

.PHONY: help setup ingest test lint-leakage backtest backtest-gate \
        calibration-report readme-scorecard tiles serve clean

help:
	@echo "regress.fish targets:"
	@echo "  make setup                         install pinned deps (uv)"
	@echo "  make ingest REGION=norcal DAYS=30  raw zone + DuckDB feature store"
	@echo "  make test                          pytest (incl. quality suites)"
	@echo "  make lint-leakage                  no random splits; as-of API only"
	@echo "  make backtest                      walk-forward eval vs baselines"
	@echo "  make backtest-gate                 fail on worsened Brier vs champion"
	@echo "  make calibration-report            recompute + write report"
	@echo "  make readme-scorecard              regenerate README scorecard"
	@echo "  make tiles                         precompute static per-tile JSON"
	@echo "  make serve                         local forecast map (PORT=$(PORT))"

setup:
	uv sync --extra dev 2>/dev/null || uv pip install -e ".[dev]"

ingest:
	$(PY) -m scripts.ingest --region $(REGION) --days $(DAYS)

test:
	uv run pytest

lint-leakage:
	$(PY) -m scripts.lint_leakage

backtest:
	$(PY) -m scripts.backtest

backtest-gate:
	$(PY) -m scripts.backtest_gate

calibration-report:
	$(PY) -m scripts.calibration_report

readme-scorecard:
	$(PY) -m scripts.readme_scorecard

tiles:
	$(PY) -m scripts.build_tiles

serve:
	@echo "serving regress.fish map at http://localhost:$(PORT)/serve/"
	$(PY) -m http.server $(PORT)

clean:
	rm -rf data/raw data/quarantine data/artifacts data/feature_store.duckdb \
	       serve/tiles/*.json serve/tiles/manifest.json
