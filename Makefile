PYTHON ?= .venv/bin/python

.PHONY: setup setup-cpu test smoke smoke-model data e1 e2 e3 e4 tables figs clean-results

setup:
	uv venv --python 3.11 .venv
	uv pip install --python .venv/bin/python -r requirements.txt

setup-cpu:
	uv venv --python 3.11 .venv
	uv pip install --python .venv/bin/python torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
	uv pip install --python .venv/bin/python -r requirements.txt

test:
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) experiments/e1_run.py --config configs/e1_perstep.yaml --smoke
	$(PYTHON) analysis/tables.py --input data/runs/smoke.jsonl

smoke-model:
	$(PYTHON) experiments/e1_run.py --config configs/e1_perstep.yaml --cpu-model
	$(PYTHON) analysis/tables.py --input data/runs/cpu-model-smoke.jsonl

data: e1

e1:
	$(PYTHON) experiments/e1_run.py --config configs/e1_perstep.yaml
	$(PYTHON) analysis/tables.py --input data/runs/e1.jsonl

e2:
	$(PYTHON) experiments/e2_run.py --config configs/e2_diversity.yaml

e3:
	$(PYTHON) experiments/e3_hf_order.py --config configs/e1_perstep.yaml

e4:
	$(PYTHON) experiments/e4_run.py --config configs/e1_perstep.yaml

tables:
	$(PYTHON) analysis/tables.py --input data/runs/e1.jsonl

figs:
	$(PYTHON) analysis/figures.py

clean-results:
	$(PYTHON) -c "from pathlib import Path; [p.unlink() for p in Path('data/runs').glob('*.jsonl')]"
