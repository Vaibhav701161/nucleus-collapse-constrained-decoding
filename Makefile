PYTHON ?= .venv/bin/python
UV_HTTP_TIMEOUT ?= 300

.PHONY: setup setup-cpu test smoke smoke-model data e1 e2 e3 e4 e5 e6 tables figs clean-results

setup:
	uv venv --python 3.11 .venv
	UV_HTTP_TIMEOUT=$(UV_HTTP_TIMEOUT) uv pip install --python .venv/bin/python -r requirements.txt

setup-cpu:
	uv venv --python 3.11 .venv
	UV_HTTP_TIMEOUT=$(UV_HTTP_TIMEOUT) uv pip install --python .venv/bin/python torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
	UV_HTTP_TIMEOUT=$(UV_HTTP_TIMEOUT) uv pip install --python .venv/bin/python -r requirements.txt

test:
	$(PYTHON) -m pytest -q tests

smoke:
	$(PYTHON) experiments/e1_run.py --config configs/e1_perstep.yaml --smoke
	$(PYTHON) analysis/tables.py --input data/runs/smoke.jsonl

smoke-model:
	$(PYTHON) experiments/e1_run.py --config configs/e1_perstep.yaml --cpu-model
	$(PYTHON) analysis/tables.py --input data/runs/cpu-model-smoke.jsonl

data: e1 e2 e3 e4 e5 e6

e1:
	$(PYTHON) experiments/e1_run.py --config configs/e1_perstep.yaml
	$(PYTHON) analysis/tables.py --input data/runs/e1.jsonl

e2:
	$(PYTHON) experiments/e2_run.py --config configs/e2_diversity.yaml

e3:
	$(PYTHON) experiments/e3_hf_order.py --config configs/e1_perstep.yaml --samples 4 --schema-index 0 --max-new-tokens 32 --output data/aggregates/e3_hf_order.csv
	$(PYTHON) experiments/e3_hf_order.py --config configs/e1_perstep.yaml --samples 8 --schema-index 2 --max-new-tokens 64 --output data/aggregates/e3_hf_order_free_string.csv

e4:
	$(PYTHON) experiments/e4_run.py --config configs/e1_perstep.yaml
	$(PYTHON) analysis/tables.py --input data/runs/e4.jsonl --prefix e4_

e5:
	$(PYTHON) analysis/e5_followups.py

e6:
	$(PYTHON) experiments/e6_prompt_ablation.py --config configs/e6_prompt_ablation.yaml
	$(PYTHON) analysis/e6_prompt_ablation.py

tables:
	$(PYTHON) analysis/tables.py --input data/runs/e1.jsonl

figs:
	$(PYTHON) analysis/figures.py

clean-results:
	$(PYTHON) -c "from pathlib import Path; [p.unlink() for p in Path('data/runs').glob('*.jsonl')]"
