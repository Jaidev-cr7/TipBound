PYTHON := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: setup check-gcp inspect-schema dry-run extract validate-data train evaluate evaluate-aci serve frontend test

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .
	cd frontend && npm install

check-gcp:
	$(PYTHON) scripts/check_gcp.py

inspect-schema:
	$(PYTHON) scripts/inspect_ethereum_schema.py

dry-run:
	$(PYTHON) scripts/extract_ethereum.py --dry-run

extract:
	$(PYTHON) scripts/extract_ethereum.py

validate-data:
	$(PYTHON) scripts/validate_ethereum_data.py

train:
	$(PYTHON) scripts/train_models.py

evaluate:
	$(PYTHON) scripts/evaluate_models.py

evaluate-aci:
	$(PYTHON) scripts/evaluate_adaptive_calibration.py

serve:
	$(PYTHON) -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

frontend:
	cd frontend && npm run dev

test:
	$(PYTHON) -m pytest -q
