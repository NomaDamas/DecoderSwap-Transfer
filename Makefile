PYTHON ?= python3
TECTONIC ?= tectonic

RESULT ?= research/team_transfer/results/raw_results_v5_auditable_noonehot.json
SEQ_CAMPAIGN ?= research/team_transfer/results/local_sequential_campaign_20260712
SEQ_ANALYSIS ?= research/team_transfer/results/sequential_analysis_20260712.json
SAME_ARCH_RUN ?= research/team_transfer/results/same_architecture_transfer_20260713.json
SAME_ARCH_ANALYSIS ?= research/team_transfer/results/same_architecture_transfer_analysis_20260713.json

PY_ENV = PYTHONPATH=.
PAPER_ENV = env HOME=/private/tmp MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/mpl-cache XDG_CACHE_HOME=/private/tmp/xdg-cache

.PHONY: setup test analyze-retained figures paper paper-iclr paper-builds \
	paper-harness-sample paper-harness-prompts paper-harness-validate \
	paper-harness-review reproduce-main secret-scan manifest manifest-check \
	verify

setup:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PY_ENV) $(PYTHON) -m pytest -o addopts='' -p no:rerunfailures \
		research/team_transfer/test_benchmark.py \
		research/team_transfer/test_sequential_transfer.py \
		paper_harness/test_harness.py -q

analyze-retained:
	$(PAPER_ENV) $(PY_ENV) $(PYTHON) -m research.team_transfer.analyze_v2
	$(PY_ENV) $(PYTHON) -m research.team_transfer.analyze_sequential \
		--campaign-dir $(SEQ_CAMPAIGN) --output $(SEQ_ANALYSIS)
	$(PY_ENV) $(PYTHON) -m research.team_transfer.analyze_same_architecture_transfer \
		--baseline-campaign-dir $(SEQ_CAMPAIGN) \
		--same-architecture-output $(SAME_ARCH_RUN) \
		--output $(SAME_ARCH_ANALYSIS)

figures: analyze-retained

paper:
	cd paper && $(PAPER_ENV) $(TECTONIC) -C main.tex --keep-logs

paper-iclr:
	cd paper_iclr && $(PAPER_ENV) $(TECTONIC) -C main.tex --keep-logs

paper-builds: paper paper-iclr

paper-harness-sample:
	$(PY_ENV) $(PYTHON) -m paper_harness.harness sample --count 6

paper-harness-prompts:
	$(PY_ENV) $(PYTHON) -m paper_harness.harness prompts --apply-edits

paper-harness-validate:
	$(PY_ENV) $(PYTHON) -m paper_harness.harness validate

paper-harness-review:
	$(PY_ENV) $(PYTHON) -m paper_harness.harness review --apply-edits

reproduce-main:
	$(PY_ENV) bash research/team_transfer/reproduce.sh

secret-scan:
	$(PYTHON) scripts/secret_scan.py --json SECRET_SCAN.json

manifest:
	$(PYTHON) scripts/write_artifact_manifest.py --output ARTIFACT_MANIFEST.sha256

manifest-check:
	$(PYTHON) scripts/write_artifact_manifest.py --check ARTIFACT_MANIFEST.sha256

verify: test analyze-retained paper-builds paper-harness-validate secret-scan manifest-check
