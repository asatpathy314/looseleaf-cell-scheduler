PREFIX := $(shell python3 -c "import sys; print(sys.prefix)")

.PHONY: test test-analysis test-server frontend labext lite dev-server serve-lite clean lint-scripts images \
        sched-env sim-test backend-sched-test corpus measure measure-long calibrate train-predictor \
        tune experiments testbed testbed-report validate backend-smoke figures report sched-all

test: test-analysis test-server

test-analysis:
	cd analysis && python3 -m pytest tests/ -q

test-server:
	cd server && python3 -m pytest tests/ -q

frontend:
	cd frontend && pnpm install && pnpm -r build

labext: frontend
	cd frontend/packages/kernel && jupyter labextension build .
	cd frontend/packages/dag && jupyter labextension build .

lite: labext
	mkdir -p $(PREFIX)/share/jupyter/labextensions/@looseleaf
	cp -r frontend/lite/extensions/@looseleaf/* \
	      $(PREFIX)/share/jupyter/labextensions/@looseleaf/
	cd analysis && pip wheel --no-deps -q -w ../frontend/lite/files/wheels .
	cd frontend/lite && jupyter lite build && python3 inject_config.py

dev-server:
	cd server && PYTHONPATH=src python3 -m uvicorn \
	    looseleaf_jupyter_server.app:app --port 8998 --reload

serve-lite:
	cd frontend/lite/_output && python3 -m http.server 8997

clean:
	rm -rf frontend/lite/_output frontend/packages/*/lib \
	       frontend/packages/*/tsconfig.tsbuildinfo

# Lint every bringup/ops shell script. shellcheck catches the class of
# bug that has bitten these scripts before (unexported local variables
# clobbering canonical env, unquoted expansions, dead assignments).
# Gated at error severity for now; pre-existing warnings are cleaned up
# in the flag-day sweep batch. Install: `pip install shellcheck-py`.
lint-scripts:
	shellcheck -S error -x backend/scripts/bringup/*.sh backend/scripts/sessions.sh

# Build the worker images (looseleaf-zygote / looseleaf-cpu-worker),
# tagged :g<gitsha> + :latest. See scripts/bringup/build_images.sh.
images:
	bash backend/scripts/bringup/build_images.sh

# --- cell-level GPU scheduling study (sim/, gpu/, testbed/, eval/, report/) ---
# Everything runs in the `looseleaf` conda env (Python 3.11, torch cu118):
#   make sched-env     create it          make sched-all    the whole pipeline
SCHED_PY ?= python

sched-env:
	conda create -n looseleaf python=3.11 -y
	conda run -n looseleaf python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
	conda run -n looseleaf python -m pip install "numpy==1.26.4" pandas matplotlib scikit-learn \
	    "pytest~=8.3" "pytest-asyncio~=0.26" "pytest-timeout~=2.3" nvidia-ml-py "fakeredis[lua]" redis \
	    httpx cloudpickle "msgspec>=0.20.0" fastapi pydantic uvicorn starlette "IPython>=8.20" \
	    matplotlib-inline pyflakes
	conda run -n looseleaf python -m pip install -e sim
	conda run -n looseleaf python -m pip install -e backend --no-deps

sim-test:
	cd sim && $(SCHED_PY) -m pytest -q
	$(SCHED_PY) -m pytest -q testbed/test_realtime.py

# backend/tests/conftest.py needs Linux (fcntl); these files run anywhere:
backend-sched-test:
	cd backend && LOOSELEAF_HOST_ID=local $(SCHED_PY) -m pytest -q --noconftest -p no:cacheprovider \
	    tests/test_admission.py tests/test_gpu_pool.py tests/test_reserved_eviction.py \
	    tests/test_placement_orchestrate.py tests/test_cluster_config.py tests/test_session_routes.py \
	    tests/test_host_registry.py tests/test_liveness.py

corpus:
	$(SCHED_PY) -m gpu.corpus --out data/corpus.jsonl

measure:            # ~20 min on a GTX 1650 SUPER
	$(SCHED_PY) -m gpu.measure --corpus data/corpus.jsonl --out data/cells.jsonl

measure-long:       # one long variant per template, ~25 min
	$(SCHED_PY) -m gpu.corpus --long-from data/cells.jsonl --corpus data/corpus.jsonl --out data/corpus_long.jsonl
	$(SCHED_PY) -m gpu.measure --corpus data/corpus_long.jsonl --out data/cells.jsonl --timeout 200

calibrate:
	$(SCHED_PY) -m gpu.calibrate --out data/calibration.json

train-predictor:
	$(SCHED_PY) -m gpu.train_predictor

tune:
	$(SCHED_PY) eval/run_experiments.py tune_aware tune_cap tune_fair diag_aware_v1

experiments:
	$(SCHED_PY) eval/run_experiments.py

testbed:            # ~2 h of real GPU time
	$(SCHED_PY) eval/run_testbed.py

testbed-report:
	$(SCHED_PY) -m testbed.report --all

validate:
	$(SCHED_PY) eval/e9_validate.py

backend-smoke:
	$(SCHED_PY) eval/e10_backend_smoke.py

figures:
	$(SCHED_PY) eval/make_figures.py

report:
	$(SCHED_PY) eval/build_report.py

sched-all: corpus measure measure-long calibrate train-predictor tune experiments testbed testbed-report \
           validate backend-smoke figures report
