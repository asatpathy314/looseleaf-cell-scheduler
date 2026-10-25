PREFIX := $(shell python3 -c "import sys; print(sys.prefix)")

.PHONY: test test-analysis test-server frontend labext lite dev-server serve-lite clean lint-scripts images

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
