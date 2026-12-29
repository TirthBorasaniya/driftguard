# DriftGuard Makefile. All caches stay inside the repository (.cache, .tmp, .kube).

SHELL := /bin/bash
export UV_CACHE_DIR := $(CURDIR)/.cache/uv
export UV_PYTHON_INSTALL_DIR := $(CURDIR)/.cache/uv-python
# a shell that was set up for another project must not make uv install into the environment there
export UV_PROJECT_ENVIRONMENT := $(CURDIR)/.venv
export MPLCONFIGDIR := $(CURDIR)/.cache/matplotlib
export npm_config_cache := $(CURDIR)/.cache/npm
export PYTHONPATH := $(CURDIR)/src
# the application image runs as the host user, so bind-mounted results/ and data/ stay writable
export HOST_UID ?= $(shell id -u)
export HOST_GID ?= $(shell id -g)
UV := uv
PY := $(UV) run python

.PHONY: setup lint format test results results-check clean

setup:
	$(UV) python install 3.11
	$(UV) sync --frozen --python 3.11
	$(MAKE) env

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

test:
	$(UV) run pytest

results:
	$(PY) scripts/render_results.py

results-check:
	$(PY) scripts/render_results.py --check

clean:
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	rm -rf .pytest_cache .ruff_cache .tmp/pytest

.PHONY: web web-check web-demo api-types

web/node_modules: web/package-lock.json
	cd web && npm ci --ignore-scripts
	@touch web/node_modules

# the review screen for a review service outside Docker; the image builds its own
web: web/node_modules
	cd web && npm run build

web-check: web/node_modules
	cd web && npm run check && npm test

# the public demo on this machine, at the address that it prints
web-demo: web/node_modules
	cd web && npm run demo

api-types:
	$(PY) scripts/generate_api_types.py

.PHONY: download-cicids schemas schemas-check eval-e1 producer

download-cicids:
	$(PY) scripts/download_cicids2017_improved.py

schemas:
	$(PY) scripts/generate_avro_schemas.py

schemas-check:
	$(PY) scripts/generate_avro_schemas.py --check

eval-e1:
	$(PY) scripts/eval_e1.py
	$(PY) scripts/render_results.py

producer:
	$(PY) -m driftguard.producer.replay

.PHONY: up down logs bootstrap bootstrap-synthetic fit-gx-bounds test-integration docker-test replay

up: env
	./scripts/check_stack_free.sh compose
	@mkdir -p data/raw data/processed results
	@test -f data/raw/cicids2017_improved/monday.csv || $(MAKE) download-cicids
	@test -f configs/data/cicids2017_gx_bounds.json || $(MAKE) fit-gx-bounds
	docker compose up -d --build --wait

down:
	docker compose --profile replay --profile tools down

logs:
	docker compose logs -f --tail=200

bootstrap:
	docker compose run --rm bootstrap python scripts/bootstrap.py --dataset $(or $(DATASET),cicids2017)

bootstrap-synthetic:
	docker compose run --rm bootstrap python scripts/bootstrap.py --source synthetic

fit-gx-bounds:
	$(PY) scripts/fit_gx_bounds.py --dataset $(or $(DATASET),cicids2017)

test-integration:
	$(UV) run pytest -m integration $(or $(TESTS),tests/integration)

# deletes the data of the stack, starts it again with a first model from synthetic traffic, and runs
# every test that needs it; the logs stay in logs/docker-test
docker-test: env
	./scripts/check_stack_free.sh compose
	@mkdir -p data/raw data/processed results
	$(PY) scripts/docker_test.py

replay:
	docker compose run --rm producer python -m driftguard.producer.replay $(ARGS)

.PHONY: benchmark-drift

benchmark-drift:
	$(PY) scripts/benchmark_drift.py
	$(PY) scripts/render_results.py

.PHONY: report-gx-percentile

report-gx-percentile:
	$(PY) scripts/report_gx_percentile_windows.py

.PHONY: eval-e5 rollback test-e2e

eval-e5:
	$(PY) scripts/eval_e5.py
	$(PY) scripts/render_results.py

rollback:
	@test -n "$(DATASET)" || (echo "usage: make rollback DATASET=cicids2017" && exit 1)
	$(PY) scripts/rollback.py --dataset $(DATASET)

test-e2e:
	$(UV) run pytest -m e2e tests/e2e

.PHONY: loadtest benchmark-onnx dashboards dashboards-check benchmark eval

loadtest:
	$(PY) scripts/loadtest.py
	$(PY) scripts/render_results.py

benchmark-onnx:
	$(PY) scripts/benchmark_onnx.py
	$(PY) scripts/render_results.py

dashboards:
	$(PY) scripts/build_dashboards.py

dashboards-check:
	$(PY) scripts/build_dashboards.py --check

benchmark: benchmark-drift benchmark-onnx

eval: eval-e1 eval-e5

.PHONY: download-kyoto download-wikipedia

download-kyoto:
	$(PY) scripts/download_kyoto_anoshift.py

download-wikipedia:
	$(PY) scripts/download_wikipedia.py

.PHONY: eval-e4

eval-e4:
	./scripts/check_stack_free.sh compose
	$(PY) scripts/eval_e4.py
	$(PY) scripts/render_results.py

.PHONY: eval-e6-tune eval-e6 eval-e7 eval-e8 eval-e8-diagnostic eval-e9 eval-e10
.PHONY: eval-e11-rehearsal eval-e11

eval-e6-tune:
	$(PY) scripts/eval_e6.py --stage tune

eval-e7:
	$(PY) scripts/eval_e7.py
	$(PY) scripts/render_results.py

eval-e6:
	$(PY) scripts/eval_e6.py --stage final
	$(PY) scripts/render_results.py

eval-e8:
	$(PY) scripts/eval_e8.py --stage test
	$(PY) scripts/render_results.py

eval-e8-diagnostic:
	$(PY) scripts/eval_e8.py --stage diagnostic
	$(PY) scripts/render_results.py

# one math thread per worker; the days are those of `make download-cicids`
eval-e9:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PY) scripts/eval_e9.py
	$(PY) scripts/render_results.py

eval-e10:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PY) scripts/eval_e10.py
	$(PY) scripts/render_results.py

# the second line asks Wikimedia's public service for its own scores of a sample of the edits
eval-e11-rehearsal:
	$(PY) scripts/eval_e11.py --stage rehearsal
	$(PY) scripts/eval_e11.py --stage rehearsal --o-scores
	$(PY) scripts/render_results.py

# runs once, and only with ARGS=--o-open-the-test-years
eval-e11:
	$(PY) scripts/eval_e11.py --stage test $(ARGS)
	$(PY) scripts/eval_e11.py --stage test --o-scores
	$(PY) scripts/render_results.py

.PHONY: k8s-up k8s-down loadtest-k8s k8s-validate chart-files

HELM ?= $(if $(wildcard .cache/bin/helm),.cache/bin/helm,helm)
KUBECONFORM ?= $(if $(wildcard .cache/bin/kubeconform),.cache/bin/kubeconform,kubeconform)

k8s-up:
	./scripts/k8s_up.sh

k8s-down:
	./scripts/k8s_down.sh

loadtest-k8s:
	$(PY) scripts/loadtest_k8s.py
	$(PY) scripts/render_results.py

chart-files:
	$(PY) scripts/sync_chart_files.py

# operator namespace and version come from k8s_up.sh so validation renders what the install uses
STRIMZI_VERSION := $(shell sed -n 's/^STRIMZI_VERSION=//p' scripts/k8s_up.sh)
STRIMZI_NAMESPACE := $(shell sed -n 's/^STRIMZI_NAMESPACE=//p' scripts/k8s_up.sh)
APP_NAMESPACE := $(shell sed -n 's/^APP_NAMESPACE=//p' scripts/k8s_up.sh)

k8s-validate:
	$(PY) scripts/sync_chart_files.py --check
	$(HELM) repo add strimzi https://strimzi.io/charts/ --force-update
	$(HELM) template strimzi strimzi/strimzi-kafka-operator --version $(STRIMZI_VERSION) \
		--namespace $(STRIMZI_NAMESPACE) --set watchNamespaces="{$(APP_NAMESPACE)}" \
		| $(PY) scripts/check_duplicate_resources.py
	$(HELM) lint deploy/k8s/charts/driftguard --set secrets.adminToken=x --set secrets.ipHashSalt=y
	$(HELM) template driftguard deploy/k8s/charts/driftguard -f deploy/k8s/values-kind.yaml \
		--set secrets.adminToken=x --set secrets.ipHashSalt=y > .tmp/rendered.yaml
	$(KUBECONFORM) -strict -summary -kubernetes-version 1.31.0 \
		-schema-location default \
		-schema-location 'https://raw.githubusercontent.com/datreeio/CRDs-catalog/main/{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json' \
		.tmp/rendered.yaml deploy/k8s/strimzi/*.yaml deploy/k8s/keda/*.yaml

.PHONY: demo demo-drift reviews review

demo: bootstrap-synthetic
	$(PY) scripts/demo_break.py $(ARGS)

# the drift-signal strategy: the orchestrator and the training worker restart with it
demo-drift: bootstrap
	RETRAIN_STRATEGY=drift_signals docker compose up -d --wait orchestrator prefect-worker
	$(PY) scripts/demo.py $(ARGS)

reviews:
	$(PY) scripts/review.py

review:
	@test -n "$(GROUP)" -a -n "$(VERDICT)" || \
		(echo "usage: make review GROUP=<id> VERDICT=normal|attack|unsure [QUESTION=1]" && exit 1)
	$(PY) scripts/review.py $(GROUP) $(VERDICT) --question $(or $(QUESTION),1)

.PHONY: accounts account account-remove

accounts:
	docker compose exec reviews python scripts/account.py

# asks for the password; an account that exists gets the new role and password
account:
	@test -n "$(NAME)" -a -n "$(ROLE)" || \
		(echo "usage: make account NAME=<name> ROLE=reviewer|viewer" && exit 1)
	docker compose exec reviews python scripts/account.py $(NAME) --role $(ROLE)

account-remove:
	@test -n "$(NAME)" || (echo "usage: make account-remove NAME=<name>" && exit 1)
	docker compose exec reviews python scripts/account.py $(NAME) --remove

.PHONY: env

env:
	$(PY) scripts/init_env.py
