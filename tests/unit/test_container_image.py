"""Static checks of the application image and Compose wiring (no container runtime needed)."""

import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml
from prefect.settings.models.server.root import ServerSettings

from driftguard.decisions.api import PAGE

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = (ROOT / "docker" / "app.Dockerfile").read_text()
SERVICES = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
DEFAULT_UID = 10001
# stand-ins for the commands of the step that creates the service user. The base image has a group
# with id 20 (dialout), which is also the group of every macOS user
COMMANDS = """
echo dialout:x:20: > groups
uv() { :; }
mkdir() { :; }
getent() { grep "^[^:]*:x:$2:" groups; }
groupadd() { echo "$3:x:$2:" >> groups; }
useradd() { getent group "$5" > /dev/null && echo "$6:x:$3:$5" > users; }
id_of() { case "$1" in *[!0-9]*) grep "^$1:" "$2" | cut -d: -f3 ;; *) echo "$1" ;; esac; }
chown() {
    uid=$(id_of "${2%%:*}" users) gid=$(id_of "${2#*:}" groups)
    [ "$uid" ] && [ "$gid" ] || { echo "chown: invalid owner: $2" >&2; return 1; }
    echo "$uid:$gid $3" > owner
}
"""


def create_user(folder, uid, gid):
    """Run the image's own command for the service user with these ids, without an image."""
    lines = DOCKERFILE.replace("\\\n", " ").splitlines()
    step = next(line for line in lines if line.startswith("RUN ") and "useradd" in line)
    return subprocess.run(
        ["sh", "-c", COMMANDS + step.removeprefix("RUN ")],
        cwd=folder,
        env={"PATH": "/usr/bin:/bin", "APP_UID": str(uid), "APP_GID": str(gid)},
        capture_output=True,
        text=True,
    )


def test_service_user_takes_the_host_uid_and_gid_through_build_args():
    """Regression: the fixed uid 10001 could not write the host-owned bind mount ./results on a
    Linux runner (PermissionError on /app/results/promotions.jsonl)."""
    assert re.search(rf"^ARG APP_UID={DEFAULT_UID}$", DOCKERFILE, re.M)
    assert re.search(rf"^ARG APP_GID={DEFAULT_UID}$", DOCKERFILE, re.M)
    assert '--uid "${APP_UID}"' in DOCKERFILE and '--gid "${APP_GID}"' in DOCKERFILE
    assert "--uid 10001" not in DOCKERFILE
    builds = [service["build"] for service in SERVICES.values() if "build" in service]
    ids = {"APP_UID": "${HOST_UID:-10001}", "APP_GID": "${HOST_GID:-10001}"}
    assert builds and all(build["args"] == ids for build in builds)


@pytest.mark.parametrize(("uid", "gid"), [(501, 20), (1001, 1001), (DEFAULT_UID, DEFAULT_UID)])
def test_the_service_user_owns_the_application_with_every_host_id(tmp_path, uid, gid):
    """
    Regression: the image can have a group with the host's gid under another name, as on macOS. No
    group is created then, and `chown driftguard:driftguard` ended the build.
    """
    done = create_user(tmp_path, uid, gid)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "users").read_text() == f"driftguard:x:{uid}:{gid}\n"
    assert (tmp_path / "owner").read_text() == f"{uid}:{gid} /app\n"


def test_one_service_builds_the_image_that_all_of_them_run():
    """
    Regression: every service had a build section for the same tag. `docker compose up --build`
    builds in parallel, and the second build to finish failed because the image existed.
    """
    builders = [name for name, service in SERVICES.items() if "build" in service]
    image = SERVICES[builders[0]]["image"]
    users = [service for service in SERVICES.values() if service["image"] == image]
    assert len(builders) == 1 and len(users) > 1
    # no registry has this image; without it a service has to fail instead of asking for one
    assert all(service.get("pull_policy") == "never" for service in users)


def test_no_permission_is_widened():
    for path in (
        ROOT / "docker" / "app.Dockerfile",
        ROOT / "docker-compose.yml",
        ROOT / "Makefile",
        ROOT / ".github" / "workflows" / "integration.yml",
    ):
        text = path.read_text()
        assert not re.search(r"chmod\s+(-R\s+)?(0?777|0?666|a\+[rwx]*w|o\+[rwx]*w)", text), path
    assert "privileged" not in (ROOT / "docker-compose.yml").read_text()


def test_build_context_allows_exactly_what_the_image_copies():
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    rules = [line for line in lines if line and not line.startswith("#")]
    copies = re.findall(r"^COPY (?!--from)(.+)$", DOCKERFILE, re.M)
    sources = {source.split("/")[0] for copy in copies for source in copy.split()[:-1]}
    assert rules[0] == "*" and {rule[1:] for rule in rules if rule.startswith("!")} == sources
    assert "**/.*" in rules  # hidden files never enter the image, at any depth
    # what somebody has installed or built on another system stays out, and so does the public demo
    assert {"web/node_modules", "web/dist", "web/demo"} <= set(rules)


def _workflow(name):
    return yaml.safe_load((ROOT / ".github" / "workflows" / f"{name}.yml").read_text())


def test_the_review_screen_is_built_with_the_node_that_tests_it():
    """In the image and for the demo, and without letting a package run its own scripts."""
    (version,) = re.findall(r"^FROM node:([\d.]+)-", DOCKERFILE, re.M)
    jobs = _workflow("ci")["jobs"]["review-screen"], _workflow("demo")["jobs"]["build"]
    steps = [step for job in jobs for step in job["steps"]]
    setups = [step["with"] for step in steps if "setup-node" in step.get("uses", "")]
    assert [setup["node-version"] for setup in setups] == [version, version]
    commands = "\n".join([DOCKERFILE, *(step.get("run", "") for step in steps)])
    installs = re.findall(r"npm (?:ci|install).*", commands)
    assert len(installs) == 3 and all("--ignore-scripts" in line for line in installs)
    # where the review service looks for the page
    assert "COPY --from=web /web/dist ./web/dist" in DOCKERFILE
    assert PAGE == ROOT / "web" / "dist"


def test_the_demo_is_published_from_main_and_only_by_the_job_that_may():
    workflow = _workflow("demo")
    build, publish = workflow["jobs"]["build"], workflow["jobs"]["publish"]
    # YAML reads the key `on` as true
    assert workflow[True]["push"]["branches"] == ["main"]
    assert workflow["permissions"] == {"contents": "read"} and "permissions" not in build
    assert publish["permissions"] == {"pages": "write", "id-token": "write"}
    assert publish["needs"] == "build" and all("run" not in step for step in publish["steps"])
    assert build["steps"][-1]["with"] == {"path": "web/demo/dist"}


def test_every_package_of_the_review_screen_is_pinned():
    package = json.loads((ROOT / "web" / "package.json").read_text())
    versions = {**package["dependencies"], **package["devDependencies"]}
    assert versions and all(re.fullmatch(r"\d+\.\d+\.\d+", v) for v in versions.values())
    lock = json.loads((ROOT / "web" / "package-lock.json").read_text())["packages"]
    loaded = [entry for name, entry in lock.items() if name]
    assert all(entry["resolved"].startswith("https://registry.npmjs.org/") for entry in loaded)
    assert all(entry["integrity"].startswith("sha512-") for entry in loaded)


@pytest.mark.parametrize(("uid", "gid"), [(0, 0), (0, 1001), (1001, 0)])
def test_root_uid_is_refused_at_build_time(tmp_path, uid, gid):
    done = create_user(tmp_path, uid, gid)
    assert done.returncode != 0 and "must not be 0" in done.stderr
    assert not (tmp_path / "users").exists()


def test_kubernetes_chart_runs_as_the_image_default_uid():
    helpers = (
        ROOT / "deploy" / "k8s" / "charts" / "driftguard" / "templates" / "_helpers.tpl"
    ).read_text()
    assert f"runAsUser: {DEFAULT_UID}" in helpers and f"fsGroup: {DEFAULT_UID}" in helpers


def test_git_python_refresh_is_quiet_in_the_image():
    assert re.search(r"^ENV GIT_PYTHON_REFRESH=quiet", DOCKERFILE, re.M)


def test_onnx_runtime_reports_nothing_from_the_image():
    assert re.search(r"^\s+ORT_DISABLE_TELEMETRY=1\b", DOCKERFILE, re.M)


def test_prefect_and_grafana_report_nothing_about_their_use(monkeypatch):
    """Both send reports to their makers by default, in the Compose stack and in the cluster."""
    prefect, grafana = "PREFECT_SERVER_ANALYTICS_ENABLED", "GF_ANALYTICS_REPORTING_ENABLED"
    assert SERVICES["prefect-server"]["environment"].get(prefect) == "false"
    assert SERVICES["grafana"]["environment"].get(grafana) == "false"
    k8s = ROOT / "deploy" / "k8s"
    chart = (k8s / "charts" / "driftguard" / "templates" / "third-party.yaml").read_text()
    assert f'{{name: {prefect}, value: "false"}}' in chart
    values = yaml.safe_load((k8s / "kube-prometheus-values.yaml").read_text())
    assert values["grafana"].get("env") == {grafana: "false"}
    # the server of this version knows the variable, and its reports are on without it
    monkeypatch.delenv(prefect, raising=False)
    assert ServerSettings().analytics_enabled
    monkeypatch.setenv(prefect, "false")
    assert not ServerSettings().analytics_enabled


def test_integration_workflow_exports_the_runner_ids_and_stays_manual():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "integration.yml").read_text())
    steps = workflow["jobs"]["compose"]["steps"]
    names = [step.get("name", "") for step in steps]
    export = next(s for s in steps if s.get("name") == "Run the containers as the runner user")
    assert "HOST_UID=$(id -u)" in export["run"] and "HOST_GID=$(id -g)" in export["run"]
    assert "mkdir -p data/raw data/processed results" in export["run"]
    assert names.index(export["name"]) < names.index("Start the stack")
    assert set(workflow.get("on", workflow.get(True))) == {"workflow_dispatch"}


def test_make_exports_the_current_user_ids():
    makefile = (ROOT / "Makefile").read_text()
    assert "export HOST_UID ?= $(shell id -u)" in makefile
    assert "export HOST_GID ?= $(shell id -g)" in makefile


def test_make_uses_the_environment_of_this_checkout():
    """Regression: with another project's `UV_PROJECT_ENVIRONMENT`, make replaced that one."""
    makefile = (ROOT / "Makefile").read_text()
    assert re.search(r"^export UV_PROJECT_ENVIRONMENT := \$\(CURDIR\)/\.venv$", makefile, re.M)
