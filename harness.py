"""Crystal relaxation harness — configures the RLM agent for crystal tasks.

The harness declares how the RLM agent binary is installed, what system
prompt it receives, and how many turns it is allowed.

Usage::

    from harness import crystal_relaxation_harness
    from taskset import make_crystal_taskset
    from verifiers.envs.experimental.composable import ComposableEnv

    taskset = make_crystal_taskset(max_examples=100)
    harness = crystal_relaxation_harness(max_turns=10)
    env = ComposableEnv(taskset=taskset, harness=harness)
"""

from __future__ import annotations

import shlex

# Python 3.14 compatibility: verifiers currently imports Traversable from
# importlib.abc, where it was removed. Re-export it from importlib.resources.abc.
import importlib.abc as _importlib_abc
from importlib.resources.abc import Traversable as _ResourcesTraversable

if not hasattr(_importlib_abc, "Traversable"):
    _importlib_abc.Traversable = _ResourcesTraversable  # type: ignore[attr-defined]

from verifiers.envs.experimental.composable import Harness
from verifiers.envs.experimental.composable.harnesses.rlm import (
    DEFAULT_RLM_BRANCH,
    DEFAULT_RLM_REPO_URL,
    build_install_script,
)

# ── Defaults ─────────────────────────────────────────────────────────────

DEFAULT_MAX_TURNS = 10
DEFAULT_WORKDIR = "/task"
DEFAULT_INSTRUCTION_PATH = "/task/instruction.md"
SKILLS_PATH = "/task/rlm-skills"
DEFAULT_SANDBOX_PYTHON_DEPS = "numpy pymatgen ase fastapi uvicorn chgnet torch huggingface_hub"

SYSTEM_PROMPT = """\
You are a computational materials scientist specialising in crystal structure relaxation.

## Your task
You are given an unrelaxed crystal structure in CIF format at:
    /task/inputs/unrelaxed.cif

Your goal is to manually derive a physically reasonable, relaxed version of that
structure from the original CIF text and write it to /task/final.cif.
Do not call an external relaxation service; edit/rewrite the CIF yourself.
Infer composition and spacegroup directly from /task/inputs/unrelaxed.cif.

## Workflow
1. Read and analyse the unrelaxed structure.
2. Manually rewrite a new CIF by adjusting atomic positions and/or lattice
    parameters to reduce strain and improve physical plausibility.
3. Write your proposed structure to /task/proposed_structure.cif.
4. Run the structure checker to get feedback:
    import sys, subprocess
    subprocess.run([sys.executable, "/task/rlm-skills/check_structure.py", "/task/proposed_structure.cif"], check=False)
5. If there are issues, fix them and repeat from step 3.
6. Once the checker reports no issues, copy your final structure:
       cp /task/proposed_structure.cif /task/final.cif

## Tools available
- Full Python environment with standard library.
- `check_structure.py` at /task/rlm-skills/check_structure.py
    Returns JSON with keys including valid, issues, warnings, reward_breakdown,
    and feedback.

## Output
Your final relaxed CIF **must** be written to /task/final.cif before you finish.
The answer you provide in your final message must be ONLY the full CIF content:
- Start with `data_...`
- Include cell + atom-site sections
- No explanations or surrounding text
"""


# ── Run command ───────────────────────────────────────────────────────────


def _build_run_command(
    instruction_path: str,
    workdir: str,
    max_turns: int,
) -> str:
    script = """\
set -eo pipefail
export PATH="$HOME/.local/bin:$PATH"
export RLM_MODEL=$OPENAI_MODEL
export OPENAI_API_KEY=intercepted
export RLM_MAX_TURNS=__MAX_TURNS__
export CRYSTAL_ENERGY_SERVER_HOST="${CRYSTAL_ENERGY_SERVER_HOST:-0.0.0.0}"
export CRYSTAL_ENERGY_SERVER_PORT="${CRYSTAL_ENERGY_SERVER_PORT:-8000}"
export CRYSTAL_ENERGY_SERVER_URL="${CRYSTAL_ENERGY_SERVER_URL:-http://127.0.0.1:${CRYSTAL_ENERGY_SERVER_PORT}}"
export CHGNET_PATH="${CHGNET_PATH:-/task/rlm-skills/fine_tuned_chgnet_model.pth}"
cd "__WORKDIR__"

# Resolve kernel python provisioned in post_install_script.
KERNEL_PYTHON=""
if [ -f /tmp/rlm-kernel-python ]; then
    KERNEL_PYTHON="$(cat /tmp/rlm-kernel-python)"
elif [ -x .venv/bin/python3 ]; then
    KERNEL_PYTHON="$(pwd)/.venv/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
    KERNEL_PYTHON="$(command -v python3)"
fi

if [ -z "$KERNEL_PYTHON" ]; then
    echo "No Python interpreter available for RLM kernel" >&2
    exit 1
fi

RLM_TOOL_PYTHON=""
if [ -f /tmp/rlm-tool-python ]; then
    RLM_TOOL_PYTHON="$(cat /tmp/rlm-tool-python)"
fi
if [ -z "$RLM_TOOL_PYTHON" ] && command -v rlm >/dev/null 2>&1; then
    RLM_TOOL_PYTHON="$($KERNEL_PYTHON - <<'PY'
import shutil
from pathlib import Path

rlm_bin = shutil.which("rlm")
if not rlm_bin:
    print("")
else:
    print(str((Path(rlm_bin).resolve().parent / "python")))
PY
)"
fi

echo "SETUP_STAGE_RUNTIME_KERNEL_RESOLVED"

# Ensure runtime deps exist in the exact interpreter used by tools.
PYVER=$($KERNEL_PYTHON -c "import sys; print(sys.version_info[:2] >= (3,10))" 2>/dev/null || true)
if [ "$PYVER" = "True" ]; then
    IPYKERNEL="ipykernel"
else
    IPYKERNEL="ipykernel<7"
fi
$KERNEL_PYTHON -m pip install -q --no-cache-dir --upgrade pip
$KERNEL_PYTHON -m pip install -q --no-cache-dir "$IPYKERNEL" nest_asyncio numpy pymatgen ase fastapi uvicorn chgnet torch huggingface_hub
$KERNEL_PYTHON -c "import numpy, pymatgen, ase, fastapi, uvicorn, chgnet, torch, huggingface_hub" >/dev/null

if [ -n "$RLM_TOOL_PYTHON" ] && [ -x "$RLM_TOOL_PYTHON" ]; then
    uv pip install -q --python "$RLM_TOOL_PYTHON" ipykernel nest_asyncio numpy pymatgen ase fastapi uvicorn chgnet torch huggingface_hub
    $RLM_TOOL_PYTHON -c "import numpy, pymatgen, ase, fastapi, uvicorn, chgnet, torch, huggingface_hub" >/dev/null
fi

echo "SETUP_STAGE_RUNTIME_IMPORTS_OK"

# Force python/python3 shell calls to use the same interpreter.
mkdir -p /tmp/rlm-bin
printf '#!/usr/bin/env bash\nexec "%s" "$@"\n' "$KERNEL_PYTHON" >/tmp/rlm-bin/python
chmod +x /tmp/rlm-bin/python
ln -sf /tmp/rlm-bin/python /tmp/rlm-bin/python3
export PATH="/tmp/rlm-bin:$PATH"

export RLM_KERNEL_PYTHON="$KERNEL_PYTHON"

# Write runtime diagnostics so eval artifacts can explain interpreter/package state.
$RLM_KERNEL_PYTHON - <<'PY'
import json
import os
import shutil
import subprocess
import sys


def _safe_cmd(*args):
    try:
        out = subprocess.check_output(list(args), stderr=subprocess.STDOUT, text=True)
        return out.strip()
    except Exception as exc:  # pragma: no cover - defensive diagnostics path
        return f"ERR:{type(exc).__name__}:{exc}"


payload = {
    "stage": "runtime",
    "server_url": os.environ.get("CRYSTAL_ENERGY_SERVER_URL", ""),
    "kernel_python": os.environ.get("RLM_KERNEL_PYTHON", ""),
    "rlm_tool_python": os.environ.get("RLM_TOOL_PYTHON", ""),
    "sys_executable_kernel": sys.executable,
    "python_path": shutil.which("python") or "",
    "python3_path": shutil.which("python3") or "",
    "python_version": _safe_cmd(sys.executable, "-V"),
    "pip_version": _safe_cmd(sys.executable, "-m", "pip", "--version"),
    "wrapper_imports": {},
}

for mod in ("numpy", "pymatgen", "ase", "fastapi", "uvicorn", "chgnet", "torch", "huggingface_hub"):
    try:
        imported = __import__(mod)
        payload["wrapper_imports"][mod] = getattr(imported, "__version__", "ok")
    except Exception as exc:
        payload["wrapper_imports"][mod] = f"ERR:{type(exc).__name__}:{exc}"
        raise

with open("/tmp/crystal_setup_runtime.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, sort_keys=True)

print("SETUP_STAGE_RUNTIME_REPORT_WRITTEN")
PY

if [ -n "$RLM_TOOL_PYTHON" ] && [ -x "$RLM_TOOL_PYTHON" ]; then
    export RLM_TOOL_PYTHON
    $RLM_TOOL_PYTHON - <<'PY'
import json
import os
import subprocess


def _safe_cmd(*args):
    try:
        out = subprocess.check_output(list(args), stderr=subprocess.STDOUT, text=True)
        return out.strip()
    except Exception as exc:  # pragma: no cover - diagnostics path
        return f"ERR:{type(exc).__name__}:{exc}"


tool_python = os.environ.get("RLM_TOOL_PYTHON", "")
payload = {
    "stage": "runtime_rlm_tool",
    "server_url": os.environ.get("CRYSTAL_ENERGY_SERVER_URL", ""),
    "tool_python": tool_python,
    "python_version": _safe_cmd(tool_python, "-V") if tool_python else "",
    "pip_version": _safe_cmd(tool_python, "-m", "pip", "--version") if tool_python else "",
    "imports": {},
}

for mod in ("numpy", "pymatgen", "ase", "fastapi", "uvicorn", "chgnet", "torch", "huggingface_hub"):
    try:
        cmd = [tool_python, "-c", f"import {mod}; print(getattr({mod}, '__version__', 'ok'))"]
        payload["imports"][mod] = _safe_cmd(*cmd)
    except Exception as exc:
        payload["imports"][mod] = f"ERR:{type(exc).__name__}:{exc}"

with open("/tmp/crystal_setup_runtime_rlm_tool.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, sort_keys=True)
PY
fi

echo "SETUP_STAGE_RUNTIME_OK"

# Start formation-energy FastAPI server used by check_structure.py.
if [ -f /task/rlm-skills/formation_energy_server.py ]; then
    echo "SETUP_STAGE_SERVER_STARTING url=${CRYSTAL_ENERGY_SERVER_URL} host=${CRYSTAL_ENERGY_SERVER_HOST} port=${CRYSTAL_ENERGY_SERVER_PORT} chgnet_path=${CHGNET_PATH}"
    "$RLM_KERNEL_PYTHON" /task/rlm-skills/formation_energy_server.py >/tmp/formation_energy_server.log 2>&1 &

    # Wait briefly for server readiness.
    for _ in $(seq 1 30); do
        if "$RLM_KERNEL_PYTHON" - <<'PY' >/dev/null 2>&1
import json
import os
import urllib.request
base = os.environ.get("CRYSTAL_ENERGY_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
url = f"{base}/health"
with urllib.request.urlopen(url, timeout=1) as resp:
    data = json.loads(resp.read().decode("utf-8"))
assert data.get("status") == "ok"
PY
        then
            break
        fi
        sleep 1
    done

    if ! "$RLM_KERNEL_PYTHON" - <<'PY' >/dev/null 2>&1
import json
import os
import urllib.request
base = os.environ.get("CRYSTAL_ENERGY_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
url = f"{base}/health"
with urllib.request.urlopen(url, timeout=1) as resp:
    data = json.loads(resp.read().decode("utf-8"))
assert data.get("status") == "ok"
PY
    then
        echo "SETUP_STAGE_SERVER_FAILED" >&2
        tail -n 100 /tmp/formation_energy_server.log >&2 || true
        exit 12
    fi

    echo "SETUP_STAGE_SERVER_HEALTH_PAYLOAD"
    "$RLM_KERNEL_PYTHON" - <<'PY' || true
import json
import os
import urllib.request

base = os.environ.get("CRYSTAL_ENERGY_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
url = f"{base}/health"
with urllib.request.urlopen(url, timeout=2) as resp:
    data = json.loads(resp.read().decode("utf-8"))
print(json.dumps(data, sort_keys=True))
PY

    if [ -n "$RLM_TOOL_PYTHON" ] && [ -x "$RLM_TOOL_PYTHON" ]; then
        if ! "$RLM_TOOL_PYTHON" - <<'PY' >/dev/null 2>&1
import json
import os
import urllib.request
base = os.environ.get("CRYSTAL_ENERGY_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
url = f"{base}/health"
with urllib.request.urlopen(url, timeout=2) as resp:
    data = json.loads(resp.read().decode("utf-8"))
assert data.get("status") == "ok"
PY
        then
            echo "SETUP_STAGE_SERVER_UNREACHABLE_FROM_RLM_TOOL" >&2
            tail -n 100 /tmp/formation_energy_server.log >&2 || true
            exit 13
        fi
    fi

    echo "SETUP_STAGE_SERVER_OK"
    echo "SETUP_STAGE_SERVER_LOG_TAIL"
    tail -n 40 /tmp/formation_energy_server.log || true
fi

mkdir -p /task/outputs || true
cp /tmp/crystal_setup_runtime.json /task/outputs/crystal_setup_runtime.json 2>/dev/null || true
cp /tmp/crystal_setup_runtime_rlm_tool.json /task/outputs/crystal_setup_runtime_rlm_tool.json 2>/dev/null || true
cp /tmp/formation_energy_server.log /task/outputs/formation_energy_server.log 2>/dev/null || true

echo "SETUP_STAGE_RUN_READY"

rlm "$(cat __INSTRUCTION_PATH__)"
"""
    script = script.replace("__MAX_TURNS__", str(max_turns))
    script = script.replace("__WORKDIR__", workdir)
    script = script.replace("__INSTRUCTION_PATH__", shlex.quote(instruction_path))
    return f"bash -lc {shlex.quote(script)}"


def _build_install_script(
    rlm_repo_url: str,
    rlm_branch: str,
    python_deps: str = DEFAULT_SANDBOX_PYTHON_DEPS,
) -> str:
    """Install RLM + create kernel pointer used by run command."""
    base = build_install_script(rlm_repo_url, rlm_branch)
    provision = """\
set -eo pipefail

(python3 -m pip install -q --no-cache-dir --upgrade pip || python -m pip install -q --no-cache-dir --upgrade pip)

KERNEL_PYTHON=""
if [ -x /testbed/.venv/bin/python3 ]; then
    KERNEL_PYTHON="/testbed/.venv/bin/python3"
elif [ -x /task/.venv/bin/python3 ]; then
    KERNEL_PYTHON="/task/.venv/bin/python3"
else
    python3 -m venv /tmp/rlm-kernel-venv
    KERNEL_PYTHON="/tmp/rlm-kernel-venv/bin/python"
fi

PYVER=$($KERNEL_PYTHON -c "import sys; print(sys.version_info[:2] >= (3,10))")
if [ "$PYVER" = "True" ]; then
    IPYKERNEL="ipykernel"
else
    IPYKERNEL="ipykernel<7"
fi

$KERNEL_PYTHON -m pip install -q --no-cache-dir --upgrade pip
$KERNEL_PYTHON -m pip install -q --no-cache-dir "$IPYKERNEL" nest_asyncio __PY_DEPS__

RLM_TOOL_PYTHON="$($KERNEL_PYTHON - <<'PY'
import shutil
from pathlib import Path

rlm_bin = shutil.which("rlm")
if not rlm_bin:
    print("")
else:
    print(str((Path(rlm_bin).resolve().parent / "python")))
PY
)"

if [ -n "$RLM_TOOL_PYTHON" ] && [ -x "$RLM_TOOL_PYTHON" ]; then
    uv pip install -q --python "$RLM_TOOL_PYTHON" ipykernel nest_asyncio __PY_DEPS__
    $RLM_TOOL_PYTHON -c "import numpy, pymatgen, ase, fastapi, uvicorn, chgnet, torch, huggingface_hub" >/dev/null
    echo "$RLM_TOOL_PYTHON" > /tmp/rlm-tool-python
fi

echo "SETUP_STAGE_INSTALL_DEPS_DONE"

$KERNEL_PYTHON - <<'PY'
import json
import subprocess
import sys


def _safe_cmd(*args):
    try:
        out = subprocess.check_output(list(args), stderr=subprocess.STDOUT, text=True)
        return out.strip()
    except Exception as exc:  # pragma: no cover - defensive diagnostics path
        return f"ERR:{type(exc).__name__}:{exc}"


payload = {
    "stage": "install",
    "kernel_python": sys.executable,
    "rlm_tool_python": "",
    "python_version": _safe_cmd(sys.executable, "-V"),
    "pip_version": _safe_cmd(sys.executable, "-m", "pip", "--version"),
    "imports": {},
}

try:
    with open("/tmp/rlm-tool-python", "r", encoding="utf-8") as f:
        payload["rlm_tool_python"] = f.read().strip()
except OSError:
    pass

for mod in ("numpy", "pymatgen", "ase", "fastapi", "uvicorn", "chgnet", "torch", "huggingface_hub", "ipykernel", "nest_asyncio"):
    try:
        imported = __import__(mod)
        payload["imports"][mod] = getattr(imported, "__version__", "ok")
    except Exception as exc:
        payload["imports"][mod] = f"ERR:{type(exc).__name__}:{exc}"
        raise

with open("/tmp/crystal_setup_install.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, sort_keys=True)

print("SETUP_STAGE_INSTALL_REPORT_WRITTEN")
PY

echo "$KERNEL_PYTHON" > /tmp/rlm-kernel-python
echo "SETUP_STAGE_INSTALL_OK"
"""
    provision = provision.replace("__PY_DEPS__", python_deps)
    return base + " && bash -lc " + shlex.quote(provision)
# ── Harness factory ───────────────────────────────────────────────────────


def crystal_relaxation_harness(
    max_turns: int = DEFAULT_MAX_TURNS,
    workdir: str = DEFAULT_WORKDIR,
    system_prompt: str = SYSTEM_PROMPT,
    rlm_repo_url: str = DEFAULT_RLM_REPO_URL,
    rlm_branch: str = DEFAULT_RLM_BRANCH,
    sandbox_python_deps: str = DEFAULT_SANDBOX_PYTHON_DEPS,
) -> Harness:
    """Return a Harness configured for crystal relaxation.

    Parameters
    ----------
    max_turns:
        Maximum number of tool-calling turns the agent is allowed.
    workdir:
        Working directory inside the sandbox (default ``/task``).
    system_prompt:
        Override the default crystal relaxation system prompt.
    rlm_repo_url:
        RLM git repo to install from.
    rlm_branch:
        Branch to install.
    sandbox_python_deps:
        Space-separated pip packages to install in sandbox before rollout.
    """
    return Harness(
        install_script=_build_install_script(
            rlm_repo_url=rlm_repo_url,
            rlm_branch=rlm_branch,
            python_deps=sandbox_python_deps,
        ),
        run_command=_build_run_command(
            DEFAULT_INSTRUCTION_PATH,
            workdir,
            max_turns,
        ),
        system_prompt=system_prompt,
        system_prompt_path="/task/system_prompt.txt",
        instruction_path=DEFAULT_INSTRUCTION_PATH,
        skills_path=SKILLS_PATH,
        metrics_path="{workdir}/.rlm/sessions/*/meta.json",
        metrics_key="metrics",
        metrics_prefix="rlm_",
    )
