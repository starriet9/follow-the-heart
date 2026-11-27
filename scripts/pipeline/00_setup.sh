#!/usr/bin/env bash
# Stage 00: Python environment on a Linux GPU machine with the repository checked out.
# A venv over the image's CUDA torch (--system-site-packages), the image's torch / torchvision /
# torchaudio kept by a constraints file, pinned packages from requirements-gpu.txt, this repository
# installed in editable mode, versions recorded in run/versions.txt.
# Env: FTH_SYS_PYTHON (default python3).
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"

body() {
  local sys_py="${FTH_SYS_PYTHON:-python3}"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
  "$sys_py" -m venv --system-site-packages "$RUN/venv"
  "$sys_py" -I -c '
import importlib
for m in ("torch", "torchvision", "torchaudio"):
    try:
        print(m + "==" + importlib.import_module(m).__version__.split("+")[0])
    except Exception:
        pass' > "$RUN/constraints.txt"
  grep -q '^torch==' "$RUN/constraints.txt"
  "$PY" -m pip install -q --disable-pip-version-check -c "$RUN/constraints.txt" \
    -r requirements-gpu.txt
  "$PY" -m pip install -q --disable-pip-version-check --no-deps -e .
  "$PY" -m pip freeze > "$RUN/out/pip_freeze.txt"
  {
    echo "date_utc $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
    echo "nproc $(nproc)"
    "$PY" -I -c '
import sys, torch, torchvision, transformers, peft, accelerate, numpy, scipy, skimage, PIL
import llamafactory
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
for m in (torchvision, transformers, peft, accelerate, llamafactory, numpy, scipy, skimage, PIL):
    print(m.__name__, m.__version__)'
  } > "$RUN/versions.txt"
  cp "$RUN/versions.txt" "$RUN/out/versions.txt"
  "$RUN/venv/bin/llamafactory-cli" version
}
stage setup body
