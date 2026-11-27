#!/usr/bin/env bash
# Stage 20: one LLaMA-Factory LoRA stage. Usage: 20_train_vlm.sh CONFIG_NAME (configs/lf/<name>.yaml)
# A run has two stages: <run> (epochs 1-3) and <run>_s2 (epochs 4-6, continuing the stage-1 final
# adapter named in the config); see scripts/pipeline/lf_runs.py.
# The config is checked against the frozen recipe first. Paths are passed as command-line
# overrides. Afterwards: run summary (s/step, steps, checkpoints) and sha256 of every checkpoint's
# adapter weights in run/out/vlm/<name>/.
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
name="${1:?config name}"
cfg="configs/lf/$name.yaml"

body() {
  "$PY" -I scripts/pipeline/check_lf_config.py "$cfg"
  if grep -q '^dataset: camus_C' "$cfg"; then [ -s data/prep/lf/camus_C.json ]; fi
  local extra=()
  if grep -q '^adapter_name_or_path:' "$cfg"; then
    local src
    src=$(sed -n 's/^adapter_name_or_path: *//p' "$cfg")
    [ -f "$src/adapter_model.safetensors" ] || { echo "missing start adapter $src"; exit 1; }
    extra+=("adapter_name_or_path=$src")
  fi
  mkdir -p "$RUN/out/vlm/$name"
  DISABLE_VERSION_CHECK=1 FTH_MEM_OUT="$RUN/out/vlm/$name/torch_mem.json" \
    "$PY" -I scripts/pipeline/lf_train.py "$cfg" model_name_or_path="$(model_path)" \
    dataset_dir=data/prep/lf output_dir="$RUN/vlm/$name" "${extra[@]}"
  local steps save
  read -r steps save < <("$PY" -I scripts/pipeline/lf_runs.py steps "$name")
  "$PY" -I scripts/pipeline/run_summary.py "$RUN/vlm/$name" --expect-steps "$steps" \
    --expect-checkpoints "$save" $((2 * save)) $((3 * save)) --out "$RUN/out/vlm/$name"
}
stage "vlm_$name" body
