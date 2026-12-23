#!/usr/bin/env bash
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p logs
log="logs/run-$(date +%Y%m%d-%H%M%S)-$$.log"
exec > >(tee -a "$log") 2>&1
trap 'rc=$?; printf "[%s] EXIT code=%s line=%s log=%s\n" "$(date -Is)" "$rc" "$LINENO" "$log"' EXIT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
python_bin="${PYTHON_BIN:-python3}"
printf '[%s] START CPU-only cwd=%s log=%s\n' "$(date -Is)" "$PWD" "$log"
# Run checks and the requested module in the current terminal.
"$python_bin" -u -B check_install.py
if (( $# )); then
  case "$1" in
    evaluate|ablation|train) module="$1"; shift; "$python_bin" -u -B -m "src.$module" "$@" ;;
    *) printf 'ERROR: expected evaluate, ablation, or train\n'; exit 2 ;;
  esac
fi
printf '[%s] DONE\n' "$(date -Is)"
