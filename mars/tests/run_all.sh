#!/usr/bin/env bash
# ggml-mars functional test runner (one-click).
#
# Usage:
#   bash mars/tests/run_all.sh                 # tbo gate: CPU + HPCC0 + HPCC1
#   GGML_TBO=/path/to/test-backend-ops bash mars/tests/run_all.sh
#   GGML_SKIP_CPU=1 bash mars/tests/run_all.sh # GPU backends only
#
# Gate semantics (mars-hpcc-ggml skill, corrected 2026-12-20):
#   `test-backend-ops -b` is a SINGLE-VALUE arg (last wins) and skipped
#   devices COUNT as passes -- `-b HPCC0 -b HPCC1 -b CPU` chained is a fake
#   gate. Run each backend separately (this runner does), or no -b (all GPU
#   devices, CPU auto-skipped). Historical baselines: CPU 28017/0,
#   HPCC0/HPCC1 23742/0 each.
#
# GPU discipline: GPU1 default via CUDA_VISIBLE_DEVICES for the GPU legs;
# flock-serialized on $GGML_TEST_LOCK; ht-smi pre/post checks (queue-creation
# hang risk when the target card carries external load -- check first).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

if [ ! -f "$REPO/CMakeLists.txt" ] || [ ! -d "$REPO/src/ggml-cuda" ]; then
    echo "run_all.sh: repo-root self-check FAILED (looked in $REPO)" >&2
    exit 4
fi

LOCK="${GGML_TEST_LOCK:-/home/test/.gpu-test.lock}"
if [ -z "${GGML_TEST_LOCKED:-}" ] && [ -e "$(dirname "$LOCK")" ] && command -v flock >/dev/null 2>&1; then
    export GGML_TEST_LOCKED=1
    exec flock -w "${GGML_TEST_LOCK_TIMEOUT:-14400}" "$LOCK" bash "$0" "$@"
fi

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
[ -f /etc/profile.d/hpcc.sh ] && . /etc/profile.d/hpcc.sh || true
export PATH="$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
TBO="${GGML_TBO:-}"
if [ -z "$TBO" ]; then
    for cand in "$REPO/build-cmake/bin/test-backend-ops" "$REPO/build-cmake/tests/test-backend-ops"; do
        [ -x "$cand" ] && { TBO="$cand"; break; }
    done
fi
[ -n "$TBO" ] || { echo "FATAL: test-backend-ops not found (set GGML_TBO)" >&2; exit 4; }
STEP_TIMEOUT="${GGML_STEP_TIMEOUT:-7200}"

REPORT="${GGML_REPORT:-/tmp/ggml-mars-functional-$(date +%Y%m%d-%H%M%S)-$$.log}"
declare -a RESULTS=(); RC_ALL=0
run_step() {
    local name="$1"; shift
    echo; echo "===== $name ====="
    timeout "$STEP_TIMEOUT" "$@" 2>&1 | tee -a "$REPORT" | tail -5
    local rc=${PIPESTATUS[0]}
    echo "SUMLINE $name rc=$rc" | tee -a "$REPORT"
    RESULTS+=("$name:$rc")
    [ "$rc" -ne 0 ] && RC_ALL=1
}

echo "=== ggml-mars functional test runner ==="
echo "repo: $REPO | tbo: $TBO | report: $REPORT"
echo; echo "== ht-smi (pre-run) =="; ht-smi 2>/dev/null | tail -6 || true

if [ "${GGML_SKIP_CPU:-0}" != "1" ]; then
    run_step tbo_cpu "$TBO" -b CPU
fi
run_step tbo_hpcc0 env CUDA_VISIBLE_DEVICES="${GGML_TEST_GPU:-1}" "$TBO" -b HPCC0
# NOTE: single-card pin enumerates the card as HPCC0; the HPCC1 leg must
# expose both cards so the second physical card appears as HPCC1.
run_step tbo_hpcc1 env CUDA_VISIBLE_DEVICES=0,1 "$TBO" -b HPCC1

echo; echo "===== summary ====="
printf '%s\n' "${RESULTS[@]}" | tee -a "$REPORT"
echo; echo "== ht-smi (post-run; must show no leftover) =="
ht-smi 2>/dev/null | tail -6 || true

if [ "$RC_ALL" -eq 0 ]; then echo "RESULT: ALL PASS"; exit 0
else echo "RESULT: FAILURES PRESENT"; exit 1; fi
