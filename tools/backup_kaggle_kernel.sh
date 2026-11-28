#!/bin/bash
set -uo pipefail

KERNEL="${KAGGLE_KERNEL:-robinlu2001/glowing-journey-phase-8a-t4x2}"
HOME_DIR="${HOME:-/Users/yanlu}"
KAGGLE_BIN="${KAGGLE_BIN:-$HOME_DIR/.local/bin/kaggle}"
BACKUP_ROOT="${KAGGLE_BACKUP_ROOT:-$HOME_DIR/Documents/glowing-journey_runs/kaggle/phase8a-t4x2}"
CURRENT="$BACKUP_ROOT/current"
HISTORY="$BACKUP_ROOT/history"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="$HISTORY/$RUN_ID"
LOCK="$BACKUP_ROOT/.backup.lock"

mkdir -p "$CURRENT/code" "$CURRENT/output" "$HISTORY" "$RUN_DIR"

if ! mkdir "$LOCK" 2>/dev/null; then
    pid=""
    if [ -f "$LOCK/pid" ]; then
        pid="$(cat "$LOCK/pid" 2>/dev/null || true)"
    fi
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        printf '%s backup already running (pid %s)\n' "$(date -u +%FT%TZ)" "$pid"
        exit 0
    fi
    rm -rf "$LOCK"
    mkdir "$LOCK" 2>/dev/null || exit 0
fi
printf '%s\n' "$$" > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT

status_rc=0
pull_rc=0
output_rc=0
logs_rc=0
files_rc=0

"$KAGGLE_BIN" kernels status "$KERNEL" > "$RUN_DIR/status.txt" 2>&1 || status_rc=$?
cp "$RUN_DIR/status.txt" "$CURRENT/status.txt"

code_tmp="$RUN_DIR/code"
mkdir -p "$code_tmp"
"$KAGGLE_BIN" kernels pull "$KERNEL" -p "$code_tmp" -m > "$RUN_DIR/pull.txt" 2>&1 || pull_rc=$?
if [ "$pull_rc" -eq 0 ]; then
    if command -v rsync >/dev/null 2>&1; then
        rsync -a --delete "$code_tmp/" "$CURRENT/code/" > "$RUN_DIR/code-sync.txt" 2>&1 || pull_rc=$?
    else
        rm -rf "$CURRENT/code"
        mkdir -p "$CURRENT/code"
        cp -R "$code_tmp/." "$CURRENT/code/" > "$RUN_DIR/code-sync.txt" 2>&1 || pull_rc=$?
    fi
fi

"$KAGGLE_BIN" kernels output "$KERNEL" -p "$CURRENT/output" -q > "$RUN_DIR/output.txt" 2>&1 || output_rc=$?
"$KAGGLE_BIN" kernels logs "$KERNEL" > "$RUN_DIR/kernel.log" 2>&1 || logs_rc=$?
cp "$RUN_DIR/kernel.log" "$CURRENT/kernel.log"
"$KAGGLE_BIN" kernels files "$KERNEL" > "$RUN_DIR/files.txt" 2>&1 || files_rc=$?
cp "$RUN_DIR/files.txt" "$CURRENT/files.txt"

{
    printf 'kernel=%s\n' "$KERNEL"
    printf 'run_id=%s\n' "$RUN_ID"
    printf 'started_at_utc=%s\n' "$(date -u +%FT%TZ)"
    printf 'status_rc=%s\n' "$status_rc"
    printf 'pull_rc=%s\n' "$pull_rc"
    printf 'output_rc=%s\n' "$output_rc"
    printf 'logs_rc=%s\n' "$logs_rc"
    printf 'files_rc=%s\n' "$files_rc"
    printf 'backup_root=%s\n' "$BACKUP_ROOT"
} | tee "$RUN_DIR/manifest.txt" "$CURRENT/manifest.txt"

find "$HISTORY" -mindepth 1 -maxdepth 1 -type d -mtime +30 -exec rm -rf {} + 2>/dev/null || true
printf '%s backup complete status=%s pull=%s output=%s logs=%s files=%s\n' "$(date -u +%FT%TZ)" "$status_rc" "$pull_rc" "$output_rc" "$logs_rc" "$files_rc"
exit 0
