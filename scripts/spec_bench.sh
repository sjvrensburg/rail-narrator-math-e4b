#!/usr/bin/env bash
# Speculative-decoding study (bulk conversion): one target model, several speculation modes, 1 and 4 concurrent
# requests, the app's real requests for N meaning passages at temperature 0. Services down, restored on exit.
#   bash scripts/spec_bench.sh NAME TARGET.gguf MMPROJ MTP.gguf DRAFT.gguf [N] [NGL]
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=$1; TARGET=$2; MMPROJ=$3; MTP=$4; DRAFT=$5; N=${6:-100}; NGL=${7:-999}
L=data/out/spec/$NAME.run.log; mkdir -p data/out/spec; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1 || { say "takedown failed"; exit 1; }
trap 'pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; sleep 3; CHECK_GPU=0 bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1; say "services restored: $(systemctl --user list-units "llama-*" --state=active --no-legend | wc -l) active"' EXIT
declare -a MODES=("base|" "ngram-mod|--spec-type ngram-mod" "ngram-simple|--spec-type ngram-simple"
  "mtp|--spec-type draft-mtp -md $MTP --spec-draft-ngl 99" "draft-e2b|--spec-type draft-simple -md $DRAFT --spec-draft-ngl 99")
for m in "${MODES[@]}"; do
  mode=${m%%|*}; extra=${m#*|}
  NGL=$NGL EXTRA_ARGS="$extra" MMPROJ="$MMPROJ" setsid nohup scripts/serve_e4b.sh "$TARGET" 8301 > "data/out/spec/$NAME-$mode.server.log" 2>&1 &
  for i in $(seq 150); do curl -sf http://127.0.0.1:8301/health >/dev/null && break; sleep 2; done
  if ! curl -sf http://127.0.0.1:8301/health >/dev/null; then say "$mode: server did not start: $(tail -2 "data/out/spec/$NAME-$mode.server.log" | tr '\n' ' ' | cut -c1-240)"; pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; sleep 3; continue; fi
  for w in 1 4; do
    cmp=""; [ "$mode" != base ] && cmp="--compare data/out/spec/$NAME-base-w$w.jsonl"
    say "$(.venv/bin/python scripts/spec_bench.py --endpoint http://127.0.0.1:8301/v1 --workers $w --n "$N" --tag "$NAME-$mode-w$w" $cmp 2>&1 | tail -1)"
  done
  say "$mode server log: $(grep -iE 'accept' "data/out/spec/$NAME-$mode.server.log" | tail -2 | tr '\n' ' ' | cut -c1-300)"
  pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; sleep 4
done
