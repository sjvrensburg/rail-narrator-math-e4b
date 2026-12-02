#!/usr/bin/env bash
# More speed measurements, one server at a time, services down and restored on exit:
#  (i) E4B Q8 tuned: base vs MTP at 8 and 16 workers (NP=16); (ii) E4B Q4_K_M on CPU only (NGL=0): base vs MTP, n=30, 1 worker;
#  (iii) tuned 26B Q4_K_M: base vs MTP at 1 and 4 workers.   bash scripts/spec_more.sh
set -uo pipefail
cd "$(dirname "$0")/.."
L=data/out/spec/more.run.log; mkdir -p data/out/spec; say() { echo "$(date +%T) $*" | tee -a "$L"; }
port_pid() { ss -ltnp | grep ":$1 " | grep -oE 'pid=[0-9]+' | cut -d= -f2; }
bash ~/Projects/caveowl/takedown_servers.sh >> "$L" 2>&1 || { say "takedown failed"; exit 1; }
trap 'pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; sleep 3; CHECK_GPU=0 bash ~/Projects/caveowl/restore_servers.sh >> "$L" 2>&1; say "services restored: $(systemctl --user list-units "llama-*" --state=active --no-legend | wc -l) active"' EXIT
E4MM=$HOME/models/gemma4-e4b/mmproj-gemma-4-E4B-it-BF16.gguf
MM26=$HOME/models/gemma4-26b-a4b/mmproj-BF16.gguf
D=$HOME/models/drafters
# name|model|mmproj|mtp|ngl|np|n|workers
CFG=(
"e4bq8c|artifacts/gguf/gemma-4-E4B-it-rnmath-r5-Q8_0.gguf|$E4MM|$D/gemma-4-E4B-it-GGUF/MTP/mtp-gemma-4-E4B-it-Q8_0.gguf|999|16|100|8 16|131072"
"e4bq4cpu|artifacts/gguf/gemma-4-E4B-it-rnmath-r5-Q4_K_M-imat.gguf|$E4MM|$D/gemma-4-E4B-it-GGUF/MTP/mtp-gemma-4-E4B-it-Q8_0.gguf|0|4|30|1|32768"
"b26q4|artifacts/gguf/gemma-4-26B-A4B-rnmath-Q4_K_M-imat.gguf|$MM26|$D/gemma-4-26B-A4B-it-GGUF/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf|999|4|100|1 4|32768"
)
for c in "${CFG[@]}"; do
  IFS='|' read -r name model mm mtp ngl np n workers ctx <<< "$c"
  [ -n "${ONLY:-}" ] && [ "$name" != "$ONLY" ] && continue
  for mode in base mtp; do
    extra=""; [ $mode = mtp ] && extra="--spec-type draft-mtp -md $mtp --spec-draft-ngl $([ "$ngl" = 0 ] && echo 0 || echo 99)"
    CTX=$ctx NGL=$ngl NP=$np EXTRA_ARGS="$extra" MMPROJ="$mm" setsid nohup scripts/serve_e4b.sh "$model" 8301 > "data/out/spec/$name-$mode.server.log" 2>&1 &
    for i in $(seq 200); do curl -sf http://127.0.0.1:8301/health >/dev/null && break; sleep 2; done
    if ! curl -sf http://127.0.0.1:8301/health >/dev/null; then say "$name $mode: server did not start: $(tail -n 2 data/out/spec/$name-$mode.server.log | tr '\n' ' ' | cut -c1-240)"; pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; sleep 3; continue; fi
    for w in $workers; do
      cmp=""; [ $mode = mtp ] && cmp="--compare data/out/spec/$name-base-w$w.jsonl"
      say "$name $mode: $(.venv/bin/python scripts/spec_bench.py --endpoint http://127.0.0.1:8301/v1 --workers $w --n $n --tag $name-$mode-w$w $cmp 2>&1 | tail -n 1)"
    done
    pid=$(port_pid 8301); [ -n "$pid" ] && kill $pid; sleep 4
  done
done
