#!/usr/bin/env bash
# Timed matches of an alpha-beta NNUE player against the MCTS bots; appends
# one JSON line per match, tagged with a label, to docs/nnue/results.jsonl.
#
#   tools/nnue_matrix.sh <label> [player=ab] [ms=100] [pairs=100] [threads=1]
#
# Opponents: ZeroRev 4×32, ZeroRev 6×48 and NueRev under MCTS (same network
# as the default player, other search).
set -euo pipefail
cd "$(dirname "$0")/.."
label=$1
player=${2:-ab}
ms=${3:-100}
pairs=${4:-100}
threads=${5:-1}
out=docs/nnue/results.jsonl
mkdir -p "$(dirname "$out")"
cargo build --release -q -p reversi_zerorev --example timed_match
for opponent in mcts:champion mcts:zerorev6x48 mcts:nuerev; do
  line=$(cargo run --release -q -p reversi_zerorev --example timed_match -- \
    "$player" "$opponent" --ms "$ms" --pairs "$pairs" --threads "$threads" \
    --parallel 8 2>/dev/null | tail -1)
  echo "{\"label\":\"$label\",\"date\":\"$(date -u +%FT%TZ)\",${line#\{}" | tee -a "$out"
done
