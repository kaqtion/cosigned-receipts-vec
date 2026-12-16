#!/usr/bin/env bash
# Full epoch transactions on the 3-organisation network (docs/review-dec-checks.md, "Runs of 4 Dec").
# Run inside WSL Ubuntu with the PC otherwise idle, AFTER three_org.sh has brought the network up
# (it leaves the network running), and after copying the capture made on Windows:
#   1. Windows (Git Bash, repo root):
#        MOCK=1 CAPTURE=fabric/bench/epochs.jsonl node fabric/bridge/server.js &
#        python -u -m experiments.capture_epochs ; kill %1
#   2. WSL: cp /mnt/c/path/to/cosigned-receipts-vec/fabric/bench/{epoch_bench.js,epochs.jsonl} ~/vs/fabric/bench/
#   3. WSL: bash ~/vs/fabric/bench/three_org.sh ; bash ~/vs/fabric/bench/epoch_bench.sh
set -euo pipefail

TN=~/fabric/fabric-samples/test-network
OUT=~/vs/fabric/bench/result-epoch-3org-500ms.json
cd ~/vs/fabric/bench
test -s epochs.jsonl || { echo "epochs.jsonl missing: capture it first (step 1)"; exit 1; }
CRYPTO_PATH="$TN/organizations/peerOrganizations/org1.example.com" BATCH_TIMEOUT=500ms \
    CAPTURE_FILE=epochs.jsonl node epoch_bench.js > "$OUT"
cat "$OUT"
cp "$OUT" /mnt/c/path/to/cosigned-receipts-vec/results/fabric/ 2>/dev/null || true
