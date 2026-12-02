#!/usr/bin/env bash
# 3 organisations, 1 Raft orderer, 0.5 s blocks (ma'am's setting); then the same benchmark as the 2-org run.
# Fabric v2.5 test network. Run inside WSL Ubuntu with the PC otherwise idle:
#   bash ~/vs/fabric/bench/three_org.sh
# Starts from a fresh network: the benchmark writes fixed IDs, so it cannot run twice on one ledger.
# The chaincode endorsement policy is the channel default, MAJORITY Endorsement = 2 of 3 orgs once Org3 joins.
set -euo pipefail

TN=~/fabric/fabric-samples/test-network
CC=~/vs/fabric/chaincode
OUT=~/vs/fabric/bench/result-local-3org-500ms.json

cd "$TN"
grep -q "BatchTimeout: 500ms" configtx/configtx.yaml || { echo "BatchTimeout is not 500ms"; exit 1; }

./network.sh down
./network.sh up createChannel -c mychannel
(cd addOrg3 && ./addOrg3.sh up -c mychannel)
./network.sh deployCC -ccn verisched -ccp "$CC" -ccl javascript

# Org3: install and approve the same definition (name, version 1.0, sequence 1, default policy, no init).
export PATH="$TN/../bin:$PATH" FABRIC_CFG_PATH="$TN/../config/" CORE_PEER_TLS_ENABLED=true
ORDERER_CA="$TN/organizations/ordererOrganizations/example.com/orderers/orderer.example.com/msp/tlscacerts/tlsca.example.com-cert.pem"
use_org() {
    local n=$1 port=$2
    export CORE_PEER_LOCALMSPID="Org${n}MSP"
    export CORE_PEER_TLS_ROOTCERT_FILE="$TN/organizations/peerOrganizations/org${n}.example.com/peers/peer0.org${n}.example.com/tls/ca.crt"
    export CORE_PEER_MSPCONFIGPATH="$TN/organizations/peerOrganizations/org${n}.example.com/users/Admin@org${n}.example.com/msp"
    export CORE_PEER_ADDRESS="localhost:${port}"
}
use_org 3 11051
peer lifecycle chaincode package /tmp/verisched.tar.gz --path "$CC" --lang node --label verisched_1.0
peer lifecycle chaincode install /tmp/verisched.tar.gz
PKG=$(peer lifecycle chaincode calculatepackageid /tmp/verisched.tar.gz)
peer lifecycle chaincode approveformyorg -o localhost:7050 --ordererTLSHostnameOverride orderer.example.com \
    --tls --cafile "$ORDERER_CA" --channelID mychannel --name verisched --version 1.0 --package-id "$PKG" --sequence 1
sleep 3
peer lifecycle chaincode querycommitted -C mychannel -n verisched

# Start the chaincode container on every peer first, so no timed call pays a cold start.
# GetViews on an uninitialised run is expected to fail; it still starts the container.
for org in "1 7051" "2 9051" "3 11051"; do
    use_org $org
    peer chaincode query -C mychannel -n verisched -c '{"Args":["GetViews","{\"run\":\"warm\",\"ids\":[],\"now\":0}"]}' >/dev/null 2>&1 || true
done
sleep 5
docker ps --format '{{.Names}}' | grep -c '^dev-peer' | xargs echo "chaincode containers running:"

cd ~/vs/fabric/bench
CRYPTO_PATH="$TN/organizations/peerOrganizations/org1.example.com" BATCH_TIMEOUT=500ms node bench.js > "$OUT"
cat "$OUT"
