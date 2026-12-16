'use strict';

// Commit latency of full epoch transactions (docs/review-dec-checks.md, "Runs of 4 Dec", Fabric epoch batches).
// bench.js timed small epoch-root transactions; this replays real ApplyEpoch payloads, captured from a
// simulator run through the bridge (CAPTURE=...), cut into transactions of a fixed number of receipts.
//
//   CRYPTO_PATH=<org1 crypto dir> CAPTURE_FILE=epochs.jsonl node epoch_bench.js > result.json
//
// For each size, a fresh run namespace is initialised with the captured config and the record stream is
// replayed from its start (so every helper is registered before its receipts), one transaction at a time.
// Prints one JSON object.

const grpc = require('@grpc/grpc-js');
const { connect, signers } = require('@hyperledger/fabric-gateway');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');

const SIZES = (process.env.SIZES || '1,25,50,90,150,250').split(',').map(Number);
const PER_SIZE = Number(process.env.PER_SIZE || 30);
const org = process.env.CRYPTO_PATH;
const user = path.join(org, 'users', 'User1@org1.example.com', 'msp');

function stats(xs) {
    const s = [...xs].sort((a, b) => a - b);
    const q = (p) => s[Math.min(s.length - 1, Math.floor(p * s.length))];
    return { n: s.length, mean: s.reduce((a, b) => a + b, 0) / Math.max(1, s.length),
             p50: q(0.5), p95: q(0.95), max: s[s.length - 1] };
}

function load(file) {
    const lines = fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
    const init = lines.find((l) => l.kind === 'init');
    if (!init) throw new Error('no init record in ' + file);
    const run = init.config.run;
    // Records of the captured run, in submission order, each with the simulated time of its epoch.
    const stream = lines.filter((l) => l.kind === 'records' && l.run === run)
        .flatMap((l) => l.records.map((r) => ({ r, now: l.now })));
    return { config: init.config, stream };
}

// Cut the stream into transactions holding `size` receipts each, with the other records between them.
function chunks(stream, size, count) {
    const out = [];
    let cur = [], receipts = 0;
    for (const item of stream) {
        cur.push(item);
        if (item.r.type === 'receipt') receipts += 1;
        if (receipts === size) {
            out.push(cur);
            if (out.length === count) break;
            cur = []; receipts = 0;
        }
    }
    return out;
}

async function main() {
    const { config, stream } = load(process.env.CAPTURE_FILE);
    const firstFile = (dir) => fs.readFileSync(path.join(dir, fs.readdirSync(dir)[0]));
    const client = new grpc.Client('localhost:7051', grpc.credentials.createSsl(
        fs.readFileSync(path.join(org, 'peers', 'peer0.org1.example.com', 'tls', 'ca.crt'))),
        { 'grpc.ssl_target_name_override': 'peer0.org1.example.com',
          'grpc.max_send_message_length': 64 * 1024 * 1024, 'grpc.max_receive_message_length': 64 * 1024 * 1024 });
    const gateway = connect({
        client,
        identity: { mspId: 'Org1MSP', credentials: firstFile(path.join(user, 'signcerts')) },
        signer: signers.newPrivateKeySigner(crypto.createPrivateKey(firstFile(path.join(user, 'keystore')))),
        endorseOptions: () => ({ deadline: Date.now() + 60000 }),
        submitOptions: () => ({ deadline: Date.now() + 60000 }),
        commitStatusOptions: () => ({ deadline: Date.now() + 120000 }),
    });
    const contract = gateway.getNetwork('mychannel').getContract('verisched');
    const out = { batchTimeout: process.env.BATCH_TIMEOUT, captured_records: stream.length,
                  captured_receipts: stream.filter((x) => x.r.type === 'receipt').length, sizes: {} };

    for (const size of SIZES) {
        const txs = chunks(stream, size, PER_SIZE);
        const run = `${config.run}-b${size}-${Date.now()}`;
        await contract.submitTransaction('InitLedger', JSON.stringify({ ...config, run }));
        const commit = [], endorse = [], bytes = [], records = [];
        let failed = 0;
        for (let i = 0; i < txs.length; i++) {
            const tx = txs[i];
            const payload = JSON.stringify({ run, epoch: i + 1, now: tx[tx.length - 1].now, records: tx.map((x) => x.r) });
            const t0 = Date.now();
            const pending = await contract.submitAsync('ApplyEpoch', { arguments: [payload] });
            const endorsed = Date.now() - t0;
            const status = await pending.getStatus();
            if (!status.successful) { failed += 1; continue; }
            commit.push(Date.now() - t0);
            endorse.push(endorsed);
            bytes.push(Buffer.byteLength(payload));
            records.push(tx.length);
        }
        const c = stats(commit);
        out.sizes[size] = {
            transactions: txs.length, failed, commit_ms: c, endorse_ms: stats(endorse),
            payload_bytes: stats(bytes), records_per_tx: stats(records),
            receipts_per_s_one_at_a_time: c.mean ? (1000 * size) / c.mean : 0,
        };
        console.error(`size ${size}: ${txs.length} tx, commit mean ${c.mean.toFixed(0)} ms, p95 ${c.p95} ms`);
    }
    console.log(JSON.stringify(out, null, 2));
    gateway.close();
    client.close();
}

main().catch((e) => { console.error(e); process.exit(1); });
