'use strict';

// Measures, on a real Fabric test network, the two numbers the simulator's ledger rests on (D-41):
//   1. commit latency at a low write rate - the block timeout dominates it, and it is the
//      "write + block" part of the 5.01 s / 1.26 s visibility lag;
//   2. sustained throughput for per-receipt writes, against the per-task design D-13 rejected.
// It also checks that the chaincode rejects receipts that break the attestation rules.
// Prints one JSON object.

const grpc = require('@grpc/grpc-js');
const { connect, signers } = require('@hyperledger/fabric-gateway');
const crypto = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');

const org = process.env.CRYPTO_PATH;
const user = path.join(org, 'users', 'User1@org1.example.com', 'msp');

async function firstFile(dir) {
    const files = await fs.readdir(dir);
    return fs.readFile(path.join(dir, files[0]));
}

function stats(xs) {
    const s = [...xs].sort((a, b) => a - b);
    const q = (p) => s[Math.min(s.length - 1, Math.floor(p * s.length))];
    return { n: s.length, mean: s.reduce((a, b) => a + b, 0) / Math.max(1, s.length),
             p50: q(0.5), p95: q(0.95), max: s[s.length - 1] };
}

async function timed(contract, fn, args) {
    const t0 = Date.now();
    const commit = await contract.submitAsync(fn, { arguments: args });
    const endorsedMs = Date.now() - t0;
    const status = await commit.getStatus();
    return { ok: status.successful, endorsedMs, commitMs: Date.now() - t0 };
}

function receipt(taskId, nodeId, extra = {}) {
    return JSON.stringify({ taskId, nodeId, vehicleId: 'v001', subjectOperator: 'op01',
                            attestorOperator: 'op02', vehicleSignedAt: 1.0,
                            signers: ['v001', 'rsu-zone0'], ...extra });
}

async function main() {
    const client = new grpc.Client('localhost:7051', grpc.credentials.createSsl(
        await fs.readFile(path.join(org, 'peers', 'peer0.org1.example.com', 'tls', 'ca.crt'))),
        { 'grpc.ssl_target_name_override': 'peer0.org1.example.com' });
    const gateway = connect({
        client,
        identity: { mspId: 'Org1MSP', credentials: await firstFile(path.join(user, 'signcerts')) },
        signer: signers.newPrivateKeySigner(crypto.createPrivateKey(await firstFile(path.join(user, 'keystore')))),
        endorseOptions: () => ({ deadline: Date.now() + 30000 }),
        submitOptions: () => ({ deadline: Date.now() + 30000 }),
        commitStatusOptions: () => ({ deadline: Date.now() + 120000 }),
    });
    const contract = gateway.getNetwork('mychannel').getContract('verisched');
    const out = { batchTimeout: process.env.BATCH_TIMEOUT };

    // Rule checks: each of these must be rejected by the chaincode.
    const bad = {
        selfSigned: receipt('bad1', 'fog-1', { signers: ['v001', 'rsu-zone0', 'fog-1'] }),
        sameOperator: receipt('bad2', 'fog-1', { attestorOperator: 'op01' }),
        vehicleTimeWithoutSignature: receipt('bad3', 'fog-1', { signers: ['rsu-zone0'] }),
    };
    out.rejected = {};
    for (const [name, json] of Object.entries(bad)) {
        try {
            await contract.submitTransaction('SubmitReceipt', json);
            out.rejected[name] = false;
        } catch (e) {
            out.rejected[name] = true;
        }
    }

    // Warm up, then commit latency at a low rate: one epoch root at a time.
    await contract.submitTransaction('RegisterNode', 'fog-warm', 'op01');
    const lat = [];
    const endorse = [];
    for (let i = 0; i < 30; i++) {
        const r = await timed(contract, 'SubmitEpochRoot', [`e${i}`, `root${i}`, '1000']);
        if (r.ok) { lat.push(r.commitMs); endorse.push(r.endorsedMs); }
        await new Promise((res) => setTimeout(res, 300 + Math.random() * 400));
    }
    out.epochRootCommitMs = stats(lat);
    out.endorseMs = stats(endorse);

    // Throughput: per-receipt writes at increasing offered rates, 10 s each.
    out.throughput = [];
    let task = 0;
    for (const rate of [25, 50, 100, 200, 400]) {
        const pending = [];
        const t0 = Date.now();
        while (Date.now() - t0 < 10000) {
            const id = `t${task++}`;
            pending.push(timed(contract, 'SubmitReceipt', [receipt(id, 'fog-warm')]).catch(() => ({ ok: false })));
            await new Promise((res) => setTimeout(res, 1000 / rate));
        }
        const results = await Promise.all(pending);
        const elapsed = (Date.now() - t0) / 1000;
        const ok = results.filter((r) => r.ok);
        out.throughput.push({ offeredTps: rate, committedTps: ok.length / elapsed,
                              failed: results.length - ok.length,
                              commitMs: stats(ok.map((r) => r.commitMs)) });
    }

    console.log(JSON.stringify(out, null, 2));
    gateway.close();
    client.close();
}

main().catch((e) => { console.error(e); process.exit(1); });
