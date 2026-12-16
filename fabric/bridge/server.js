'use strict';

// Bridge between the Python simulator and the VeriSched chaincode (D-47). Fabric has no Python
// SDK, so verisched/fabric_ledger.py speaks JSON over HTTP to this service, which speaks to the
// network through the Fabric Gateway.
//
//   POST /init     {config}               InitLedger, waits for commit
//   POST /records  {epoch, now, records}  queue one epoch; submitted in order
//   POST /flush                           wait until everything queued has committed
//   POST /views    {ids, now}             GetViews (evaluate: a read, no transaction)
//   GET  /stats                           transactions, commit latencies, failures
//
// Epochs are submitted one at a time and any that queue up meanwhile are merged into the next
// transaction: two in-flight transactions writing the same trust records would fail Fabric's
// read-write conflict check (MVCC). That is also how a real RSU consortium would batch.
//
// MOCK=1 runs the same contract code in memory, with no network, for local testing.
//
// Run:  node server.js                     (CRYPTO_PATH points at org1's crypto material)
//       MOCK=1 node server.js

const http = require('node:http');
const path = require('node:path');

const PORT = Number(process.env.PORT || 7700);
const MOCK = process.env.MOCK === '1';

function percentile(xs, p) {
    if (xs.length === 0) return 0;
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor(p * s.length))];
}

// ---------------------------------------------------------------------------- backends

async function mockBackend() {
    // The chaincode extends fabric-contract-api's Contract; in mock mode a stand-in base class
    // lets the very same file run without the Fabric shim.
    const Module = require('node:module');
    const apiPath = path.join(__dirname, 'fabric-contract-api-stub.js');
    const original = Module._resolveFilename;
    Module._resolveFilename = function (request, ...rest) {
        return request === 'fabric-contract-api' ? apiPath : original.call(this, request, ...rest);
    };
    const VeriSched = require('../chaincode/lib/verisched');
    const contract = new VeriSched();
    const store = new Map();
    const ctx = {
        stub: {
            getState: async (k) => store.get(k) || Buffer.alloc(0),
            putState: async (k, v) => { store.set(k, v); },
            createCompositeKey: (t, attrs) => `\u0000${t}\u0000${attrs.join('\u0000')}\u0000`,
        },
    };
    return {
        submit: async (fn, arg) => contract[fn](ctx, arg),
        evaluate: async (fn, arg) => contract[fn](ctx, arg),
    };
}

async function fabricBackend() {
    const grpc = require('@grpc/grpc-js');
    const { connect, signers } = require('@hyperledger/fabric-gateway');
    const crypto = require('node:crypto');
    const fs = require('node:fs/promises');
    const org = process.env.CRYPTO_PATH;
    const user = path.join(org, 'users', 'User1@org1.example.com', 'msp');
    const first = async (dir) => fs.readFile(path.join(dir, (await fs.readdir(dir))[0]));
    const client = new grpc.Client('localhost:7051', grpc.credentials.createSsl(
        await fs.readFile(path.join(org, 'peers', 'peer0.org1.example.com', 'tls', 'ca.crt'))),
        { 'grpc.ssl_target_name_override': 'peer0.org1.example.com',
          'grpc.max_send_message_length': 64 * 1024 * 1024, 'grpc.max_receive_message_length': 64 * 1024 * 1024 });
    const gateway = connect({
        client,
        identity: { mspId: 'Org1MSP', credentials: await first(path.join(user, 'signcerts')) },
        signer: signers.newPrivateKeySigner(crypto.createPrivateKey(await first(path.join(user, 'keystore')))),
        evaluateOptions: () => ({ deadline: Date.now() + 30000 }),
        endorseOptions: () => ({ deadline: Date.now() + 60000 }),
        submitOptions: () => ({ deadline: Date.now() + 60000 }),
        commitStatusOptions: () => ({ deadline: Date.now() + 120000 }),
    });
    const contract = gateway.getNetwork(process.env.CHANNEL || 'mychannel').getContract(process.env.CHAINCODE || 'verisched');
    const decode = (bytes) => Buffer.from(bytes).toString();
    return {
        submit: async (fn, arg) => {
            const commit = await contract.submitAsync(fn, { arguments: [arg] });
            const status = await commit.getStatus();
            if (!status.successful) throw new Error(`${fn} failed validation: code ${status.code}`);
            return decode(commit.getResult());
        },
        evaluate: async (fn, arg) => decode(await contract.evaluateTransaction(fn, arg)),
    };
}

// ------------------------------------------------------------------------------ service

async function main() {
    const backend = MOCK ? await mockBackend() : await fabricBackend();
    const queue = [];
    const stats = { mode: MOCK ? 'mock' : 'fabric', transactions: 0, epochs: 0, records: 0, failures: 0,
                    commit_ms: [], visibility_ms: [], last_error: null };
    let pumping = null;

    async function pump() {
        while (queue.length > 0) {
            // Epochs from different runs are never merged: each run is its own namespace.
            const run = queue[0].run;
            let take = 0;
            while (take < queue.length && queue[take].run === run) take += 1;
            const batch = queue.splice(0, take);
            const records = batch.flatMap((b) => b.records);
            const payload = JSON.stringify({ run, epoch: batch[batch.length - 1].epoch, now: batch[batch.length - 1].now, records });
            const t0 = Date.now();
            try {
                await backend.submit('ApplyEpoch', payload);
                const done = Date.now();
                stats.transactions += 1;
                stats.epochs += batch.length;
                stats.records += records.length;
                stats.commit_ms.push(done - t0);
                for (const b of batch) stats.visibility_ms.push(done - b.received);
            } catch (e) {
                stats.failures += 1;
                stats.last_error = String(e.message || e);
                console.error('ApplyEpoch failed:', stats.last_error);
            }
        }
        pumping = null;
    }

    function kick() { if (!pumping) pumping = pump(); return pumping; }

    // CAPTURE=<file>: also append every /init config and /records epoch to a JSON-lines file, so the
    // epoch benchmark (fabric/bench/epoch_bench.js) can replay real payloads. Off unless set.
    const capture = (kind, body) => {
        if (process.env.CAPTURE) require('node:fs').appendFileSync(process.env.CAPTURE, JSON.stringify({ kind, ...body }) + '\n');
    };
    const handlers = {
        'POST /init': async (body) => { capture('init', body); return JSON.parse(await backend.submit('InitLedger', JSON.stringify(body.config))); },
        'POST /records': async (body) => { capture('records', body); queue.push({ ...body, received: Date.now() }); kick(); return { queued: queue.length }; },
        'POST /flush': async () => { while (queue.length > 0 || pumping) await kick(); return { flushed: true }; },
        'POST /views': async (body) => JSON.parse(await backend.evaluate('GetViews', JSON.stringify(body))),
        'GET /stats': async () => ({
            ...stats, commit_ms: undefined, visibility_ms: undefined, queued: queue.length,
            commit_ms_p50: percentile(stats.commit_ms, 0.5), commit_ms_p95: percentile(stats.commit_ms, 0.95),
            visibility_ms_p50: percentile(stats.visibility_ms, 0.5), visibility_ms_p95: percentile(stats.visibility_ms, 0.95),
        }),
    };

    http.createServer((req, res) => {
        let body = '';
        req.on('data', (chunk) => { body += chunk; });
        req.on('end', async () => {
            const handler = handlers[`${req.method} ${req.url}`];
            if (!handler) { res.writeHead(404).end('{}'); return; }
            try {
                const out = await handler(body ? JSON.parse(body) : {});
                res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify(out));
            } catch (e) {
                res.writeHead(500, { 'content-type': 'application/json' }).end(JSON.stringify({ error: String(e.message || e) }));
            }
        });
    }).listen(PORT, '127.0.0.1', () => console.log(`verisched bridge (${stats.mode}) on 127.0.0.1:${PORT}`));
}

main().catch((e) => { console.error(e); process.exit(1); });
