'use strict';

// VeriSched-VEC chaincode (D-41, made the full ledger in D-47).
//
// InitLedger stores the run's configuration once. ApplyEpoch takes one epoch's records - helper
// registrations, public keys, commitments, assignments, receipts, trust evidence, reschedules -
// validates every receipt (and its Ed25519 signatures when enabled), updates four-dimension trust,
// counts disputes, re-derives urgent-dispute flags, slashes operator deposits, and seals the
// epoch's Merkle root. GetViews is the read path: trust snapshots and dispute flags for the
// schedulers' cached mirror. The logic lives in core.js, held equal to the Python simulator.
//
// RegisterNode, SubmitReceipt and SubmitEpochRoot are the single-record calls the benchmark uses.

const { Contract } = require('fabric-contract-api');
const core = require('./core');

const NODE = 'node';

async function getJson(ctx, key, fallback) {
    const raw = await ctx.stub.getState(key);
    return raw && raw.length > 0 ? JSON.parse(raw.toString()) : fallback;
}

async function putJson(ctx, key, value) {
    await ctx.stub.putState(key, Buffer.from(JSON.stringify(value)));
}

// Every run of the simulator gets its own namespace, so helper ids that repeat between runs
// never share a record.
function key(ctx, kind, run, ...rest) { return ctx.stub.createCompositeKey(kind, [String(run), ...rest]); }
function nodeKey(ctx, run, id) { return key(ctx, NODE, run, id); }

class VeriSched extends Contract {
    async InitLedger(ctx, configJson) {
        const cfg = JSON.parse(configJson);
        const run = cfg.run;
        if (await getJson(ctx, key(ctx, 'config', run), null)) {
            return JSON.stringify({ initialised: false, reason: 'run ' + run + ' already initialised' });
        }
        if (cfg.trust.class_segmented) throw new Error('class-segmented trust is not ported to chaincode');
        await putJson(ctx, key(ctx, 'config', run), cfg);
        await putJson(ctx, key(ctx, 'registry', run), core.newRegistry());
        await putJson(ctx, key(ctx, 'keys', run), {});
        await putJson(ctx, key(ctx, 'slashed', run), {});
        await putJson(ctx, key(ctx, 'stats', run), core.newStats());
        return JSON.stringify({ initialised: true, run });
    }

    async ApplyEpoch(ctx, epochJson) {
        const { run, epoch, now, records } = JSON.parse(epochJson);
        const cfg = await getJson(ctx, key(ctx, 'config', run), null);
        if (!cfg) throw new Error('run ' + run + ' not initialised');
        const state = {
            registry: await getJson(ctx, key(ctx, 'registry', run), core.newRegistry()),
            keys: await getJson(ctx, key(ctx, 'keys', run), {}),
            slashed: await getJson(ctx, key(ctx, 'slashed', run), {}),
            stats: await getJson(ctx, key(ctx, 'stats', run), core.newStats()),
        };
        const cache = new Map();
        const dirty = new Set();
        // Nodes are read before the loop so the chaincode reads each key once per transaction.
        const ids = new Set(records.filter((r) => r.node_id).map((r) => r.node_id));
        for (const id of ids) cache.set(id, await getJson(ctx, nodeKey(ctx, run, id), null));
        const io = {
            getNode: (id) => cache.get(id) || null,
            putNode: (id, node) => { cache.set(id, node); dirty.add(id); },
        };
        const root = core.applyRecords(state, records, now, cfg, io);
        for (const id of dirty) await putJson(ctx, nodeKey(ctx, run, id), cache.get(id));
        state.stats.epochs += 1;
        state.stats.records += records.length;
        await putJson(ctx, key(ctx, 'registry', run), state.registry);
        await putJson(ctx, key(ctx, 'keys', run), state.keys);
        await putJson(ctx, key(ctx, 'slashed', run), state.slashed);
        await putJson(ctx, key(ctx, 'stats', run), state.stats);
        await putJson(ctx, key(ctx, 'epoch', run, String(epoch).padStart(9, '0')),
            { epoch, now, root, count: records.length });
        return JSON.stringify({ epoch, root, count: records.length });
    }

    async GetViews(ctx, queryJson) {
        const { run, ids, now } = JSON.parse(queryJson);
        const cfg = await getJson(ctx, key(ctx, 'config', run), null);
        if (!cfg) throw new Error('run ' + run + ' not initialised');
        const registry = await getJson(ctx, key(ctx, 'registry', run), core.newRegistry());
        const views = {};
        const flags = [];
        for (const id of ids) {
            const node = await getJson(ctx, nodeKey(ctx, run, id), null);
            if (!node) continue;
            views[id] = core.read(node, now, cfg.trust);
            if (core.nodeFlagged(registry, id, cfg.disputes)) flags.push(id);
        }
        return JSON.stringify({
            views, flags,
            slashed: await getJson(ctx, key(ctx, 'slashed', run), {}),
            stats: await getJson(ctx, key(ctx, 'stats', run), core.newStats()),
        });
    }

    // -- single-record calls used by the benchmark ------------------------------------------

    async RegisterNode(ctx, nodeId, operator) {
        const key = ctx.stub.createCompositeKey('bench-node', [nodeId]);
        const existing = await ctx.stub.getState(key);
        if (existing && existing.length > 0) throw new Error(`node ${nodeId} is already registered`);
        await putJson(ctx, key, { nodeId, operator });
    }

    async SubmitReceipt(ctx, receiptJson) {
        const r = JSON.parse(receiptJson);
        const receipt = {
            task_id: r.taskId, node_id: r.nodeId, vehicle_id: r.vehicleId, attestor_rsu_id: r.attestorRsuId || 'rsu-zone0',
            subject_operator: r.subjectOperator, attestor_operator: r.attestorOperator,
            vehicle_signed_at: r.vehicleSignedAt === undefined ? null : r.vehicleSignedAt,
            signers: r.signers, clock_source: 'gps',
        };
        const why = core.validateReceipt(receipt);
        if (why) throw new Error(why);
        await ctx.stub.putState(ctx.stub.createCompositeKey('bench-receipt', [r.taskId]), Buffer.from(receiptJson));
    }

    async SubmitEpochRoot(ctx, epoch, root, count) {
        const key = ctx.stub.createCompositeKey('bench-epoch', [epoch]);
        const existing = await ctx.stub.getState(key);
        if (existing && existing.length > 0) throw new Error(`epoch ${epoch} is already sealed`);
        await putJson(ctx, key, { epoch, root, count: Number(count) });
    }
}

module.exports = VeriSched;
