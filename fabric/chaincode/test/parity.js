'use strict';

// Runs a sequence of epochs through the chaincode core and prints the resulting views and flags,
// for tests/test_fabric_parity.py to compare against the Python simulator.
// Input on stdin: {cfg, epochs: [{now, records}], query: {now, ids}}.

const core = require('../lib/core');

let input = '';
process.stdin.on('data', (c) => { input += c; });
process.stdin.on('end', () => {
    const { cfg, epochs, query } = JSON.parse(input);
    const nodes = new Map();
    const state = { registry: core.newRegistry(), keys: {}, slashed: {}, stats: core.newStats() };
    const io = { getNode: (id) => nodes.get(id) || null, putNode: (id, n) => nodes.set(id, n) };
    const roots = epochs.map((e) => core.applyRecords(state, e.records, e.now, cfg, io));
    const views = {}, flags = [];
    for (const id of query.ids) {
        const node = nodes.get(id);
        if (!node) continue;
        views[id] = core.read(node, query.now, cfg.trust);
        if (core.nodeFlagged(state.registry, id, cfg.disputes)) flags.push(id);
    }
    process.stdout.write(JSON.stringify({ views, flags, stats: state.stats, roots }));
});
