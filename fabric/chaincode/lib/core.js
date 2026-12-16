'use strict';

// The VeriSched ledger logic as pure functions (D-47): receipt validation and status, Ed25519
// signature checks, four-dimension trust with evidence-age decay, the dispute registry with the
// urgent detector, operator deposits and epoch Merkle roots. It is a line-for-line port of
// verisched/trust.py, disputes.py, records.py and ledger.py, held equal to them by
// tests/test_fabric_parity.py. The chaincode (verisched.js) persists this state on Fabric; the
// bridge's mock mode runs it in memory.
//
// Everything here is deterministic - no clock, no randomness - because every endorsing peer must
// compute the same result. Times come from the records themselves (simulation seconds).

const crypto = require('crypto');

const DIMS = ['correctness', 'timeliness', 'honesty', 'availability'];
const CLASS_INDEX = { safety_critical: 0, efficiency: 1, best_effort: 2 };

function clip(x, lo = 0, hi = 1) {
    return x < lo ? lo : (x > hi ? hi : x);
}

// ---------------------------------------------------------------------------------- trust

function newNode(nodeId, operatorId, prior, now) {
    const values = {}, history = {}, mass = {}, last = {};
    for (const d of DIMS) { values[d] = prior; history[d] = prior; mass[d] = 0; last[d] = now; }
    return { nodeId, operatorId, prior, registeredAt: now, values, history, mass, last,
             violations: [], evidenceCount: 0 };
}

function aged(node, dim, now, t) {
    const age = Math.max(0, now - node.last[dim]);
    const value = node.values[dim];
    const rate = value >= node.prior ? t.alpha_good : t.alpha_bad;
    const drifted = node.prior + (value - node.prior) * Math.exp(-rate * age);
    const mass = node.mass[dim] * Math.exp(-t.alpha_mass * age);
    return [drifted, mass];
}

function steps(criticality, t) {
    const i = CLASS_INDEX[criticality];
    if (i === undefined) return [t.delta_up, t.delta_down];
    return [t.delta_up * t.severity_up[i], Math.min(1, t.delta_down * t.severity_down[i])];
}

// TrustState._apply_global. Returns a violation record or null.
function observe(node, dim, r, now, criticality, t) {
    const [up, down] = steps(criticality, t);
    let [value, mass] = aged(node, dim, now, t);
    const wasAbove = value >= t.violation_threshold;
    if (r > t.sigma_hi) {
        const rHat = (r - t.sigma_hi) / (1 - t.sigma_hi);
        value = value + up * rHat * (1 - value);
    } else if (r < t.sigma_lo) {
        const rHat = (t.sigma_lo - r) / t.sigma_lo;
        value = value - down * rHat * value;
    }
    node.history[dim] = (mass * node.history[dim] + r) / (mass + 1);
    value = (1 - t.gamma_hist) * value + t.gamma_hist * node.history[dim];
    node.values[dim] = clip(value);
    node.mass[dim] = mass + 1;
    node.last[dim] = now;
    node.evidenceCount += 1;
    if (wasAbove && node.values[dim] < t.violation_threshold) {
        const v = { node_id: node.nodeId, operator_id: node.operatorId, dimension: dim, recorded_at: now };
        node.violations.push(v);
        return v;
    }
    return null;
}

// TrustState.read: a snapshot with decay applied to a copy.
function read(node, now, t) {
    const values = {}, confidence = {};
    let massSum = 0;
    for (const d of DIMS) {
        const [value, mass] = aged(node, d, now, t);
        values[d] = clip(value);
        massSum += mass;
        confidence[d] = mass / (mass + t.evidence_weight_k);
    }
    return {
        node_id: node.nodeId, operator_id: node.operatorId, values,
        uncertainty: 1 / (1 + massSum / DIMS.length),
        evidence_count: node.evidenceCount, violations: node.violations.length,
        as_of: now, confidence, evidence_weighted: t.evidence_weighted, prior: node.prior,
    };
}

// ------------------------------------------------------------------------------- receipts

const TOLERANCE_INFINITE = null;

function receiptStatus(r) {
    const tol = r.timestamp_tolerance_s === TOLERANCE_INFINITE ? Infinity : r.timestamp_tolerance_s;
    if (r.vehicle_signed_at !== null) {
        if (r.node_claim !== null && r.vehicle_signed_at - r.node_claim.claimed_completed_at > tol) {
            return 'disputed';
        }
        return 'corroborated';
    }
    if (r.node_claim === null) return 'uncontested';
    // Relay check: the filing RSU relayed no result, so the node's delivery claim is false.
    if (r.relay_check && r.result_hash === null) return 'uncontested';
    return 'disputed';
}

// Receipt.validate: returns null when valid, else the reason.
function validateReceipt(r) {
    if (r.attestor_rsu_id === r.node_id) return 'the attesting RSU is the serving node';
    if (r.signers.includes(r.node_id)) return 'the subject signed its own receipt';
    if (!r.signers.includes(r.attestor_rsu_id)) return 'missing the attesting RSU signature';
    if (r.vehicle_signed_at !== null && !r.signers.includes(r.vehicle_id)) {
        return 'vehicle time without the vehicle signature';
    }
    if (r.attestor_operator === r.subject_operator) return 'attestor and subject share an operator';
    if (r.clock_source !== 'gps') return 'timestamps must be GPS time';
    return null;
}

function f6(x) { return x.toFixed(6); }

// crypto.message in Python: the exact bytes every signer commits to.
function receiptMessage(r) {
    return [r.task_id, r.node_id, r.vehicle_id, r.attestor_rsu_id, r.subject_operator,
            r.attestor_operator, f6(r.assigned_at), f6(r.deadline_at),
            r.vehicle_signed_at === null ? 'None' : f6(r.vehicle_signed_at),
            r.result_hash === null ? 'None' : r.result_hash,
            r.node_claim === null ? 'None' : f6(r.node_claim.claimed_completed_at),
            r.urgent ? 'True' : 'False'].join('|');
}

const SPKI_PREFIX = Buffer.from('302a300506032b6570032100', 'hex');

function verifySignatures(r, keys) {
    const sigs = {};
    for (const [party, b64] of r.signatures || []) sigs[party] = b64;
    const msg = Buffer.from(receiptMessage(r));
    for (const party of r.signers) {
        if (!(party in sigs) || !(party in keys)) return false;
        const key = crypto.createPublicKey({
            key: Buffer.concat([SPKI_PREFIX, Buffer.from(keys[party], 'base64')]), format: 'der', type: 'spki',
        });
        if (!crypto.verify(null, msg, key, Buffer.from(sigs[party], 'base64'))) return false;
    }
    return true;
}

// ------------------------------------------------------------------------------- disputes

function newParty() { return { interactions_with: {}, disputes_with: {}, flagged: false }; }

function newRegistry() { return { nodes: {}, vehicles: {}, urgent: {}, last_decay_at: null }; }

function party(book, id) {
    if (!(id in book)) book[id] = newParty();
    return book[id];
}

function add(map, key, v) { map[key] = (map[key] || 0) + v; }

function recordDispute(reg, r) {
    const disputed = receiptStatus(r) === 'disputed';
    const node = party(reg.nodes, r.node_id), vehicle = party(reg.vehicles, r.vehicle_id);
    add(node.interactions_with, r.vehicle_id, 1);
    add(vehicle.interactions_with, r.node_id, 1);
    if (disputed) {
        add(node.disputes_with, r.vehicle_id, 1);
        add(vehicle.disputes_with, r.node_id, 1);
    }
    if (r.urgent) {
        const book = party(reg.urgent, r.node_id);
        add(book.interactions_with, r.vehicle_id, 1);
        if (disputed) add(book.disputes_with, r.vehicle_id, 1);
    }
}

function decayParty(p, factor, floor) {
    for (const book of [p.interactions_with, p.disputes_with]) {
        for (const cp of Object.keys(book)) {
            book[cp] *= factor;
            if (book[cp] < floor) delete book[cp];
        }
    }
}

function residual(p, exclude) {
    let interactions = 0, disputes = 0, disputing = 0, distinct = 0;
    for (const [cp, n] of Object.entries(p.interactions_with)) if (!exclude.has(cp)) { interactions += n; distinct += 1; }
    for (const [cp, n] of Object.entries(p.disputes_with)) if (!exclude.has(cp)) { disputes += n; disputing += 1; }
    return [interactions, disputes, disputing, distinct ? disputing / distinct : 0];
}

function exceeds(p, exclude, d) {
    const [interactions, disputes, disputing, coverage] = residual(p, exclude);
    if (interactions < d.min_interactions || disputing < d.min_counterparties) return false;
    if (coverage <= d.coverage_threshold) return false;
    return disputes / interactions > d.rate_threshold;
}

// DisputeRegistry.recompute.
function recompute(reg, now, d) {
    if (!(d.detector_enabled || d.urgent_detector)) return;
    if (reg.last_decay_at === null) {
        reg.last_decay_at = now;
    } else {
        const elapsed = now - reg.last_decay_at;
        reg.last_decay_at = now;
        if (elapsed > 0 && d.decay_half_life_s > 0) {
            const factor = Math.pow(0.5, elapsed / d.decay_half_life_s);
            for (const book of [reg.nodes, reg.vehicles, reg.urgent]) {
                for (const p of Object.values(book)) decayParty(p, factor, d.mass_floor);
            }
        }
    }
    for (const p of Object.values(reg.nodes)) p.flagged = false;
    for (const p of Object.values(reg.vehicles)) p.flagged = false;
    if (d.urgent_detector) {
        const withholding = new Set(Object.keys(reg.vehicles).filter((v) => exceeds(reg.vehicles[v], new Set(), d)));
        for (const p of Object.values(reg.urgent)) {
            if (d.urgent_sticky && p.flagged) continue;
            const [interactions, disputes, disputing, coverage] = residual(p, withholding);
            p.flagged = interactions >= d.urgent_min_interactions && disputing >= d.min_counterparties
                && coverage > d.urgent_coverage_threshold && disputes / interactions > d.urgent_rate_threshold;
        }
    }
    if (!d.detector_enabled) return;
    for (let round = 0; round < d.max_rounds; round++) {
        let changed = false;
        const flaggedVehicles = new Set(Object.keys(reg.vehicles).filter((v) => reg.vehicles[v].flagged));
        for (const p of Object.values(reg.nodes)) {
            if (!p.flagged && exceeds(p, flaggedVehicles, d)) { p.flagged = true; changed = true; }
        }
        const flaggedNodes = new Set(Object.keys(reg.nodes).filter((n) => reg.nodes[n].flagged));
        for (const p of Object.values(reg.vehicles)) {
            if (!p.flagged && exceeds(p, flaggedNodes, d)) { p.flagged = true; changed = true; }
        }
        if (!changed) break;
    }
}

function nodeFlagged(reg, nodeId, d) {
    if (d.urgent_detector && reg.urgent[nodeId] && reg.urgent[nodeId].flagged) return true;
    if (!d.detector_enabled) return false;
    return Boolean(reg.nodes[nodeId] && reg.nodes[nodeId].flagged);
}

// --------------------------------------------------------------------------------- epochs

function sha256(s) { return crypto.createHash('sha256').update(s).digest('hex'); }

// batching.merkle_root: leaves sorted by key, odd leaf paired with itself.
function merkleRoot(leaves) {
    if (leaves.length === 0) return sha256('');
    let level = [...leaves].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
        .map(([k, p]) => sha256(`${k}\u0000${p}`));
    while (level.length > 1) {
        const next = [];
        for (let i = 0; i < level.length; i += 2) next.push(sha256(level[i] + (level[i + 1] || level[i])));
        level = next;
    }
    return level[0];
}

function standing(state, operatorId, cfg) {
    if (!cfg.operators.enabled) return 1;
    return Math.max(0, 1 - (state.slashed[operatorId] || 0) / cfg.operators.deposit);
}

// Apply one epoch's records, in order, to a state object:
//   { nodes: {id: node}, registry, keys: {party: b64}, slashed: {op: x}, stats }
// getNode/putNode let the chaincode load and persist nodes lazily; the mock passes plain maps.
function applyRecords(state, records, now, cfg, io) {
    const s = state.stats;
    for (const rec of records) {
        switch (rec.type) {
        case 'key':
            state.keys[rec.party] = rec.pubkey;
            break;
        case 'register': {
            if (io.getNode(rec.node_id)) break;
            const st = standing(state, rec.operator_id, cfg);
            if (st <= 0) { s.refused_registrations += 1; break; }
            io.putNode(rec.node_id, newNode(rec.node_id, rec.operator_id, cfg.trust.prior * (st < 1 ? st : 1), rec.at));
            s.registrations += 1;
            break;
        }
        case 'receipt': {
            // The relay check is a rule of the chain, read from its stored config, never from the filer.
            rec.relay_check = Boolean(cfg.disputes && cfg.disputes.relay_check);
            const why = validateReceipt(rec);
            if (why || (cfg.real_signatures && !verifySignatures(rec, state.keys))) {
                s.rejected_receipts += 1;
                break;
            }
            recordDispute(state.registry, rec);
            s.receipts += 1;
            break;
        }
        case 'trust': {
            const node = io.getNode(rec.node_id);
            if (!node) break;
            for (const [dim, r] of Object.entries(rec.evidence)) {
                const v = observe(node, dim, r, rec.observed_at, rec.criticality, cfg.trust);
                if (v) {
                    s.violations += 1;
                    if (cfg.operators.enabled) {
                        state.slashed[node.operatorId] = (state.slashed[node.operatorId] || 0) + cfg.operators.slash_per_violation;
                    }
                }
            }
            io.putNode(rec.node_id, node);
            s.trust_updates += 1;
            break;
        }
        default:
            s.other_records += 1;   // commitments, assignments, reschedules: recorded, no state
        }
    }
    recompute(state.registry, now, cfg.disputes);
    return merkleRoot(records.map((r, i) => [r.key || `${r.type}:${i}`, JSON.stringify(r)]));
}

function newStats() {
    return { epochs: 0, records: 0, registrations: 0, receipts: 0, rejected_receipts: 0,
             trust_updates: 0, violations: 0, refused_registrations: 0, other_records: 0 };
}

module.exports = {
    DIMS, clip, newNode, aged, observe, read, receiptStatus, validateReceipt, receiptMessage,
    verifySignatures, newRegistry, recordDispute, recompute, nodeFlagged, merkleRoot, standing,
    applyRecords, newStats,
};
