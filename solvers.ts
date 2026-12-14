import { mulberry32 } from "./model.ts";
import type { Problem, ScenarioSet } from "./model.ts";
import {
    computeObjectiveFromDelays,
    earliestWindow,
    earliestWindowClose,
    evaluateObjective,
    vesselWeight,
} from "./eval.ts";

export type BudgetSpec =
    | { mode: "time"; ms: number }
    | { mode: "evals"; maxEvals: number };

export type SACalibMode =
    | "mean"
    | "q75"
    | "q50"
    | "q25_raw"
    | "q10_raw"
    | "mean_cap"
    | "q50_cap"
    | "q25_cap"
    | "q10_cap"
    | "obj_only"
    | "cold";

export interface SnapshotPoint {
    targetMs: number;
    actualMs: number;
    evals: number;
    trainCost: number;
    seq: Int32Array;
}

export interface SADiagnostics {
    calibMode: SACalibMode;
    rawStat: number;
    capVal: number;
    capBound: boolean;
    t0: number;
    tf: number;
    calibEvals: number;
    uphillProposals: number;
    uphillAccepts: number;
    downhillProposals: number;
    downhillAccepts: number;
    bestIter: number;
    warmHammingFrac: number;
    opCounts: [number, number, number]; // [Relocate, Swap, Convoy] actually applied
}

export interface SearchOptions {
    init?: "regret2" | "fcfs" | "random";
    pRelocate?: number;
    pSwap?: number;
    moveSpan?: number;
    regretWindow?: number;
    warmStart?: Int32Array;
    snapshotMs?: number[];
}

export interface SAOptions extends SearchOptions {
    calibMode?: SACalibMode;
    capCoeff?: number;
    calibSamples?: number;
}

export interface GAOptions extends SearchOptions {
    popSize?: number;
    pCrossover?: number;
    pMutation?: number;
}

export interface SearchResult {
    seq: Int32Array;
    cost: number;
    evals: number;
    partialEvals: number;
    initMs: number;
    calibMs: number;
    searchMs: number;
    totalMs: number;
    snapshots?: SnapshotPoint[];
    diag?: SADiagnostics;
}

export interface BnBResult {
    seq: Int32Array;
    cost: number;
    nodes: number;
    timedOut: boolean;
    certified: boolean;
    timeMs: number;
}

export function solveFCFS(prob: Problem): Int32Array {
    const seq = new Int32Array(prob.n);
    for (let i = 0; i < prob.n; i++) seq[i] = i;
    return seq;
}

export function randomPerm(n: number, rng: () => number): Int32Array {
    const seq = new Int32Array(n);
    for (let i = 0; i < n; i++) seq[i] = i;
    for (let i = n - 1; i > 0; i--) {
        const j = (rng() * (i + 1)) | 0;
        const tmp = seq[i];
        seq[i] = seq[j];
        seq[j] = tmp;
    }
    return seq;
}

export function defaultMoveSpan(n: number): number {
    return n <= 25 ? n - 1 : 18;
}

export function defaultRegretWindow(n: number): number {
    return n <= 25 ? n : 14;
}

export function permutationHammingFrac(a: Int32Array, b: Int32Array): number {
    const n = a.length;
    if (n === 0) return 0;
    let diff = 0;
    for (let i = 0; i < n; i++) {
        if (a[i] !== b[i]) diff++;
    }
    return diff / n;
}

// Returns moved vessel ID and actual operator executed: 0=Relocate, 1=Swap, 2=Convoy
export function proposeNeighbor(
    curr: Int32Array,
    cand: Int32Array,
    dir: Uint8Array,
    n: number,
    pRelocate: number,
    pSwap: number,
    moveSpan: number,
    rng: () => number
): { movedVessel: number; opUsed: 0 | 1 | 2 } {
    if (n <= 1) { cand.set(curr); return { movedVessel: curr[0], opUsed: 0 }; }
    const moveRoll = rng();
    const span = Math.max(1, Math.min(n - 1, moveSpan));

    if (moveRoll >= pRelocate + pSwap) {
        const idx = (rng() * n) | 0;
        const d = dir[curr[idx]];
        let start = idx;
        let end = idx;
        while (start > 0 && dir[curr[start - 1]] === d) start--;
        while (end < n - 1 && dir[curr[end + 1]] === d) end++;

        const blen = end - start + 1;
        const rem = n - blen;
        if (rem > 0) {
            const lo = Math.max(0, start - span);
            const hi = Math.min(rem, start + span);
            const choices = hi - lo;
            if (choices > 0) {
                let pos = lo + ((rng() * choices) | 0);
                if (pos >= start) pos++;
                let w = 0;
                let rCount = 0;
                for (let k = 0; k < n; k++) {
                    if (k >= start && k <= end) continue;
                    if (rCount === pos) {
                        for (let b = start; b <= end; b++) cand[w++] = curr[b];
                    }
                    cand[w++] = curr[k];
                    rCount++;
                }
                if (rCount === pos) {
                    for (let b = start; b <= end; b++) cand[w++] = curr[b];
                }
                return { movedVessel: curr[start], opUsed: 2 };
            }
        }
    } else if (moveRoll >= pRelocate) {
        cand.set(curr);
        const u = (rng() * n) | 0;
        const lo = Math.max(0, u - span);
        const hi = Math.min(n - 1, u + span);
        let v = lo + ((rng() * (hi - lo)) | 0);
        if (v >= u) v++;
        const tmp = cand[u];
        cand[u] = cand[v];
        cand[v] = tmp;
        return { movedVessel: tmp, opUsed: 1 };
    }

    cand.set(curr);
    const u = (rng() * n) | 0;
    const lo = Math.max(0, u - span);
    const hi = Math.min(n - 1, u + span);
    let v = lo + ((rng() * (hi - lo)) | 0);
    if (v >= u) v++;
    const val = cand[u];
    if (u < v) {
        for (let k = u; k < v; k++) cand[k] = cand[k + 1];
    } else {
        for (let k = u; k > v; k--) cand[k] = cand[k - 1];
    }
    cand[v] = val;
    return { movedVessel: val, opUsed: 0 };
}

export function orderCrossover(
    p1: Int32Array,
    p2: Int32Array,
    child: Int32Array,
    inSeg: Uint8Array,
    n: number,
    rng: () => number
): void {
    if (n <= 1) { child.set(p1); return; }
    inSeg.fill(0);
    const maxLen = Math.min(n - 1, 24);
    const segLen = 2 + ((rng() * Math.max(1, maxLen - 1)) | 0);
    const a = (rng() * (n - segLen + 1)) | 0;
    const b = a + segLen - 1;

    for (let i = a; i <= b; i++) {
        const g = p1[i];
        child[i] = g;
        inSeg[g] = 1;
    }

    let write = (b + 1) % n;
    let read = (b + 1) % n;
    let remaining = n - segLen;
    while (remaining > 0) {
        const g = p2[read];
        if (!inSeg[g]) {
            child[write] = g;
            write = (write + 1) % n;
            remaining--;
        }
        read = (read + 1) % n;
    }
}

export function solveEarliestTideClosure(prob: Problem): Int32Array {
    const n = prob.n;
    const seq = new Int32Array(n);
    const used = new Uint8Array(n);
    const readyBuf = new Float64Array(n);
    const hSame = prob.cfg.hSame;
    const revGap = prob.cfg.transitTime + prob.cfg.hRev;

    let prevDir = 0;
    let prevEntry = 0;

    for (let step = 0; step < n; step++) {
        let minReady = Infinity;
        for (let i = 0; i < n; i++) {
            if (used[i]) continue;
            let r = prob.nomArrival[i];
            if (step > 0) {
                const clear = prob.dir[i] === prevDir ? prevEntry + hSame : prevEntry + revGap;
                if (clear > r) r = clear;
            }
            readyBuf[i] = r;
            if (r < minReady) minReady = r;
        }

        let best = -1;
        let bestClose = Infinity;
        let bestReady = Infinity;
        const lookahead = minReady + prob.cfg.transitTime;

        for (let i = 0; i < n; i++) {
            if (used[i] || readyBuf[i] > lookahead) continue;
            const close = earliestWindowClose(prob, i, readyBuf[i]);
            if (
                best === -1 ||
                close < bestClose ||
                (close === bestClose && readyBuf[i] < bestReady)
            ) {
                bestClose = close;
                bestReady = readyBuf[i];
                best = i;
            }
        }

        seq[step] = best;
        used[best] = 1;
        prevEntry = earliestWindow(prob, best, readyBuf[best]);
        prevDir = prob.dir[best];
    }
    return seq;
}

function buildPrefixCache(
    prob: Problem,
    seq: Int32Array,
    len: number,
    scen: ScenarioSet,
    weights: Float64Array,
    stride: number,
    prefCost: Float64Array,
    prefEntry: Float64Array,
    prefDir: Uint8Array
): void {
    const n = prob.n;
    const m = scen.m;
    const arrivals = scen.arrivals;
    const dir = prob.dir;
    const hSame = prob.cfg.hSame;
    const revGap = prob.cfg.transitTime + prob.cfg.hRev;

    for (let s = 0; s < m; s++) {
        const arrOff = s * n;
        const pOff = s * stride;
        let cost = 0;
        let pDir = 0;
        let pEntry = 0;
        prefCost[pOff] = 0;
        prefEntry[pOff] = 0;
        prefDir[pOff] = 0;

        for (let p = 0; p < len; p++) {
            const i = seq[p];
            const arr = arrivals[arrOff + i];
            let ready = arr;
            if (p > 0) {
                const clear = dir[i] === pDir ? pEntry + hSame : pEntry + revGap;
                if (clear > ready) ready = clear;
            }
            const entry = earliestWindow(prob, i, ready);
            cost += weights[i] * (entry - arr);
            pDir = dir[i];
            pEntry = entry;
            prefCost[pOff + p + 1] = cost;
            prefEntry[pOff + p + 1] = pEntry;
            prefDir[pOff + p + 1] = pDir;
        }
    }
}

function evalInsertCached(
    prob: Problem,
    seq: Int32Array,
    len: number,
    v: number,
    p: number,
    scen: ScenarioSet,
    weights: Float64Array,
    alpha: number,
    lambda: number,
    stride: number,
    prefCost: Float64Array,
    prefEntry: Float64Array,
    prefDir: Uint8Array,
    scratch: Float64Array
): number {
    const n = prob.n;
    const m = scen.m;
    const arrivals = scen.arrivals;
    const dir = prob.dir;
    const hSame = prob.cfg.hSame;
    const revGap = prob.cfg.transitTime + prob.cfg.hRev;

    let sum = 0;
    for (let s = 0; s < m; s++) {
        const arrOff = s * n;
        const idx = s * stride + p;
        let cost = prefCost[idx];
        let pEntry = prefEntry[idx];
        let pDir = prefDir[idx];

        const arrV = arrivals[arrOff + v];
        let readyV = arrV;
        if (p > 0) {
            const clear = dir[v] === pDir ? pEntry + hSame : pEntry + revGap;
            if (clear > readyV) readyV = clear;
        }
        const entryV = earliestWindow(prob, v, readyV);
        cost += weights[v] * (entryV - arrV);
        pDir = dir[v];
        pEntry = entryV;

        for (let q = p; q < len; q++) {
            const i = seq[q];
            const arr = arrivals[arrOff + i];
            const clear = dir[i] === pDir ? pEntry + hSame : pEntry + revGap;
            const ready = clear > arr ? clear : arr;
            const entry = earliestWindow(prob, i, ready);
            cost += weights[i] * (entry - arr);
            pDir = dir[i];
            pEntry = entry;
        }

        scratch[s] = cost;
        sum += cost;
    }

    return computeObjectiveFromDelays(scratch, m, sum, alpha, lambda);
}

export function solveRegret2(
    prob: Problem,
    scen: ScenarioSet,
    alpha: number,
    lambda: number,
    windowSize = 14
): Int32Array {
    const n = prob.n;
    const m = scen.m;
    const weights = new Float64Array(n);
    for (let i = 0; i < n; i++) weights[i] = vesselWeight(prob, i);

    const seq = new Int32Array(n);
    const used = new Uint8Array(n);
    const scratch = new Float64Array(m);

    const stride = n + 1;
    const prefCost = new Float64Array(m * stride);
    const prefEntry = new Float64Array(m * stride);
    const prefDir = new Uint8Array(m * stride);

    for (let len = 0; len < n; len++) {
        if (len === 0) {
            let chosen = 0;
            let bestArr = prob.nomArrival[0];
            for (let v = 1; v < n; v++) {
                if (prob.nomArrival[v] < bestArr) {
                    bestArr = prob.nomArrival[v];
                    chosen = v;
                }
            }
            seq[0] = chosen;
            used[chosen] = 1;
            continue;
        }

        buildPrefixCache(prob, seq, len, scen, weights, stride, prefCost, prefEntry, prefDir);

        const pStart = windowSize > 0 && len > windowSize ? len - windowSize : 0;
        let chosen = -1;
        let chosenPos = 0;
        let bestRegret = -Infinity;
        let chosenBestCost = Infinity;
        let candCount = 0;

        for (let v = 0; v < n; v++) {
            if (used[v]) continue;
            if (windowSize > 0 && candCount >= windowSize) break;
            candCount++;

            let c1 = Infinity;
            let c2 = Infinity;
            let p1 = pStart;

            for (let p = pStart; p <= len; p++) {
                const obj = evalInsertCached(
                    prob,
                    seq,
                    len,
                    v,
                    p,
                    scen,
                    weights,
                    alpha,
                    lambda,
                    stride,
                    prefCost,
                    prefEntry,
                    prefDir,
                    scratch
                );
                if (obj < c1) {
                    c2 = c1;
                    c1 = obj;
                    p1 = p;
                } else if (obj < c2) {
                    c2 = obj;
                }
            }

            const regret = c2 - c1;
            if (regret > bestRegret || (regret === bestRegret && c1 < chosenBestCost)) {
                bestRegret = regret;
                chosenBestCost = c1;
                chosen = v;
                chosenPos = p1;
            }
        }

        for (let k = len; k > chosenPos; k--) seq[k] = seq[k - 1];
        seq[chosenPos] = chosen;
        used[chosen] = 1;
    }

    return seq;
}

function initSequence(
    prob: Problem,
    scen: ScenarioSet,
    alpha: number,
    lambda: number,
    opts: SearchOptions | undefined,
    rng: () => number
): { seq: Int32Array; initMs: number } {
    const t0 = performance.now();
    const mode = opts?.init ?? "regret2";
    const regWin = opts?.regretWindow ?? defaultRegretWindow(prob.n);
    const seq =
        mode === "random"
            ? randomPerm(prob.n, rng)
            : opts?.warmStart
              ? new Int32Array(opts.warmStart)
              : mode === "regret2"
                ? solveRegret2(prob, scen, alpha, lambda, regWin)
                : solveFCFS(prob);
    return { seq, initMs: performance.now() - t0 };
}

function recordSnapshots(
    targets: number[] | undefined,
    nextIdx: number,
    elapsedMs: number,
    evals: number,
    bestCost: number,
    bestSeq: Int32Array,
    out: SnapshotPoint[]
): number {
    if (!targets) return nextIdx;
    while (nextIdx < targets.length && elapsedMs >= targets[nextIdx]) {
        out.push({
            targetMs: targets[nextIdx],
            actualMs: elapsedMs,
            evals,
            trainCost: bestCost,
            seq: new Int32Array(bestSeq),
        });
        nextIdx++;
    }
    return nextIdx;
}

function finalizeSnapshots(
    targets: number[] | undefined,
    nextIdx: number,
    elapsedMs: number,
    evals: number,
    bestCost: number,
    bestSeq: Int32Array,
    out: SnapshotPoint[]
): void {
    if (!targets) return;
    while (nextIdx < targets.length && targets[nextIdx] <= elapsedMs) {
        out.push({
            targetMs: targets[nextIdx],
            actualMs: elapsedMs,
            evals,
            trainCost: bestCost,
            seq: new Int32Array(bestSeq),
        });
        nextIdx++;
    }
}

export function solveLAHC(
    prob: Problem,
    scen: ScenarioSet,
    alpha: number,
    lambda: number,
    Lh: number,
    budget: BudgetSpec,
    seed: number,
    opts?: SearchOptions
): SearchResult {
    const tTotal0 = performance.now();
    const n = prob.n;
    const rng = mulberry32(seed);
    const scratch = new Float64Array(scen.m);

    const pRelocate = opts?.pRelocate ?? 0.45;
    const pSwap = opts?.pSwap ?? 0.30;
    const moveSpan = opts?.moveSpan ?? defaultMoveSpan(n);

    const { seq: curr, initMs } = initSequence(prob, scen, alpha, lambda, opts, rng);
    const best = new Int32Array(curr);
    const cand = new Int32Array(n);

    const tSearch0 = performance.now();
    let currCost = evaluateObjective(prob, curr, n, scen, alpha, lambda, scratch);
    let bestCost = currCost;
    let evals = 1;

    const snapshots: SnapshotPoint[] = [];
    let snapIdx = 0;

    if (n <= 1) {
        const searchMs = performance.now() - tSearch0;
        finalizeSnapshots(opts?.snapshotMs, snapIdx, searchMs, evals, bestCost, best, snapshots);
        return {
            seq: best,
            cost: bestCost,
            evals,
            partialEvals: 0,
            initMs,
            calibMs: 0,
            searchMs,
            totalMs: performance.now() - tTotal0,
            snapshots: opts?.snapshotMs ? snapshots : undefined,
        };
    }

    const history = new Float64Array(Lh);
    history.fill(currCost);
    const dir = prob.dir;
    const deadline = budget.mode === "time" ? tSearch0 + budget.ms : Infinity;
    const maxEvals = budget.mode === "evals" ? budget.maxEvals : Infinity;

    let step = 0;
    while (evals < maxEvals) {
        if ((step & 15) === 0) {
            const now = performance.now();
            if (opts?.snapshotMs) {
                snapIdx = recordSnapshots(
                    opts.snapshotMs,
                    snapIdx,
                    now - tSearch0,
                    evals,
                    bestCost,
                    best,
                    snapshots
                );
            }
            if (now >= deadline) break;
        }

        proposeNeighbor(curr, cand, dir, n, pRelocate, pSwap, moveSpan, rng);
        const candCost = evaluateObjective(prob, cand, n, scen, alpha, lambda, scratch);
        evals++;

        const slot = step % Lh;
        if (candCost <= history[slot] || candCost <= currCost) {
            curr.set(cand);
            currCost = candCost;
            if (currCost < bestCost) {
                best.set(curr);
                bestCost = currCost;
            }
        }
        history[slot] = currCost;
        step++;
    }

    const searchMs = performance.now() - tSearch0;
    finalizeSnapshots(opts?.snapshotMs, snapIdx, searchMs, evals, bestCost, best, snapshots);

    return {
        seq: best,
        cost: bestCost,
        evals,
        partialEvals: 0,
        initMs,
        calibMs: 0,
        searchMs,
        totalMs: performance.now() - tTotal0,
        snapshots: opts?.snapshotMs ? snapshots : undefined,
    };
}

export function solveSA(
    prob: Problem,
    scen: ScenarioSet,
    alpha: number,
    lambda: number,
    budget: BudgetSpec,
    seed: number,
    opts?: SAOptions
): SearchResult {
    const tTotal0 = performance.now();
    const n = prob.n;
    const rng = mulberry32(seed);
    const scratch = new Float64Array(scen.m);

    const pRelocate = opts?.pRelocate ?? 0.45;
    const pSwap = opts?.pSwap ?? 0.30;
    const moveSpan = opts?.moveSpan ?? defaultMoveSpan(n);
    const calibMode: SACalibMode = opts?.calibMode ?? "q25_cap";
    const capCoeff = opts?.capCoeff ?? 0.004;
    const calibSamples = opts?.calibSamples ?? 40;

    const { seq: curr, initMs } = initSequence(prob, scen, alpha, lambda, opts, rng);
    const warmRef = new Int32Array(curr);
    const best = new Int32Array(curr);
    const cand = new Int32Array(n);

    const tSearch0 = performance.now();
    const deadline = budget.mode === "time" ? tSearch0 + budget.ms : Infinity;
    const maxEvals = budget.mode === "evals" ? budget.maxEvals : Infinity;

    let currCost = evaluateObjective(prob, curr, n, scen, alpha, lambda, scratch);
    let bestCost = currCost;
    let evals = 1;

    const dir = prob.dir;
    const opCounts: [number, number, number] = [0, 0, 0];
    let uphillProposals = 0;
    let uphillAccepts = 0;
    let downhillProposals = 0;
    let downhillAccepts = 0;
    let bestIter = 0;
    const snapshots: SnapshotPoint[] = [];
    let snapIdx = 0;

    if (n <= 1) {
        const searchMs = performance.now() - tSearch0;
        return {
            seq: best,
            cost: bestCost,
            evals,
            partialEvals: 0,
            initMs,
            calibMs: 0,
            searchMs,
            totalMs: performance.now() - tTotal0,
        };
    }

    // Zero-temperature cold descent (no calibration probes spent)
    if (calibMode === "cold") {
        let step = 0;
        while (evals < maxEvals) {
            if ((step & 15) === 0) {
                const now = performance.now();
                if (opts?.snapshotMs) {
                    snapIdx = recordSnapshots(
                        opts.snapshotMs,
                        snapIdx,
                        now - tSearch0,
                        evals,
                        bestCost,
                        best,
                        snapshots
                    );
                }
                if (now >= deadline) break;
            }
            const mv = proposeNeighbor(curr, cand, dir, n, pRelocate, pSwap, moveSpan, rng);
            opCounts[mv.opUsed]++;
            const candCost = evaluateObjective(prob, cand, n, scen, alpha, lambda, scratch);
            evals++;
            const delta = candCost - currCost;
            if (delta <= 0) {
                downhillProposals++;
                downhillAccepts++;
                curr.set(cand);
                currCost = candCost;
                if (currCost < bestCost) {
                    best.set(curr);
                    bestCost = currCost;
                    bestIter = evals;
                }
            } else {
                uphillProposals++;
            }
            step++;
        }

        const searchMs = performance.now() - tSearch0;
        finalizeSnapshots(opts?.snapshotMs, snapIdx, searchMs, evals, bestCost, best, snapshots);
        return {
            seq: best,
            cost: bestCost,
            evals,
            partialEvals: 0,
            initMs,
            calibMs: 0,
            searchMs,
            totalMs: performance.now() - tTotal0,
            snapshots: opts?.snapshotMs ? snapshots : undefined,
            diag: {
                calibMode,
                rawStat: 0,
                capVal: 0,
                capBound: false,
                t0: 0,
                tf: 0,
                calibEvals: 0,
                uphillProposals,
                uphillAccepts,
                downhillProposals,
                downhillAccepts,
                bestIter,
                warmHammingFrac: permutationHammingFrac(warmRef, best),
                opCounts,
            },
        };
    }

    // Calibration phase (0 probes for obj_only; calibSamples probes for quantile/mean modes)
    const tCalib0 = performance.now();
    const capVal = Math.max(1.0, currCost * capCoeff);
    let rawStat = capVal;
    let baseDelta = capVal;
    let capBound = false;
    let calibEvals = 0;

    if (calibMode === "obj_only") {
        rawStat = capVal;
        baseDelta = capVal;
        capBound = false;
    } else {
        const posDeltas: number[] = [];
        const probeLimit = Math.min(calibSamples, Math.max(0, maxEvals - evals));
        for (let s = 0; s < probeLimit && performance.now() < deadline; s++) {
            const mv = proposeNeighbor(curr, cand, dir, n, pRelocate, pSwap, moveSpan, rng);
            const c = evaluateObjective(prob, cand, n, scen, alpha, lambda, scratch);
            evals++;
            calibEvals++;
            if (c > currCost) {
                posDeltas.push(c - currCost);
            } else if (c < bestCost) {
                // Keep any improving neighbor discovered during probing so probes aren't wasted
                bestCost = c;
                best.set(cand);
                bestIter = evals;
            }
        }
        posDeltas.sort((a, b) => a - b);

        if (posDeltas.length > 0) {
            if (calibMode === "mean" || calibMode === "mean_cap") {
                let s = 0;
                for (let i = 0; i < posDeltas.length; i++) s += posDeltas[i];
                rawStat = s / posDeltas.length;
            } else if (calibMode === "q75") {
                rawStat = posDeltas[(posDeltas.length * 0.75) | 0];
            } else if (calibMode === "q50" || calibMode === "q50_cap") {
                rawStat = posDeltas[(posDeltas.length * 0.50) | 0];
            } else if (calibMode === "q10_raw" || calibMode === "q10_cap") {
                rawStat = posDeltas[(posDeltas.length * 0.10) | 0];
            } else {
                rawStat = posDeltas[(posDeltas.length * 0.25) | 0];
            }
        } else {
            rawStat = Math.max(1.0, currCost * 0.002);
        }

        const isCapped =
            calibMode === "mean_cap" ||
            calibMode === "q50_cap" ||
            calibMode === "q25_cap" ||
            calibMode === "q10_cap";
        if (isCapped && rawStat > capVal) {
            baseDelta = capVal;
            capBound = true;
        } else {
            baseDelta = rawStat;
            capBound = false;
        }
    }
    const calibMs = performance.now() - tCalib0;

    const t0 = Math.max(1.0, baseDelta / Math.LN2);
    const tf = Math.max(0.1, t0 * 0.005);
    const logRatio = Math.log(tf / t0);

    const annealStart = performance.now();
    const annealTimeBudget = Math.max(1, deadline - annealStart);
    const annealEvalBudget = Math.max(1, maxEvals - evals);
    let temp = t0;
    let step = 0;

    while (evals < maxEvals) {
        if ((step & 15) === 0) {
            const now = performance.now();
            snapIdx = recordSnapshots(opts?.snapshotMs, snapIdx, now - tSearch0, evals, bestCost, best, snapshots);
            if (budget.mode === "time") {
                if (now >= deadline) break;
                const frac = Math.min(1, (now - annealStart) / annealTimeBudget);
                temp = t0 * Math.exp(logRatio * frac);
            } else {
                const frac = Math.min(1, step / annealEvalBudget);
                temp = t0 * Math.exp(logRatio * frac);
            }
        }

        const mv = proposeNeighbor(curr, cand, dir, n, pRelocate, pSwap, moveSpan, rng);
        opCounts[mv.opUsed]++;
        const candCost = evaluateObjective(prob, cand, n, scen, alpha, lambda, scratch);
        evals++;
        const delta = candCost - currCost;

        if (delta <= 0) {
            downhillProposals++;
            downhillAccepts++;
            curr.set(cand);
            currCost = candCost;
            if (currCost < bestCost) {
                best.set(curr);
                bestCost = currCost;
                bestIter = evals;
            }
        } else {
            uphillProposals++;
            if (rng() < Math.exp(-delta / temp)) {
                uphillAccepts++;
                curr.set(cand);
                currCost = candCost;
            }
        }
        step++;
    }

    const searchMs = performance.now() - tSearch0;
    finalizeSnapshots(opts?.snapshotMs, snapIdx, searchMs, evals, bestCost, best, snapshots);
    return {
        snapshots: opts?.snapshotMs ? snapshots : undefined,
        seq: best,
        cost: bestCost,
        evals,
        partialEvals: 0,
        initMs,
        calibMs,
        searchMs,
        totalMs: performance.now() - tTotal0,
        diag: {
            calibMode,
            rawStat,
            capVal,
            capBound,
            t0,
            tf,
            calibEvals,
            uphillProposals,
            uphillAccepts,
            downhillProposals,
            downhillAccepts,
            bestIter,
            warmHammingFrac: permutationHammingFrac(warmRef, best),
            opCounts,
        },
    };
}

export function solveTabu(
    prob: Problem,
    scen: ScenarioSet,
    alpha: number,
    lambda: number,
    budget: BudgetSpec,
    seed: number,
    opts?: SearchOptions & { candListSize?: number }
): SearchResult {
    const tTotal0 = performance.now();
    const n = prob.n;
    const rng = mulberry32(seed);
    const scratch = new Float64Array(scen.m);

    const pRelocate = opts?.pRelocate ?? 0.45;
    const pSwap = opts?.pSwap ?? 0.30;
    const moveSpan = opts?.moveSpan ?? defaultMoveSpan(n);
    const candListSize = opts?.candListSize ?? 20;

    const { seq: curr, initMs } = initSequence(prob, scen, alpha, lambda, opts, rng);
    const best = new Int32Array(curr);
    const cand = new Int32Array(n);
    const bestCand = new Int32Array(n);
    const fallbackCand = new Int32Array(n);
    const tabuUntil = new Int32Array(n);
    const dir = prob.dir;

    const tSearch0 = performance.now();
    const deadline = budget.mode === "time" ? tSearch0 + budget.ms : Infinity;
    const maxEvals = budget.mode === "evals" ? budget.maxEvals : Infinity;

    let bestCost = evaluateObjective(prob, curr, n, scen, alpha, lambda, scratch);
    let evals = 1;
    const snapshots: SnapshotPoint[] = [];
    let snapIdx = 0;

    if (n <= 1) {
        const searchMs = performance.now() - tSearch0;
        finalizeSnapshots(opts?.snapshotMs, snapIdx, searchMs, evals, bestCost, best, snapshots);
        return {
            seq: best,
            cost: bestCost,
            evals,
            partialEvals: 0,
            initMs,
            calibMs: 0,
            searchMs,
            totalMs: performance.now() - tTotal0,
            snapshots: opts?.snapshotMs ? snapshots : undefined,
        };
    }

    let step = 0;
    while (evals < maxEvals && performance.now() < deadline) {
        step++;
        let bestValidCost = Infinity;
        let bestValidVessel = -1;
        let bestFallbackCost = Infinity;
        let bestFallbackVessel = -1;

        for (let k = 0; k < candListSize && evals < maxEvals; k++) {
            if ((k & 7) === 0) {
                const now = performance.now();
                if (opts?.snapshotMs) {
                    snapIdx = recordSnapshots(
                        opts.snapshotMs,
                        snapIdx,
                        now - tSearch0,
                        evals,
                        bestCost,
                        best,
                        snapshots
                    );
                }
                if (now >= deadline) break;
            }
            const mv = proposeNeighbor(curr, cand, dir, n, pRelocate, pSwap, moveSpan, rng);
            const cCost = evaluateObjective(prob, cand, n, scen, alpha, lambda, scratch);
            evals++;

            const isTabu = tabuUntil[mv.movedVessel] > step;
            const aspiration = cCost < bestCost - 1e-9;

            if ((!isTabu || aspiration) && cCost < bestValidCost) {
                bestValidCost = cCost;
                bestValidVessel = mv.movedVessel;
                bestCand.set(cand);
            }
            if (cCost < bestFallbackCost) {
                bestFallbackCost = cCost;
                bestFallbackVessel = mv.movedVessel;
                fallbackCand.set(cand);
            }
        }

        if (bestValidVessel !== -1) {
            curr.set(bestCand);
            tabuUntil[bestValidVessel] = step + 7 + ((rng() * 8) | 0);
            if (bestValidCost < bestCost) {
                bestCost = bestValidCost;
                best.set(curr);
            }
        } else if (bestFallbackVessel !== -1) {
            curr.set(fallbackCand);
            tabuUntil[bestFallbackVessel] = step + 7 + ((rng() * 8) | 0);
            if (bestFallbackCost < bestCost) {
                bestCost = bestFallbackCost;
                best.set(curr);
            }
        }
    }

    const searchMs = performance.now() - tSearch0;
    finalizeSnapshots(opts?.snapshotMs, snapIdx, searchMs, evals, bestCost, best, snapshots);
    return {
        seq: best,
        cost: bestCost,
        evals,
        partialEvals: 0,
        initMs,
        calibMs: 0,
        searchMs,
        totalMs: performance.now() - tTotal0,
        snapshots: opts?.snapshotMs ? snapshots : undefined,
    };
}

export function solveILS(
    prob: Problem,
    scen: ScenarioSet,
    alpha: number,
    lambda: number,
    budget: BudgetSpec,
    seed: number,
    opts?: SearchOptions
): SearchResult {
    const tTotal0 = performance.now();
    const n = prob.n;
    const rng = mulberry32(seed);
    const scratch = new Float64Array(scen.m);

    const pRelocate = opts?.pRelocate ?? 0.45;
    const pSwap = opts?.pSwap ?? 0.30;
    const moveSpan = opts?.moveSpan ?? defaultMoveSpan(n);
    const maxNoImprove = Math.min(80, Math.max(30, n));
    const kickSpan = Math.min(moveSpan, 8);

    const { seq: curr, initMs } = initSequence(prob, scen, alpha, lambda, opts, rng);
    const best = new Int32Array(curr);
    const work = new Int32Array(n);
    const cand = new Int32Array(n);
    const dir = prob.dir;

    const tSearch0 = performance.now();
    const deadline = budget.mode === "time" ? tSearch0 + budget.ms : Infinity;
    const maxEvals = budget.mode === "evals" ? budget.maxEvals : Infinity;

    let currCost = evaluateObjective(prob, curr, n, scen, alpha, lambda, scratch);
    let bestCost = currCost;
    let evals = 1;

    if (n <= 1) {
        return {
            seq: best,
            cost: bestCost,
            evals,
            partialEvals: 0,
            initMs,
            calibMs: 0,
            searchMs: performance.now() - tSearch0,
            totalMs: performance.now() - tTotal0,
        };
    }

    const localSearch = (seqBuf: Int32Array, startCost: number): number => {
        let c = startCost;
        let noImp = 0;
        while (noImp < maxNoImprove && evals < maxEvals) {
            if ((evals & 15) === 0 && performance.now() >= deadline) break;
            proposeNeighbor(seqBuf, cand, dir, n, pRelocate, pSwap, moveSpan, rng);
            const cc = evaluateObjective(prob, cand, n, scen, alpha, lambda, scratch);
            evals++;
            if (cc < c - 1e-9) {
                seqBuf.set(cand);
                c = cc;
                noImp = 0;
            } else {
                noImp++;
            }
        }
        return c;
    };

    currCost = localSearch(curr, currCost);
    if (currCost < bestCost) {
        bestCost = currCost;
        best.set(curr);
    }

    let stagnation = 0;
    while (evals < maxEvals && performance.now() < deadline) {
        work.set(stagnation >= 4 ? best : curr);
        const kicks = 2 + Math.min(4, stagnation);
        for (let k = 0; k < kicks; k++) {
            proposeNeighbor(work, cand, dir, n, pRelocate, pSwap, kickSpan, rng);
            work.set(cand);
        }

        let workCost = evaluateObjective(prob, work, n, scen, alpha, lambda, scratch);
        evals++;
        workCost = localSearch(work, workCost);

        if (workCost < bestCost - 1e-9) {
            bestCost = workCost;
            best.set(work);
            currCost = workCost;
            curr.set(work);
            stagnation = 0;
        } else if (workCost < currCost - 1e-9 || (workCost < currCost * 1.005 && rng() < 0.2)) {
            currCost = workCost;
            curr.set(work);
            stagnation = 0;
        } else {
            stagnation++;
            if (stagnation > 5) stagnation = 2;
        }
    }

    return {
        seq: best,
        cost: bestCost,
        evals,
        partialEvals: 0,
        initMs,
        calibMs: 0,
        searchMs: performance.now() - tSearch0,
        totalMs: performance.now() - tTotal0,
    };
}

function computePerVesselMeanDelay(
    prob: Problem,
    seq: Int32Array,
    scen: ScenarioSet,
    weights: Float64Array,
    outDelays: Float64Array
): void {
    const n = prob.n;
    const m = scen.m;
    const arrivals = scen.arrivals;
    const dir = prob.dir;
    const hSame = prob.cfg.hSame;
    const revGap = prob.cfg.transitTime + prob.cfg.hRev;

    outDelays.fill(0);
    for (let s = 0; s < m; s++) {
        const arrOff = s * n;
        let prevDir = 0;
        let prevEntry = 0;
        for (let p = 0; p < n; p++) {
            const i = seq[p];
            const arr = arrivals[arrOff + i];
            let ready = arr;
            if (p > 0) {
                const clear = dir[i] === prevDir ? prevEntry + hSame : prevEntry + revGap;
                if (clear > ready) ready = clear;
            }
            const entry = earliestWindow(prob, i, ready);
            outDelays[p] += weights[i] * (entry - arr);
            prevDir = dir[i];
            prevEntry = entry;
        }
    }
}

function pickRoulette(w: Float64Array, rng: () => number): number {
    let sum = 0;
    for (let i = 0; i < w.length; i++) sum += w[i];
    let r = rng() * sum;
    for (let i = 0; i < w.length; i++) {
        r -= w[i];
        if (r <= 0) return i;
    }
    return w.length - 1;
}

export function solveALNS(
    prob: Problem,
    scen: ScenarioSet,
    alpha: number,
    lambda: number,
    budget: BudgetSpec,
    seed: number,
    opts?: SearchOptions
): SearchResult {
    const tTotal0 = performance.now();
    const n = prob.n;
    const m = scen.m;
    const rng = mulberry32(seed);
    const scratch = new Float64Array(m);

    const weights = new Float64Array(n);
    for (let i = 0; i < n; i++) weights[i] = vesselWeight(prob, i);

    const { seq: curr, initMs } = initSequence(prob, scen, alpha, lambda, opts, rng);
    const best = new Int32Array(curr);

    const tSearch0 = performance.now();
    const deadline = budget.mode === "time" ? tSearch0 + budget.ms : Infinity;
    const maxDecodeUnits = budget.mode === "evals" ? budget.maxEvals * m * n : Infinity;

    let currCost = evaluateObjective(prob, curr, n, scen, alpha, lambda, scratch);
    let bestCost = currCost;
    let fullEvals = 1;
    let partialEvals = 0;
    let decodeUnits = m * n;

    if (n <= 3) {
        return {
            seq: best,
            cost: bestCost,
            evals: fullEvals,
            partialEvals: 0,
            initMs,
            calibMs: 0,
            searchMs: performance.now() - tSearch0,
            totalMs: performance.now() - tTotal0,
        };
    }

    const stride = n + 1;
    const prefCost = new Float64Array(m * stride);
    const prefEntry = new Float64Array(m * stride);
    const prefDir = new Uint8Array(m * stride);

    const qMin = 2;
    const qMax = Math.min(4, n - 1);
    const removeMask = new Uint8Array(n);
    const remVessels = new Int32Array(qMax);
    const remOrigPos = new Int32Array(qMax);
    const remUsed = new Uint8Array(qMax);
    const partial = new Int32Array(n);
    const posDelays = new Float64Array(n);
    const orderIdx = new Int32Array(n);

    const dWeights = new Float64Array([1.0, 1.0, 1.0]);
    const rWeights = new Float64Array([1.0, 1.0]);
    const dScores = new Float64Array(3);
    const rScores = new Float64Array(2);
    const dUses = new Int32Array(3);
    const rUses = new Int32Array(2);

    const baseDelta = Math.max(1.0, currCost * 0.004);
    const t0 = Math.max(1.0, baseDelta / Math.LN2);
    const tf = Math.max(0.1, t0 * 0.005);
    const logRatio = Math.log(tf / t0);

    const searchBudgetMs = Math.max(1, deadline - tSearch0);
    let lnsStep = 0;

    while (decodeUnits < maxDecodeUnits && performance.now() < deadline) {
        lnsStep++;
        const frac =
            budget.mode === "time"
                ? Math.min(1, (performance.now() - tSearch0) / searchBudgetMs)
                : Math.min(1, decodeUnits / maxDecodeUnits);
        const temp = t0 * Math.exp(logRatio * frac);

        const dOp = pickRoulette(dWeights, rng);
        const rOp = pickRoulette(rWeights, rng);
        const q = qMin + ((rng() * (qMax - qMin + 1)) | 0);

        removeMask.fill(0);
        let rCount = 0;

        if (dOp === 0) {
            while (rCount < q) {
                const pos = (rng() * n) | 0;
                if (!removeMask[pos]) {
                    removeMask[pos] = 1;
                    remVessels[rCount] = curr[pos];
                    remOrigPos[rCount] = pos;
                    rCount++;
                }
            }
        } else if (dOp === 1) {
            computePerVesselMeanDelay(prob, curr, scen, weights, posDelays);
            decodeUnits += m * n;
            fullEvals++;
            for (let i = 0; i < n; i++) orderIdx[i] = i;
            orderIdx.sort((a, b) => posDelays[b] - posDelays[a]);
            let guard = 0;
            while (rCount < q && guard < n * 4) {
                guard++;
                const rank = Math.floor(Math.pow(rng(), 3) * n);
                const pos = orderIdx[rank];
                if (!removeMask[pos]) {
                    removeMask[pos] = 1;
                    remVessels[rCount] = curr[pos];
                    remOrigPos[rCount] = pos;
                    rCount++;
                }
            }
        } else {
            let pivot = (rng() * n) | 0;
            if (rng() < 0.7) {
                for (let tries = 0; tries < 8; tries++) {
                    const pTry = (rng() * n) | 0;
                    if (prob.isConstrained[curr[pTry]]) {
                        pivot = pTry;
                        break;
                    }
                }
            }
            const start = Math.max(0, Math.min(n - q, pivot - (q >> 1)));
            for (let k = 0; k < q; k++) {
                const pos = start + k;
                removeMask[pos] = 1;
                remVessels[rCount] = curr[pos];
                remOrigPos[rCount] = pos;
                rCount++;
            }
        }

        let pLen = 0;
        for (let i = 0; i < n; i++) {
            if (!removeMask[i]) partial[pLen++] = curr[i];
        }

        let timedOut = false;
        let candCost = Infinity;

        if (rOp === 0) {
            for (let a = 0; a < rCount - 1; a++) {
                for (let b = a + 1; b < rCount; b++) {
                    if (prob.draft[remVessels[b]] > prob.draft[remVessels[a]]) {
                        const tv = remVessels[a];
                        remVessels[a] = remVessels[b];
                        remVessels[b] = tv;
                        const tp = remOrigPos[a];
                        remOrigPos[a] = remOrigPos[b];
                        remOrigPos[b] = tp;
                    }
                }
            }

            const wRepair = 6;
            for (let step = 0; step < rCount; step++) {
                if (performance.now() >= deadline || decodeUnits >= maxDecodeUnits) {
                    timedOut = true;
                    break;
                }
                buildPrefixCache(prob, partial, pLen, scen, weights, stride, prefCost, prefEntry, prefDir);
                decodeUnits += m * pLen;

                const v = remVessels[step];
                const anchor = Math.min(pLen, remOrigPos[step]);
                const lo = Math.max(0, anchor - wRepair);
                const hi = Math.min(pLen, anchor + wRepair);

                let bestP = lo;
                let bestC = Infinity;
                for (let p = lo; p <= hi; p++) {
                    const c = evalInsertCached(
                        prob,
                        partial,
                        pLen,
                        v,
                        p,
                        scen,
                        weights,
                        alpha,
                        lambda,
                        stride,
                        prefCost,
                        prefEntry,
                        prefDir,
                        scratch
                    );
                    decodeUnits += m * (pLen - p + 1);
                    partialEvals++;
                    if (c < bestC) {
                        bestC = c;
                        bestP = p;
                    }
                }

                for (let k = pLen; k > bestP; k--) partial[k] = partial[k - 1];
                partial[bestP] = v;
                pLen++;
                candCost = bestC;
            }
        } else {
            remUsed.fill(0);
            const wRepair = 5;
            for (let step = 0; step < rCount; step++) {
                if (performance.now() >= deadline || decodeUnits >= maxDecodeUnits) {
                    timedOut = true;
                    break;
                }
                buildPrefixCache(prob, partial, pLen, scen, weights, stride, prefCost, prefEntry, prefDir);
                decodeUnits += m * pLen;

                let chosenIdx = -1;
                let chosenPos = 0;
                let bestRegret = -Infinity;
                let chosenBestCost = Infinity;

                for (let ri = 0; ri < rCount; ri++) {
                    if (remUsed[ri]) continue;
                    const v = remVessels[ri];
                    const anchor = Math.min(pLen, remOrigPos[ri]);
                    const lo = Math.max(0, anchor - wRepair);
                    const hi = Math.min(pLen, anchor + wRepair);

                    let c1 = Infinity;
                    let c2 = Infinity;
                    let p1 = lo;

                    for (let p = lo; p <= hi; p++) {
                        const c = evalInsertCached(
                            prob,
                            partial,
                            pLen,
                            v,
                            p,
                            scen,
                            weights,
                            alpha,
                            lambda,
                            stride,
                            prefCost,
                            prefEntry,
                            prefDir,
                            scratch
                        );
                        decodeUnits += m * (pLen - p + 1);
                        partialEvals++;
                        if (c < c1) {
                            c2 = c1;
                            c1 = c;
                            p1 = p;
                        } else if (c < c2) {
                            c2 = c;
                        }
                    }

                    const reg = c2 - c1;
                    if (reg > bestRegret || (reg === bestRegret && c1 < chosenBestCost)) {
                        bestRegret = reg;
                        chosenBestCost = c1;
                        chosenIdx = ri;
                        chosenPos = p1;
                    }
                }

                if (chosenIdx === -1) {
                    timedOut = true;
                    break;
                }
                const v = remVessels[chosenIdx];
                for (let k = pLen; k > chosenPos; k--) partial[k] = partial[k - 1];
                partial[chosenPos] = v;
                remUsed[chosenIdx] = 1;
                pLen++;
                candCost = chosenBestCost;
            }
        }

        if (timedOut || pLen !== n) break;

        dUses[dOp]++;
        rUses[rOp]++;
        const delta = candCost - currCost;
        let reward = 0;

        if (candCost < bestCost - 1e-9) {
            bestCost = candCost;
            best.set(partial);
            currCost = candCost;
            curr.set(partial);
            reward = 10;
        } else if (delta <= 0) {
            currCost = candCost;
            curr.set(partial);
            reward = delta < -1e-9 ? 5 : 1;
        } else if (rng() < Math.exp(-delta / temp)) {
            currCost = candCost;
            curr.set(partial);
            reward = 1;
        }

        dScores[dOp] += reward;
        rScores[rOp] += reward;

        if (lnsStep % 15 === 0) {
            for (let i = 0; i < dWeights.length; i++) {
                if (dUses[i] > 0) {
                    dWeights[i] = Math.max(0.1, 0.8 * dWeights[i] + 0.2 * (dScores[i] / dUses[i]));
                    dScores[i] = 0;
                    dUses[i] = 0;
                }
            }
            for (let i = 0; i < rWeights.length; i++) {
                if (rUses[i] > 0) {
                    rWeights[i] = Math.max(0.1, 0.8 * rWeights[i] + 0.2 * (rScores[i] / rUses[i]));
                    rScores[i] = 0;
                    rUses[i] = 0;
                }
            }
        }
    }

    return {
        seq: best,
        cost: bestCost,
        evals: Math.round(decodeUnits / (m * n)),
        partialEvals,
        initMs,
        calibMs: 0,
        searchMs: performance.now() - tSearch0,
        totalMs: performance.now() - tTotal0,
    };
}

function seedPopulation(
    prob: Problem,
    scen: ScenarioSet,
    alpha: number,
    lambda: number,
    popSize: number,
    initMode: "regret2" | "fcfs" | "random",
    moveSpan: number,
    regretWindow: number,
    scratch: Float64Array,
    rng: () => number,
    warmStart?: Int32Array
): { pop: Int32Array[]; costs: Float64Array; evals: number; initMs: number } {
    const t0 = performance.now();
    const n = prob.n;
    const dir = prob.dir;
    const pop: Int32Array[] = new Array(popSize);
    const costs = new Float64Array(popSize);

    if (initMode === "random") {
        for (let i = 0; i < popSize; i++) {
            pop[i] = randomPerm(n, rng);
            costs[i] = evaluateObjective(prob, pop[i], n, scen, alpha, lambda, scratch);
        }
        return { pop, costs, evals: popSize, initMs: performance.now() - t0 };
    }

    const reg2 = warmStart
        ? new Int32Array(warmStart)
        : solveRegret2(prob, scen, alpha, lambda, regretWindow);
    const etc = solveEarliestTideClosure(prob);
    const fcfs = solveFCFS(prob);

    pop[0] = reg2;
    if (popSize > 1) pop[1] = etc;
    if (popSize > 2) pop[2] = fcfs;

    const tmp = new Int32Array(n);
    for (let i = 3; i < popSize; i++) {
        const ind = new Int32Array(reg2);
        const kicks = 2 + ((rng() * 10) | 0);
        for (let k = 0; k < kicks; k++) {
            proposeNeighbor(ind, tmp, dir, n, 0.45, 0.30, moveSpan, rng);
            ind.set(tmp);
        }
        pop[i] = ind;
    }

    const initMs = performance.now() - t0;
    for (let i = 0; i < popSize; i++) {
        costs[i] = evaluateObjective(prob, pop[i], n, scen, alpha, lambda, scratch);
    }
    return { pop, costs, evals: popSize, initMs };
}

function tournamentPick(costs: Float64Array, popSize: number, k: number, rng: () => number): number {
    let bestIdx = (rng() * popSize) | 0;
    let bestCost = costs[bestIdx];
    for (let i = 1; i < k; i++) {
        const idx = (rng() * popSize) | 0;
        if (costs[idx] < bestCost) {
            bestCost = costs[idx];
            bestIdx = idx;
        }
    }
    return bestIdx;
}

export function solveGA(
    prob: Problem,
    scen: ScenarioSet,
    alpha: number,
    lambda: number,
    budget: BudgetSpec,
    seed: number,
    opts?: GAOptions
): SearchResult {
    const tTotal0 = performance.now();
    const n = prob.n;
    const rng = mulberry32(seed);
    const scratch = new Float64Array(scen.m);

    const initMode = opts?.init ?? "regret2";
    const popSize = Math.max(1, Math.min(opts?.popSize ?? 40, budget.mode === "evals" ? budget.maxEvals : Infinity));
    const pCrossover = opts?.pCrossover ?? 0.85;
    const pMutation = opts?.pMutation ?? 0.45;
    const moveSpan = opts?.moveSpan ?? defaultMoveSpan(n);
    const regretWindow = opts?.regretWindow ?? defaultRegretWindow(n);

    const tSearch0 = performance.now();
    const { pop, costs, evals: initEvals, initMs } = seedPopulation(
        prob,
        scen,
        alpha,
        lambda,
        popSize,
        initMode,
        moveSpan,
        regretWindow,
        scratch,
        rng,
        opts?.warmStart
    );

    const deadline = budget.mode === "time" ? tSearch0 + initMs + budget.ms : Infinity;
    const maxEvals = budget.mode === "evals" ? budget.maxEvals : Infinity;

    let bestIdx = 0;
    for (let i = 1; i < popSize; i++) {
        if (costs[i] < costs[bestIdx]) bestIdx = i;
    }
    const best = new Int32Array(pop[bestIdx]);
    let bestCost = costs[bestIdx];

    const child = new Int32Array(n);
    const mutBuf = new Int32Array(n);
    const inSeg = new Uint8Array(n);
    const dir = prob.dir;
    let evals = initEvals;

    const snapshots: SnapshotPoint[] = [];
    let snapIdx = 0;
    const searchClock0 = tSearch0 + initMs;

    while (evals < maxEvals) {
        if ((evals & 15) === 0) {
            const now = performance.now();
            if (opts?.snapshotMs) {
                snapIdx = recordSnapshots(
                    opts.snapshotMs,
                    snapIdx,
                    now - searchClock0,
                    evals,
                    bestCost,
                    best,
                    snapshots
                );
            }
            if (now >= deadline) break;
        }

        const p1 = tournamentPick(costs, popSize, 3, rng);
        const p2 = tournamentPick(costs, popSize, 3, rng);

        if (rng() < pCrossover && p1 !== p2) {
            orderCrossover(pop[p1], pop[p2], child, inSeg, n, rng);
        } else {
            child.set(pop[p1]);
        }

        if (rng() < pMutation) {
            proposeNeighbor(child, mutBuf, dir, n, 0.45, 0.30, moveSpan, rng);
            child.set(mutBuf);
        }

        const cCost = evaluateObjective(prob, child, n, scen, alpha, lambda, scratch);
        evals++;

        if (cCost < bestCost) {
            bestCost = cCost;
            best.set(child);
        }

        let worstIdx = 0;
        for (let i = 1; i < popSize; i++) {
            if (costs[i] > costs[worstIdx]) worstIdx = i;
        }
        if (cCost < costs[worstIdx]) {
            pop[worstIdx].set(child);
            costs[worstIdx] = cCost;
        }
    }

    const searchMs = performance.now() - searchClock0;
    finalizeSnapshots(opts?.snapshotMs, snapIdx, searchMs, evals, bestCost, best, snapshots);
    return {
        seq: best,
        cost: bestCost,
        evals,
        partialEvals: 0,
        initMs,
        calibMs: 0,
        searchMs,
        totalMs: performance.now() - tTotal0,
        snapshots: opts?.snapshotMs ? snapshots : undefined,
    };
}

export function solveMemetic(
    prob: Problem,
    scen: ScenarioSet,
    alpha: number,
    lambda: number,
    budget: BudgetSpec,
    seed: number,
    opts?: GAOptions & { burstIters?: number }
): SearchResult {
    const tTotal0 = performance.now();
    const n = prob.n;
    const rng = mulberry32(seed);
    const scratch = new Float64Array(scen.m);

    const popSize = Math.max(1, Math.min(opts?.popSize ?? 24, budget.mode === "evals" ? budget.maxEvals : Infinity));
    const burstIters = opts?.burstIters ?? 15;
    const moveSpan = opts?.moveSpan ?? defaultMoveSpan(n);
    const regretWindow = opts?.regretWindow ?? defaultRegretWindow(n);

    const tSearch0 = performance.now();
    const { pop, costs, evals: initEvals, initMs } = seedPopulation(
        prob,
        scen,
        alpha,
        lambda,
        popSize,
        "regret2",
        moveSpan,
        regretWindow,
        scratch,
        rng,
        opts?.warmStart
    );

    const searchClock0 = tSearch0 + initMs;
    const deadline = budget.mode === "time" ? searchClock0 + budget.ms : Infinity;
    const maxEvals = budget.mode === "evals" ? budget.maxEvals : Infinity;

    let bestIdx = 0;
    for (let i = 1; i < popSize; i++) {
        if (costs[i] < costs[bestIdx]) bestIdx = i;
    }
    const best = new Int32Array(pop[bestIdx]);
    let bestCost = costs[bestIdx];

    const child = new Int32Array(n);
    const cand = new Int32Array(n);
    const lsBest = new Int32Array(n);
    const inSeg = new Uint8Array(n);
    const histLen = 8;
    const hist = new Float64Array(histLen);
    const dir = prob.dir;
    let evals = initEvals;

    while (evals < maxEvals && performance.now() < deadline) {
        const p1 = tournamentPick(costs, popSize, 3, rng);
        const p2 = tournamentPick(costs, popSize, 3, rng);

        if (rng() < 0.85 && p1 !== p2) {
            orderCrossover(pop[p1], pop[p2], child, inSeg, n, rng);
        } else {
            child.set(pop[p1]);
        }

        if (rng() < 0.35) {
            proposeNeighbor(child, cand, dir, n, 0.45, 0.30, moveSpan, rng);
            child.set(cand);
        }

        let currCost = evaluateObjective(prob, child, n, scen, alpha, lambda, scratch);
        evals++;
        lsBest.set(child);
        let lsBestCost = currCost;
        hist.fill(currCost);

        for (let b = 0; b < burstIters && evals < maxEvals; b++) {
            if ((b & 7) === 0 && performance.now() >= deadline) break;
            proposeNeighbor(child, cand, dir, n, 0.45, 0.30, moveSpan, rng);
            const cCost = evaluateObjective(prob, cand, n, scen, alpha, lambda, scratch);
            evals++;
            const slot = b % histLen;
            if (cCost <= hist[slot] || cCost <= currCost) {
                child.set(cand);
                currCost = cCost;
                if (currCost < lsBestCost) {
                    lsBestCost = currCost;
                    lsBest.set(child);
                }
            }
            hist[slot] = currCost;
        }

        if (lsBestCost < bestCost) {
            bestCost = lsBestCost;
            best.set(lsBest);
        }

        let worstIdx = 0;
        for (let i = 1; i < popSize; i++) {
            if (costs[i] > costs[worstIdx]) worstIdx = i;
        }
        if (lsBestCost < costs[worstIdx]) {
            pop[worstIdx].set(lsBest);
            costs[worstIdx] = lsBestCost;
        }
    }

    return {
        seq: best,
        cost: bestCost,
        evals,
        partialEvals: 0,
        initMs,
        calibMs: 0,
        searchMs: performance.now() - searchClock0,
        totalMs: performance.now() - tTotal0,
    };
}

export function solveDetEqualBudget(
    prob: Problem,
    detScen: ScenarioSet,
    alpha: number,
    method: "lahc" | "objsa",
    totalBudgetMs: number,
    baseSeed: number
): SearchResult {
    const tTotal0 = performance.now();
    const deadline = tTotal0 + totalBudgetMs;
    const moveSpan = defaultMoveSpan(prob.n);
    const regretWindow = defaultRegretWindow(prob.n);
    const lh = 60 + prob.n;

    let best: SearchResult;
    if (method === "lahc") {
        best = solveLAHC(
            prob,
            detScen,
            alpha,
            0,
            lh,
            { mode: "time", ms: Math.min(totalBudgetMs, 40) },
            baseSeed,
            { init: "regret2", moveSpan, regretWindow }
        );
    } else {
        best = solveSA(
            prob,
            detScen,
            alpha,
            0,
            { mode: "time", ms: Math.min(totalBudgetMs, 40) },
            baseSeed,
            { init: "regret2", moveSpan, regretWindow, calibMode: "obj_only", capCoeff: 0.004 }
        );
    }

    let totalEvals = best.evals;
    let restarts = 1;
    while (performance.now() < deadline) {
        const rem = deadline - performance.now();
        if (rem <= 1.5) break;
        const slice = Math.min(rem, 40);
        const sol =
            method === "lahc"
                ? solveLAHC(prob, detScen, alpha, 0, lh, { mode: "time", ms: slice }, baseSeed + restarts * 997, {
                      init: "fcfs",
                      moveSpan,
                  })
                : solveSA(prob, detScen, alpha, 0, { mode: "time", ms: slice }, baseSeed + restarts * 997, {
                      init: "fcfs",
                      moveSpan,
                      calibMode: "obj_only",
                      capCoeff: 0.004,
                  });
        totalEvals += sol.evals;
        if (sol.cost < best.cost) best = sol;
        restarts++;
    }

    const totalMs = performance.now() - tTotal0;
    return {
        seq: best.seq,
        cost: best.cost,
        evals: totalEvals,
        partialEvals: 0,
        initMs: best.initMs,
        calibMs: best.calibMs,
        searchMs: Math.max(0, totalMs - best.initMs),
        totalMs,
    };
}

export function solveDeterministicBnB(
    prob: Problem,
    initSeq: Int32Array,
    initCost: number,
    timeLimitMs = 2000,
    maxNodes = 0
): BnBResult {
    const t0 = performance.now();
    const n = prob.n;
    const dir = prob.dir;
    const nom = prob.nomArrival;
    const hSame = prob.cfg.hSame;
    const revGap = prob.cfg.transitTime + prob.cfg.hRev;

    const weights = new Float64Array(n);
    for (let i = 0; i < n; i++) weights[i] = vesselWeight(prob, i);

    const bestSeq = new Int32Array(initSeq);
    const path = new Int32Array(n);
    const used = new Uint8Array(n);
    const deadline = t0 + timeLimitMs;

    if (hSame > 2 * revGap) throw new Error("BnB requires separation triangle inequality");
    if (initSeq.length !== n || new Set(initSeq).size !== n || initSeq.some(x => x < 0 || x >= n)) throw new Error("Invalid incumbent");
    let bestCost = evaluateObjective(prob, initSeq, n, {m:1,n,arrivals:nom}, .95, 0, new Float64Array(1));
    void initCost;
    let nodes = 0;
    let timedOut = false;

    function dfs(depth: number, prevDir: number, prevEntry: number, accCost: number): void {
        if (timedOut) return;
        nodes++;
        if (maxNodes > 0 && nodes >= maxNodes) {
            timedOut = true;
            return;
        }
        if ((nodes & 1023) === 0 && performance.now() >= deadline) {
            timedOut = true;
            return;
        }

        if (depth === n) {
            if (accCost < bestCost) {
                bestCost = accCost;
                bestSeq.set(path);
            }
            return;
        }

        let lb = accCost;
        for (let u = 0; u < n; u++) {
            if (used[u]) continue;
            const arr = nom[u];
            let ready = arr;
            if (depth > 0) {
                const clear = dir[u] === prevDir ? prevEntry + hSame : prevEntry + revGap;
                if (clear > ready) ready = clear;
            }
            lb += weights[u] * (earliestWindow(prob, u, ready) - arr);
            if (lb >= bestCost - 1e-9) return;
        }

        for (let u = 0; u < n; u++) {
            if (used[u]) continue;
            const arr = nom[u];
            let ready = arr;
            if (depth > 0) {
                const clear = dir[u] === prevDir ? prevEntry + hSame : prevEntry + revGap;
                if (clear > ready) ready = clear;
            }
            const entry = earliestWindow(prob, u, ready);
            const nextCost = accCost + weights[u] * (entry - arr);
            if (nextCost >= bestCost - 1e-9) continue;

            used[u] = 1;
            path[depth] = u;
            dfs(depth + 1, dir[u], entry, nextCost);
            used[u] = 0;
            if (timedOut) return;
        }
    }

    dfs(0, 0, 0, 0);
    return {
        seq: bestSeq,
        cost: bestCost,
        nodes,
        timedOut,
        certified: !timedOut,
        timeMs: performance.now() - t0,
    };
}