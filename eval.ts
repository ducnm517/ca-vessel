import type { EvalMetrics, Problem, ScenarioSet } from "./model.ts";

export const DEEP_DRAFT_WEIGHT = 3.0;

export function vesselWeight(prob: Problem, i: number): number {
    return prob.weights?.[i] ?? (prob.isConstrained[i] ? DEEP_DRAFT_WEIGHT : 1.0);
}

export function earliestWindowIdx(prob: Problem, i: number, t: number): number {
    if (!prob.isConstrained[i]) return 0;
    const T = prob.cfg.tidePeriod;
    const end0 = prob.baseEnd[i];
    let k = Math.ceil((t - end0) / T);
    while (end0 + (k - 1) * T >= t) k--;
    while (end0 + k * T < t) k++;
    return k;
}

export function earliestWindow(prob: Problem, i: number, ready: number): number {
    if (!prob.isConstrained[i]) return ready;
    const T = prob.cfg.tidePeriod;
    const k = earliestWindowIdx(prob, i, ready);
    const open = prob.baseOpen[i] + k * T;
    return ready > open ? ready : open;
}

export function earliestWindowClose(prob: Problem, i: number, ready: number): number {
    if (!prob.isConstrained[i]) return Infinity;
    const k = earliestWindowIdx(prob, i, ready);
    return prob.baseEnd[i] + k * prob.cfg.tidePeriod;
}

function quickselect3(arr: Float64Array, left: number, right: number, k: number): void {
    while (left < right) {
        const pivot = arr[(left + right) >> 1];
        let lt = left;
        let gt = right;
        let i = left;
        while (i <= gt) {
            const v = arr[i];
            if (v < pivot) {
                arr[i] = arr[lt];
                arr[lt] = v;
                lt++;
                i++;
            } else if (v > pivot) {
                arr[i] = arr[gt];
                arr[gt] = v;
                gt--;
            } else {
                i++;
            }
        }
        if (k < lt) right = lt - 1;
        else if (k > gt) left = gt + 1;
        else return;
    }
}

export function computeObjectiveFromDelays(
    delays: Float64Array,
    m: number,
    sum: number,
    alpha: number,
    lambda: number
): number {
    if (m <= 0) throw new Error(`Invalid scenario count m=${m}`);
    if (!Number.isFinite(alpha) || alpha <= 0 || alpha >= 1) throw new Error(`Invalid alpha=${alpha}`);
    if (!Number.isFinite(lambda) || lambda < 0 || lambda > 1) throw new Error(`Invalid lambda=${lambda}`);

    const mean = sum / m;
    if (lambda === 0 || m === 1) return mean;

    const q = (1 - alpha) * m;
    const k = Math.floor(q);
    const r = q - k;
    const hasFrac = r > 0 && m - k - 1 >= 0;
    const target = hasFrac ? m - k - 1 : m - k;

    quickselect3(delays, 0, m - 1, target);

    let tailSum = 0;
    for (let j = m - k; j < m; j++) tailSum += delays[j];
    if (hasFrac) tailSum += r * delays[m - k - 1];

    const cvar = tailSum / q;
    return (1 - lambda) * mean + lambda * cvar;
}

export function computeCVaRSorted(sortedDelays: Float64Array, m: number, alpha: number): number {
    const q = (1 - alpha) * m;
    const k = Math.floor(q);
    const r = q - k;
    let tailSum = 0;
    for (let j = m - k; j < m; j++) tailSum += sortedDelays[j];
    if (r > 0 && m - k - 1 >= 0) tailSum += r * sortedDelays[m - k - 1];
    return tailSum / q;
}

export function decodeScenario(
    prob: Problem,
    seq: Int32Array,
    len: number,
    arrivals: Float64Array,
    offset: number
): number {
    const dir = prob.dir;
    const hSame = prob.cfg.hSame;
    const revGap = prob.cfg.transitTime + prob.cfg.hRev;

    let totalCost = 0;
    let prevDir = 0;
    let prevEntry = 0;

    for (let p = 0; p < len; p++) {
        const i = seq[p];
        const arr = arrivals[offset + i];
        let ready = arr;
        if (p > 0) {
            const clear = dir[i] === prevDir ? prevEntry + hSame : prevEntry + revGap;
            if (clear > ready) ready = clear;
        }
        const entry = earliestWindow(prob, i, ready);
        totalCost += vesselWeight(prob, i) * (entry - arr);
        prevDir = dir[i];
        prevEntry = entry;
    }
    return totalCost;
}

export function evaluateObjective(
    prob: Problem,
    seq: Int32Array,
    len: number,
    scen: ScenarioSet,
    alpha: number,
    lambda: number,
    scratchDelays: Float64Array
): number {
    const m = scen.m;
    const n = scen.n;
    const arrivals = scen.arrivals;
    let sum = 0;

    for (let s = 0; s < m; s++) {
        const d = decodeScenario(prob, seq, len, arrivals, s * n);
        scratchDelays[s] = d;
        sum += d;
    }

    return computeObjectiveFromDelays(scratchDelays, m, sum, alpha, lambda);
}

export function evaluateMeanMissedCycles(
    prob: Problem,
    seq: Int32Array,
    scen: ScenarioSet
): number {
    const m = scen.m;
    const n = prob.n;
    const arrivals = scen.arrivals;
    const dir = prob.dir;
    const hSame = prob.cfg.hSame;
    const revGap = prob.cfg.transitTime + prob.cfg.hRev;
    let totalCycles = 0;

    for (let s = 0; s < m; s++) {
        const off = s * n;
        let prevDir = 0;
        let prevEntry = 0;
        for (let p = 0; p < n; p++) {
            const i = seq[p];
            const arr = arrivals[off + i];
            let ready = arr;
            if (p > 0) {
                const clear = dir[i] === prevDir ? prevEntry + hSame : prevEntry + revGap;
                if (clear > ready) ready = clear;
            }
            const entry = earliestWindow(prob, i, ready);
            if (prob.isConstrained[i]) {
                const diff = earliestWindowIdx(prob, i, entry) - earliestWindowIdx(prob, i, arr);
                if (diff > 0) totalCycles += diff;
            }
            prevDir = dir[i];
            prevEntry = entry;
        }
    }
    return totalCycles / m;
}

export function evaluateDetailed(
    prob: Problem,
    seq: Int32Array,
    scen: ScenarioSet,
    alpha: number,
    lambda: number
): EvalMetrics {
    const m = scen.m;
    const n = prob.n;
    const arrivals = scen.arrivals;
    const nom = prob.nomArrival;
    const delays = new Float64Array(m);
    const missCounts = new Float64Array(m);
    const dir = prob.dir;
    const hSame = prob.cfg.hSame;
    const revGap = prob.cfg.transitTime + prob.cfg.hRev;

    const nomWinIdx = new Int32Array(n);
    for (let i = 0; i < n; i++) nomWinIdx[i] = earliestWindowIdx(prob, i, nom[i]);

    let sum = 0;
    let scenWithSchedMiss = 0;
    let totalSchedMisses = 0;
    let totalMissedCycles = 0;
    let totalExogMisses = 0;

    for (let s = 0; s < m; s++) {
        const off = s * n;
        let cost = 0;
        let prevDir = 0;
        let prevEntry = 0;
        let schedMisses = 0;
        let scenCycles = 0;

        for (let p = 0; p < n; p++) {
            const i = seq[p];
            const arr = arrivals[off + i];
            let ready = arr;
            if (p > 0) {
                const clear = dir[i] === prevDir ? prevEntry + hSame : prevEntry + revGap;
                if (clear > ready) ready = clear;
            }
            const entry = earliestWindow(prob, i, ready);
            cost += vesselWeight(prob, i) * (entry - arr);

            if (prob.isConstrained[i]) {
                const arrIdx = earliestWindowIdx(prob, i, arr);
                const entryIdx = earliestWindowIdx(prob, i, entry);
                const missed = entryIdx - arrIdx;
                if (missed > 0) {
                    schedMisses++;
                    scenCycles += missed;
                }
                if (arrIdx > nomWinIdx[i]) totalExogMisses++;
            }

            prevDir = dir[i];
            prevEntry = entry;
        }

        delays[s] = cost;
        missCounts[s] = schedMisses;
        sum += cost;
        if (schedMisses > 0) scenWithSchedMiss++;
        totalSchedMisses += schedMisses;
        totalMissedCycles += scenCycles;
    }

    delays.sort();
    missCounts.sort();
    const mean = sum / m;
    const var95Idx = Math.min(m - 1, Math.max(0, Math.ceil(alpha * m) - 1));
    const var95 = delays[var95Idx];
    const cvar = computeCVaRSorted(delays, m, alpha);
    const meanMisses = totalSchedMisses / m;

    return {
        mean,
        var95,
        cvar,
        obj: (1 - lambda) * mean + lambda * cvar,
        missScenarioRate: scenWithSchedMiss / m,
        meanMisses,
        missFleetFrac: meanMisses / n,
        meanMissedCycles: totalMissedCycles / m,
        cvarMisses: computeCVaRSorted(missCounts, m, alpha),
        exogMisses: totalExogMisses / m,
    };
}