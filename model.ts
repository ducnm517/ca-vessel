export interface ChannelConfig {
    baseDepth: number;
    minUKC: number;
    tideMean: number;
    tideAmp: number;
    tidePeriod: number;
    tidePhase: number;
    transitTime: number;
    hSame: number;
    hRev: number;
}

export interface Problem {
    n: number;
    weights?: Float64Array;
    cfg: ChannelConfig;
    dir: Uint8Array;
    draft: Float64Array;
    nomArrival: Float64Array;
    baseOpen: Float64Array;
    baseEnd: Float64Array;
    isConstrained: Uint8Array;
}

export interface ScenarioSet {
    m: number;
    n: number;
    arrivals: Float64Array;
}

export interface ScenarioMoments {
    empiricalMeanShift: number;
    empiricalStd: number;
    empiricalSkewness: number;
    zeroClipRate: number;
    p95Shift: number;
    p99Shift: number;
}

export interface EvalMetrics {
    mean: number;
    var95: number;
    cvar: number;
    obj: number;
    missScenarioRate: number;
    meanMisses: number;
    missFleetFrac: number;
    meanMissedCycles: number;
    cvarMisses: number;
    exogMisses: number;
}

export function mulberry32(seed: number): () => number {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

function randNormal(rng: () => number): number {
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function validateConfig(cfg: ChannelConfig): void {
    const vals = [
        cfg.baseDepth,
        cfg.minUKC,
        cfg.tideMean,
        cfg.tideAmp,
        cfg.tidePeriod,
        cfg.tidePhase,
        cfg.transitTime,
        cfg.hSame,
        cfg.hRev,
    ];
    for (const v of vals) {
        if (!Number.isFinite(v)) throw new Error("ChannelConfig contains non-finite value");
    }
    if (cfg.tideAmp <= 0 || cfg.tidePeriod <= 0) {
        throw new Error("tideAmp and tidePeriod must be strictly positive");
    }
    if (cfg.transitTime < 0 || cfg.hSame < 0 || cfg.hRev < 0) {
        throw new Error("transitTime, hSame, and hRev must be non-negative");
    }
}

export function precomputeWindows(
    n: number,
    draft: Float64Array,
    cfg: ChannelConfig
): { baseOpen: Float64Array; baseEnd: Float64Array; isConstrained: Uint8Array } {
    validateConfig(cfg);
    if (n <= 0 || !Number.isInteger(n)) throw new Error(`Invalid fleet size n=${n}`);

    const baseOpen = new Float64Array(n);
    const baseEnd = new Float64Array(n);
    const isConstrained = new Uint8Array(n);
    const omega = (2 * Math.PI) / cfg.tidePeriod;

    for (let i = 0; i < n; i++) {
        if (!Number.isFinite(draft[i])) throw new Error(`Non-finite draft at vessel ${i}`);
        const reqTide = draft[i] + cfg.minUKC - cfg.baseDepth;
        const y = (reqTide - cfg.tideMean) / cfg.tideAmp;

        if (y <= -1) {
            isConstrained[i] = 0;
            baseOpen[i] = 0;
            baseEnd[i] = Infinity;
            continue;
        }
        if (y >= 1) {
            throw new Error(`Vessel ${i} draft ${draft[i].toFixed(2)}m exceeds max tidal depth`);
        }

        const asinY = Math.asin(y);
        const open = (asinY - cfg.tidePhase) / omega;
        const close = (Math.PI - asinY - cfg.tidePhase) / omega;
        const end = close - cfg.transitTime;

        if (end < open) {
            throw new Error(
                `Vessel ${i} draft ${draft[i].toFixed(2)}m high-tide window is shorter than transitTime`
            );
        }

        isConstrained[i] = 1;
        baseOpen[i] = open;
        baseEnd[i] = end;
    }

    return { baseOpen, baseEnd, isConstrained };
}

export function generateInstance(n: number, cfg: ChannelConfig, seed: number): Problem {
    validateConfig(cfg);
    const rng = mulberry32(seed);
    const raw = Array.from({ length: n }, () => {
        const isDeep = rng() < 0.45;
        const draft = isDeep ? 12.2 + rng() * 1.5 : 8.2 + rng() * 2.0;
        return {
            dir: rng() < 0.5 ? 0 : 1,
            draft,
            nomArrival: rng() * (n * 42),
        };
    });
    raw.sort((a, b) => a.nomArrival - b.nomArrival);

    const dir = new Uint8Array(n);
    const draft = new Float64Array(n);
    const nomArrival = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        dir[i] = raw[i].dir;
        draft[i] = raw[i].draft;
        nomArrival[i] = raw[i].nomArrival;
    }

    const { baseOpen, baseEnd, isConstrained } = precomputeWindows(n, draft, cfg);
    return { n, cfg, dir, draft, nomArrival, baseOpen, baseEnd, isConstrained, weights: Float64Array.from(isConstrained, x => x ? 3 : 1) };
}

export function cloneWithConfig(prob: Problem, newCfg: ChannelConfig): Problem {
    const { baseOpen, baseEnd, isConstrained } = precomputeWindows(prob.n, prob.draft, newCfg);
    return {
        n: prob.n,
        cfg: newCfg,
        weights: Float64Array.from(prob.weights ?? prob.isConstrained.map(x => x ? 3 : 1)),
        dir: new Uint8Array(prob.dir),
        draft: new Float64Array(prob.draft),
        nomArrival: new Float64Array(prob.nomArrival),
        baseOpen,
        baseEnd,
        isConstrained,
    };
}

export function createBufferedProblem(prob: Problem, closureBufferMin: number): Problem {
    if (!Number.isFinite(closureBufferMin) || closureBufferMin < 0) throw new Error("Invalid buffer");
    const n = prob.n;
    const baseOpen = new Float64Array(prob.baseOpen);
    const baseEnd = new Float64Array(prob.baseEnd);
    const isConstrained = new Uint8Array(prob.isConstrained);

    for (let i = 0; i < n; i++) {
        if (!isConstrained[i]) continue;
        const shrunk = baseEnd[i] - closureBufferMin;
        baseEnd[i] = shrunk >= baseOpen[i] ? shrunk : baseOpen[i];
    }

    return {
        n,
        cfg: prob.cfg,
        weights: prob.weights,
        dir: prob.dir,
        draft: prob.draft,
        nomArrival: prob.nomArrival,
        baseOpen,
        baseEnd,
        isConstrained,
    };
}

export function generateScenarios(
    prob: Problem,
    m: number,
    jitterSigma: number,
    seed: number
): ScenarioSet {
    if (m <= 0 || !Number.isInteger(m)) throw new Error(`Invalid scenario count m=${m}`);
    if (jitterSigma < 0 || !Number.isFinite(jitterSigma)) {
        throw new Error(`Invalid jitterSigma=${jitterSigma}`);
    }

    const n = prob.n;
    const arrivals = new Float64Array(m * n);
    if (m === 1 && jitterSigma === 0) {
        arrivals.set(prob.nomArrival);
        return { m, n, arrivals };
    }

    const rng = mulberry32(seed);
    for (let s = 0; s < m; s++) {
        const off = s * n;
        for (let i = 0; i < n; i++) {
            const t = prob.nomArrival[i] + randNormal(rng) * jitterSigma;
            arrivals[off + i] = t > 0 ? t : 0;
        }
    }
    return { m, n, arrivals };
}

export function generateLognormalScenarios(
    prob: Problem,
    m: number,
    jitterSigma: number,
    seed: number,
    shapeS = 0.5
): ScenarioSet {
    if (m <= 0 || !Number.isInteger(m)) throw new Error(`Invalid scenario count m=${m}`);
    if (!Number.isFinite(jitterSigma) || !Number.isFinite(shapeS) || jitterSigma < 0 || shapeS <= 0) throw new Error("Invalid lognormal parameters");

    const n = prob.n;
    const arrivals = new Float64Array(m * n);
    const rng = mulberry32(seed);
    const s2 = shapeS * shapeS;
    const muX = Math.exp(0.5 * s2);
    const scale = jitterSigma / Math.sqrt((Math.exp(s2) - 1) * Math.exp(s2));

    for (let s = 0; s < m; s++) {
        const off = s * n;
        for (let i = 0; i < n; i++) {
            const eps = (Math.exp(shapeS * randNormal(rng)) - muX) * scale;
            const t = prob.nomArrival[i] + eps;
            arrivals[off + i] = t > 0 ? t : 0;
        }
    }
    return { m, n, arrivals };
}

export function computeScenarioMoments(prob: Problem, scen: ScenarioSet): ScenarioMoments {
    const total = scen.m * scen.n;
    const diffs = new Float64Array(total);
    let sum = 0;
    let clipped = 0;

    for (let s = 0; s < scen.m; s++) {
        const off = s * scen.n;
        for (let i = 0; i < scen.n; i++) {
            const a = scen.arrivals[off + i];
            if (a === 0 && prob.nomArrival[i] > 0) clipped++;
            const d = a - prob.nomArrival[i];
            diffs[off + i] = d;
            sum += d;
        }
    }

    const mean = sum / total;
    let m2 = 0;
    let m3 = 0;
    for (let k = 0; k < total; k++) {
        const x = diffs[k] - mean;
        const x2 = x * x;
        m2 += x2;
        m3 += x2 * x;
    }
    const variance = m2 / total;
    const std = Math.sqrt(variance);
    const skew = std > 1e-12 ? m3 / total / (std * std * std) : 0;

    diffs.sort();
    const p95 = diffs[Math.min(total - 1, Math.ceil(0.95 * total) - 1)];
    const p99 = diffs[Math.min(total - 1, Math.ceil(0.99 * total) - 1)];

    return {
        empiricalMeanShift: mean,
        empiricalStd: std,
        empiricalSkewness: skew,
        zeroClipRate: clipped / total,
        p95Shift: p95,
        p99Shift: p99,
    };
}