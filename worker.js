import {
    generateInstance,
    cloneWithConfig,
    generateScenarios,
    mulberry32
} from './js/model.js';
import {
    earliestWindow,
    vesselWeight,
    computeCVaRSorted,
    decodeScenario
} from './js/eval.js';
import {
    solveRegret2,
    defaultRegretWindow,
    solveFCFS
} from './js/solvers.js';
self.onmessage = ({
    data: q
}) => {
    try {
        const {
            n,
            sigma,
            seed,
            regime,
            ms,
            mode,
            lambda
        } = q, M = 120, T = 500;
        const cfg = {
            baseDepth: 12,
            minUKC: 1.5,
            tideMean: 2,
            tideAmp: 2,
            tidePeriod: 745.2,
            tidePhase: 0,
            transitTime: 45,
            hSame: 15,
            hRev: 20
        };
        const p = cloneWithConfig(generateInstance(n, cfg, seed), {
            ...cfg,
            baseDepth: {
                standard: 12,
                narrow: 11.4,
                unrestricted: 17.5
            } [regime]
        });
        const train = generateScenarios(p, M, sigma, seed + 10001),
            test = generateScenarios(p, T, sigma, seed + 20001),
            rng = mulberry32(seed + 30001),
            rand = k => Math.floor(rng() * k);
        let evals = 0,
            hits = 0,
            cacheHits = 0;
        const cache = new WeakMap();
        const exploration = mode === 'explore';
        const cloud = [], sampleRng = mulberry32(seed + 40001);
        let seen = 0;
        function record(a) {
            if (!exploration) return;
            seen++;
            const pair = [a.m,a.c];
            if (cloud.length < 5000) cloud.push(pair);
            else { const i = Math.floor(sampleRng()*seen); if(i<5000) cloud[i]=pair; }
        }

        function ev(x, parent) {
            evals++;
            let a = 0,
                b = n - 1;
            if (parent) {
                while (a < n && x[a] === parent.x[a]) a++;
                while (b >= a && x[b] === parent.x[b]) b--
            }
            const entry = new Float64Array(M * n),
                cost = new Float64Array(M * n),
                tot = new Float64Array(M);
            for (let s = 0; s < M; s++) {
                let z = 0,
                    o = s * n;
                if (parent && a) {
                    entry.set(parent.entry.subarray(o, o + a), o);
                    cost.set(parent.cost.subarray(o, o + a), o);
                    for (let i = 0; i < a; i++) z += cost[o + i]
                }
                for (let i = a; i < n; i++) {
                    let v = x[i],
                        r = train.arrivals[o + v],
                        e = earliestWindow(p, v, i ? Math.max(r, entry[o + i - 1] + (p.dir[v] === p.dir[x[i - 1]] ? 15 : 65)) : r);
                    entry[o + i] = e;
                    cost[o + i] = vesselWeight(p, v) * (e - r);
                    z += cost[o + i];
                    if (parent && i >= b && x[i] === parent.x[i] && e === parent.entry[o + i]) {
                        hits++;
                        entry.set(parent.entry.subarray(o + i + 1, o + n), o + i + 1);
                        cost.set(parent.cost.subarray(o + i + 1, o + n), o + i + 1);
                        for (let k = i + 1; k < n; k++) z += cost[o + k];
                        break
                    }
                }
                tot[s] = z
            }
            let m = tot.reduce((a, b) => a + b, 0) / M,
                c = computeCVaRSorted(tot.slice().sort(), M, .95);
            return {
                x,
                entry,
                cost,
                tot,
                m,
                c,
                j: (1 - lambda) * m + lambda * c
            }
        }

        function mutate(a) {
            let y = Array.from(a.x),
                i = rand(n),
                k = rand(n),
                op = rand(4);
            if (op === 0)[y[i], y[k]] = [y[k], y[i]];
            else {
                if (op >= 2) {
                    let f = cache.get(a);
                    if (f) cacheHits++;
                    else {
                        let tail = new Float64Array(n),
                            delay = new Float64Array(n),
                            cut = a.tot.slice().sort()[Math.floor(.95 * M)];
                        for (let s = 0; s < M; s++)
                            for (let h = 0; h < n; h++) {
                                let v = a.cost[s * n + h];
                                delay[h] += v;
                                if (a.tot[s] >= cut) tail[h] += v
                            }
                        f = [tail, delay];
                        cache.set(a, f)
                    }
                    let v = f[op - 2];
                    i = rand(n);
                    for (let z = 0; z < 5; z++) {
                        let h = rand(n);
                        if (v[h] > v[i]) i = h
                    }
                    k = rand(i + 1)
                }
                y.splice(k, 0, y.splice(i, 1)[0])
            }
            return Int32Array.from(y)
        }
        const init = performance.now(),
            warm = solveRegret2(p, train, .95, lambda, defaultRegretWindow(n)),
            base = ev(warm),
            fc = ev(solveFCFS(p)),
            initMs = performance.now() - init;
        let cur = base,
            front = [base],
            best = base;
        const dom = (a, b) => a.m <= b.m && a.c <= b.c && (a.m < b.m || a.c < b.c);
        const start = performance.now();
        let last = 0,
            trace = [];
        record(base); record(fc);
        if (exploration && !dom(base,fc) && !(base.m===fc.m && base.c===fc.c)) front = dom(fc,base) ? [fc] : [base,fc];
        const weights = [0,.05,.1,.2,.35,.5,.65,.8,.9,.95,1];
        const scalar = weights.map(()=>base);
        const constrained = Array(5).fill(base);
        let caps = null, iteration = 0;
        while (performance.now() - start < ms) {
            const fraction = (performance.now()-start)/ms;
            let parent, candidate, score, slot;
            if (!exploration) parent = mode === 'pls' ? front[rand(front.length)] : cur;
            else if (fraction < .5) parent = front[rand(front.length)];
            else if (fraction < .75) {
                slot = iteration % weights.length;
                const l = weights[slot]; score = a => (1-l)*a.m+l*a.c;
                parent = scalar[slot];
                for (const a of front) if(score(a)<score(parent)) parent=a;
            } else if (fraction < .9) {
                if (!caps) { const lo=Math.min(...front.map(a=>a.c)), hi=Math.max(...front.map(a=>a.c)); caps=constrained.map((_,i)=>lo+(hi-lo)*(i+1)/6); }
                slot=iteration%caps.length;
                const cap=caps[slot];
                // Feasibility first, then expected cost.
                score=a=>a.c<=cap ? a.m : 1e30+1e20*(a.c-cap)/Math.max(1,cap);
                parent=constrained[slot];
                for(const a of front) if(score(a)<score(parent)) parent=a;
            } else {
                parent=front[rand(front.length)];
                candidate=Array.from(parent.x);
                for(let k=0;k<Math.max(2,Math.ceil(n*.1));k++) candidate.splice(rand(n),0,candidate.splice(rand(n),1)[0]);
                candidate=Int32Array.from(candidate);
            }
            const b=ev(candidate || mutate(parent),parent);
            iteration++; record(b);
            if(exploration && score) {
                const next=score(b)<=score(parent)?b:parent;
                if(fraction<.75) scalar[slot]=next; else constrained[slot]=next;
            }
            if (b.j < best.j) best = b;
            if (mode === 'pls' || exploration) {
                if (!front.some(a => dom(a, b) || a.m === b.m && a.c === b.c)) front = [...front.filter(a => !dom(b, a)), b]
            } else if (b.j <= cur.j) cur = b;
            let elapsed = performance.now() - start;
            if (elapsed - last > 100) {
                last = elapsed;
                trace.push([elapsed, best.j]);
                self.postMessage({
                    type: 'progress',
                    fraction: Math.min(1, elapsed / ms),
                    evals,
                    trace
                })
            }
        }

        const searchMs=performance.now()-start;
        const ordered=(mode==='pls'||exploration?front:[best]).sort((a,b)=>a.m-b.m);
        const recommendations={};
        if(exploration){
            const first=ordered[0], last=ordered[ordered.length-1];
            const norm=a=>[(a.m-first.m)/Math.max(1e-12,last.m-first.m),(a.c-last.c)/Math.max(1e-12,first.c-last.c)];
            const choose=(name,fn)=>{let k=0;for(let i=1;i<ordered.length;i++)if(fn(norm(ordered[i]))<fn(norm(ordered[k])))k=i; recommendations[k]=recommendations[k]?recommendations[k]+' / '+name:name;};
            choose('Efficiency',v=>v[0]); choose('Minimum risk',v=>v[1]); choose('Balanced',v=>Math.hypot(...v));
            for(const l of [.25,.75]) choose(l===.25?'Efficiency focused':'Risk focused',v=>(1-l)*v[0]+l*v[1]);
        }
        function pack(a) {
            let costs = Float64Array.from({
                    length: T
                }, (_, s) => decodeScenario(p, a.x, n, test.arrivals, s * n)),
                mean = costs.reduce((a, b) => a + b, 0) / T,
                cvar = computeCVaRSorted(costs.slice().sort(), T, .95);
            return {
                seq: Array.from(a.x),
                mean,
                cvar,
                trainMean: a.m,
                trainCVaR: a.c
            }
        }
        self.postMessage({
            type: 'done',
            p,
            arrivals: test.arrivals.slice(0, Math.min(T, 30) * n),
            baseline: pack(fc),
            warm: pack(base),
            front: ordered.map(pack),
            exploration, cloud, seen, recommendations, searchOnlyMs: searchMs,
            evals,
            hits,
            cacheHits,
            initMs,
            trace,
            searchMs: performance.now() - start
        });
    } catch (e) {
        self.postMessage({
            type: 'error',
            message: String(e)
        })
    }
};