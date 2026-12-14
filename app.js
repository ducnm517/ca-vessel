import {
    earliestWindow
} from './js/eval.js';
const $ = id => document.getElementById(id),
    num = id => Number($(id).value),
    fmt = x => Math.round(x).toLocaleString(),
    clock = x => `${Math.floor(x/60)}h ${String(Math.floor(x%60)).padStart(2,'0')}m`;
let worker, data, rows = [],
    selected = 0,
    playing = false,
    last = 0,
    points = [],
    horizon = 1;

function canvas(id, h) {
    let el = $(id),
        w = el.clientWidth,
        d = devicePixelRatio || 1;
    el.style.height = h + 'px';
    el.width = w * d;
    el.height = h * d;
    let c = el.getContext('2d');
    c.scale(d, d);
    c.font = '11px system-ui';
    return {
        c,
        w,
        h
    }
}

function line(c, x, y, X, Y, col = '#444') {
    c.strokeStyle = col;
    c.beginPath();
    c.moveTo(x, y);
    c.lineTo(X, Y);
    c.stroke()
}

function text(c, s, x, y, col = '#ffe66d', outline = false) {
    c.save();
    c.globalAlpha = 1;
    if (outline) {
        c.strokeStyle = '#111111';
        c.lineWidth = 3;
        c.lineJoin = 'round';
        c.strokeText(s, x, y);
    }
    c.fillStyle = col;
    c.fillText(s, x, y);
    c.restore();
}

function stop() {
    playing = false;
    $('play').textContent = 'Play'
}

function busy(v) {
    $('run').disabled = v;
    $('cancel').disabled = !v
}

function run() {
    let q = {
        n: num('n'),
        seed: num('seed'),
        sigma: num('sigma'),
        lambda: num('lambda'),
        ms: num('seconds') * 1000,
        regime: $('regime').value,
        mode: $('mode').value
    };
    if (!['n', 'seed', 'sigma', 'lambda', 'seconds'].every(id => $(id).checkValidity()) || !Object.values(q).every(v => typeof v !== 'number' || Number.isFinite(v))) {
        $('status').textContent = 'Check configuration values.';
        return
    }
    stop();
    worker?.terminate();
    worker = new Worker('./worker.js', {
        type: 'module'
    });
    busy(true);
    $('progress').value = 0;
    $('status').textContent = 'Constructing initial schedule…';
    worker.onerror = e => {
        busy(false);
        $('status').textContent = e.message
    };
    worker.onmessage = ({
        data: r
    }) => {
        if (r.type === 'progress') {
            $('progress').value = r.fraction;
            $('status').textContent = `Searching · ${fmt(r.evals)} evaluations`
        } else if (r.type === 'error') {
            busy(false);
            $('status').textContent = r.message
        } else {
            data = r;
            busy(false);
            $('progress').value = 1;
            $('status').textContent = `Done · setup ${Math.round(r.initMs)} ms · search and validation ${Math.round(r.searchMs)} ms`;
            $('solution').innerHTML = '<option value="fc">FCFS</option><option value="warm">Regret-2</option>' + r.front.map((_, i) => `<option value="${i}">${r.recommendations?.[i] || `Alternative ${i+1}`}</option>`).join('');
            $('exploreControls').hidden = !r.exploration;
            $('solution').value = Object.keys(r.recommendations || {}).find(k=>r.recommendations[k].includes('Balanced')) ?? String(Math.floor(r.front.length / 2));
            $('scenario').innerHTML = '<option value="-1">Nominal arrivals</option>' + Array.from({
                length: r.arrivals.length / r.p.n
            }, (_, i) => `<option value="${i}">Held-out scenario ${i+1}</option>`).join('');
            update()
        }
    };
    worker.postMessage(q)
}

function sol() {
    let s = $('solution').value;
    return s === 'fc' ? data.baseline : s === 'warm' ? data.warm : data.front[Number(s)]
}

function update() {
    if (!data) return;
    stop();
    let p = data.p,
        s = sol(),
        sc = num('scenario'),
        prev = 0,
        dir = -1;
    rows = s.seq.map(v => {
        let arr = sc < 0 ? p.nomArrival[v] : data.arrivals[sc * p.n + v],
            ready = Math.max(arr, dir < 0 ? 0 : prev + (dir === p.dir[v] ? p.cfg.hSame : p.cfg.transitTime + p.cfg.hRev)),
            entry = earliestWindow(p, v, ready);
        prev = entry;
        dir = p.dir[v];
        return {
            v,
            arr,
            entry,
            end: entry + p.cfg.transitTime,
            dir,
            draft: p.draft[v]
        }
    });
    horizon = Math.ceil(Math.max(...rows.map(r => r.end)));
    $('time').max = horizon;
    $('time').value = 0;
    selected = rows[0].v;
    $('mean').textContent = fmt(s.mean);
    $('risk').textContent = fmt(s.cvar);
    $('gain').textContent = (100 * (1 - s.mean / data.baseline.mean)).toFixed(1) + '%';
    $('evals').textContent = fmt(data.evals);
    $('vessels').innerHTML = rows.map(r => `<tr data-v="${r.v}"><td>V${r.v+1}</td><td>${r.dir?'Inbound':'Outbound'}</td><td>${r.draft.toFixed(2)} m</td><td>${clock(r.arr)}</td><td>${clock(r.entry)}</td><td>${fmt(r.entry-r.arr)} min</td></tr>`).join('');
    draw()
}

// Top-down merchant hull: broad stern, parallel midbody, curved tapered bow.
function drawVessel(c, x, y, length, beam, inbound, selected) {
    c.save();
    c.translate(x, y);
    if (!inbound) c.rotate(Math.PI);
    c.scale(length, beam);
    c.beginPath();
    c.moveTo(-.46, -.38);
    c.quadraticCurveTo(-.50, -.32, -.50, 0);
    c.quadraticCurveTo(-.50, .32, -.46, .38);
    c.quadraticCurveTo(-.40, .50, -.30, .50);
    c.lineTo(.25, .50);
    c.bezierCurveTo(.36, .50, .46, .23, .50, 0);
    c.bezierCurveTo(.46, -.23, .36, -.50, .25, -.50);
    c.lineTo(-.30, -.50);
    c.quadraticCurveTo(-.40, -.50, -.46, -.38);
    c.closePath();
    c.fillStyle = inbound ? '#77b9ed' : '#e4aa62';
    c.fill();
    c.strokeStyle = selected ? '#fff' : '#172b36';
    c.lineWidth = (selected ? 1.5 : .7) / length;
    c.stroke();
    // Cargo hatches and aft bridge.
    c.fillStyle = inbound ? '#477fa8' : '#a87540';
    const bays = Math.round(6 + (length / beam - 6.5) * 2);
    const pitch = .60 / bays;
    for (let i = 0; i < bays; i++) {
        for (let j = 0; j < 3; j++) {
            c.fillStyle = inbound ? (i % 2 ? '#528db5' : '#477fa8') : (i % 2 ? '#b9854a' : '#a87540');
            c.fillRect(-.24 + i * pitch, -.35 + j * .24, pitch * .87, .20);
        }
    }
    c.fillStyle = '#e1e5e5';
    c.fillRect(-.40, -.31, .13, .62);
    c.fillStyle = '#46545c';
    c.fillRect(-.30, -.23, .025, .46);
    c.restore();
}

function port() {
    let {
        c,
        w,
        h
    } = canvas('port', 260), t = num('time');
    // Keep hulls separated at the modeled 15-minute headway / 45-minute transit.
    const maxAspect = 8;
    const channelWidth = Math.min(76, Math.max(42, w * .075));
    const hullWidth = Math.min(channelWidth, Math.max(1, w * .5 * data.p.cfg.hSame / data.p.cfg.transitTime - 6) / (.9 * maxAspect));
    const bank = (h - channelWidth) / 2;
    const maxLength = hullWidth * .9 * maxAspect;
    const maxBeam = hullWidth * .9;
    c.fillStyle = '#203d50';
    c.fillRect(0, 0, w, h);
    c.fillStyle = '#465746';
    for (let flip of [false, true]) {
        c.beginPath();
        let y = v => flip ? h - v : v;
        c.moveTo(0, y(0));
        c.lineTo(w, y(0));
        c.lineTo(w, y(45));
        c.lineTo(w * .82, y(45));
        c.lineTo(w * .75, y(bank));
        c.lineTo(w * .25, y(bank));
        c.lineTo(w * .18, y(45));
        c.lineTo(0, y(45));
        c.fill()
    }
    text(c, 'SEA / ANCHORAGE', 12, 24);
    text(c, 'PORT BASIN', w - 100, 24);
    text(c, 'RESTRICTED CHANNEL', w * .5 - 62, 65);
    line(c, w * .25, h / 2, w * .75, h / 2, '#6d8898');
    let count = [0, 0, 0],
        queues = [0, 0];
    for (let r of rows) {
        if (t < r.arr) continue;
        let x, y;
        if (t < r.entry) {
            count[0]++;
            let k = queues[r.dir]++;
            const columns = Math.max(1, Math.floor(w * .18 / (maxLength + 8)));
            const rowHeight = maxBeam + 17;
            const queueRows = Math.max(1, Math.floor((h - 90) / rowHeight));
            if (k >= columns * queueRows) continue;
            const offset = (k % columns + .5) * w * .18 / columns;
            x = r.dir ? offset : w - offset;
            y = 45 + 17 + maxBeam / 2 + Math.floor(k / columns) * rowHeight
        } else if (t < r.end) {
            count[1]++;
            let f = (t - r.entry) / (r.end - r.entry);
            x = w * (r.dir ? .25 + .5 * f : .75 - .5 * f);
            y = h / 2
        } else {
            count[2]++;
            continue
        }
        // Draft is a visual proxy for hull dimensions, not a physical length model.
        const scale = Math.max(0, Math.min(1, (r.draft - 8) / 6));
        const beam = hullWidth * (.40 + .50 * scale);
        const aspect = 6.5 + 1.5 * scale;
        const length = beam * aspect;
        drawVessel(c, x, y, length, beam, r.dir, r.v === selected);
        c.save();
        c.textAlign = 'center';
        text(c, 'V' + (r.v + 1), x, y - beam / 2 - 4);
        c.restore();
    }
    $('clock').textContent = clock(t);
    $('counts').textContent = `${count[0]} waiting · ${count[1]} in transit · ${count[2]} complete`
}

function axes(c, w, h, xlabel, ylabel) {
    line(c, 48, 12, 48, h - 32);
    line(c, 48, h - 32, w - 12, h - 32);
    text(c, xlabel, w / 2 - 35, h - 8);
    text(c, ylabel, 5, 10)
}

let graphExpanded = false;
function pareto() {
    const mode = graphExpanded ? $('graphScale').value : 'focus';
    const panel = $('paretoPanel');
    const height = graphExpanded ? Math.max(180, panel.clientHeight - 48 - [...panel.children].filter(el=>el.id!=='pareto' && !el.hidden).reduce((sum,el)=>sum+el.getBoundingClientRect().height+12,0) - 12) : 220;
    const { c, w, h } = canvas('pareto', height);
    if(graphExpanded) c.font = '14px system-ui';
    const training = data.exploration && $('trainingView').checked;
    const convert = s => training ? {...s,mean:s.trainMean,cvar:s.trainCVaR}:s;
    const a = [...data.front, data.baseline, data.warm].map(convert);
    const cloud = training && $('showCloud').checked ? data.cloud.map(([mean,cvar])=>({mean,cvar})) : [];
    $('paretoInfo').textContent = training ? `Training objectives · ${cloud.length.toLocaleString()} sampled candidates / ${data.seen.toLocaleString()} evaluations · outlined: recommended` : 'Held-out mean / CVaR · click a point to select';
    // Signed logarithmic distance from the center of the optimized archive.
    // Each axis uses its own adaptive scale; raw costs remain unchanged.
    function scale(key) {
        const f = a.slice(0,data.front.length).map(s => s[key]);
        const min = Math.min(...f), max = Math.max(...f);
        const center = min + (max-min)/2;
        const unit = Math.max((max-min)/20, Math.abs(center)*1e-10, 1e-9);
        const log = mode === "linear" ? v=>v : mode === "log" ? v=>Math.log1p(v) : v => Math.sign(v-center)*Math.log1p(Math.abs(v-center)/unit);
        const inv = mode === "linear" ? v=>v : mode === "log" ? v=>Math.expm1(v) : v => center + Math.sign(v)*unit*Math.expm1(Math.abs(v));
        const values = [...a,...cloud].map(s => log(s[key]));
        const lo = Math.min(...values), hi = Math.max(...values);
        const pad = Math.max((hi-lo)*.06,.1);
        return {log, inv, lo:Math.max(log(0),lo-pad), hi:hi+pad};
    }
    const sx = scale('mean'), sy = scale('cvar');
    const {lo,hi} = sx, {lo:lr,hi:hr} = sy;
    const label = v => v >= 1 ? fmt(v) : Number(v.toPrecision(2)).toString();
    const ticks = (l, r, n) => Array.from({length:n}, (_, i) => l + (r-l)*i/(n-1));
    const yt = ticks(lr, hr, graphExpanded ? Math.max(4,Math.min(10,Math.floor(h/65))) : 4);
    const left = Math.ceil(Math.max(...yt.map(v => c.measureText(label(sy.inv(v))).width))) + 12;
    const right = Math.max(12, Math.ceil(c.measureText(label(sx.inv(hi))).width / 2) + 5);
    const top = 28, bottom = h - 42;
    const pw = Math.max(1, w-left-right);
    const X = v => left + pw*(v-lo)/(hi-lo);
    const Y = v => bottom - (bottom-top)*(v-lr)/(hr-lr);
    const xt = ticks(lo, hi, Math.max(2, Math.min(graphExpanded ? 12 : 5, Math.floor(pw/(graphExpanded?110:75))+1)));
    line(c,left,top,left,bottom);
    line(c,left,bottom,w-right,bottom);
    c.textAlign = 'right';
    for (const v of yt) {
        line(c,left,Y(v),w-right,Y(v),'#292929');
        text(c,label(sy.inv(v)),left-7,Y(v)+4);
    }
    c.textAlign = 'center';
    for (const v of xt) {
        line(c,X(v),top,X(v),bottom,'#292929');
        text(c,label(sx.inv(v)),X(v),bottom+15);
    }
    text(c,`Expected cost (${mode === 'focus' ? 'focus log' : mode})`,left+pw/2,h-5);
    c.textAlign = 'left';
    text(c,`CVaR (${mode === 'focus' ? 'focus log' : mode})`,5,14);
    c.save(); c.beginPath(); c.rect(left,top,pw,bottom-top); c.clip();
    c.fillStyle='rgba(180,180,180,.16)';
    for(const s of cloud) { c.beginPath(); c.arc(X(sx.log(s.mean)),Y(sy.log(s.cvar)),1.5,0,Math.PI*2); c.fill(); }
    if(training && data.front.length>1){ c.beginPath(); a.slice(0,data.front.length).forEach((s,i)=>{const x=X(sx.log(s.mean)),y=Y(sy.log(s.cvar)); i?c.lineTo(x,y):c.moveTo(x,y);}); c.strokeStyle='#999';c.setLineDash([3,4]);c.stroke(); }
    c.restore();
    points = a.map((s,i) => {
        const x = X(sx.log(s.mean)), y = Y(sy.log(s.cvar));
        const key = i < data.front.length ? String(i) : i === data.front.length ? 'fc' : 'warm';
        c.beginPath();
        c.arc(x,y,$('solution').value === key ? 6 : 4,0,Math.PI*2);
        c.fillStyle = key === 'fc' ? '#777' : key === 'warm' ? '#999' : '#eee';
        c.fill();
        if(data.exploration && data.recommendations[key]) { c.beginPath();c.arc(x,y,9,0,Math.PI*2);c.strokeStyle='#eee';c.stroke(); }
        if (key === 'fc' || key === 'warm') {
            const name = key === 'fc' ? 'FCFS' : 'Regret-2';
            const tx = Math.max(3, Math.min(x+8,w-c.measureText(name).width-4));
            text(c,name,tx,Math.max(12,y-9),'#ffe66d',true);
        }
        return {x,y,key};
    });
}

function tide() {
    let {
        c,
        w,
        h
    } = canvas('tide', 220), p = data.p, r = rows.find(r => r.v === selected), cfg = p.cfg, t = num('time'), start = Math.floor(t / cfg.tidePeriod) * cfg.tidePeriod, span = cfg.tidePeriod * 2, depth = cfg.baseDepth + cfg.tideMean, req = r.draft + cfg.minUKC, lo = Math.min(depth - cfg.tideAmp, req) - .5, hi = Math.max(depth + cfg.tideAmp, req) + .5, Y = v => h - 32 - (v - lo) / (hi - lo) * (h - 48);
    axes(c, w, h, 'Time (hours)', 'Depth (m)');
    for (let i = 0; i < w - 64; i++) {
        let tm = start + i / (w - 64) * span;
        if (Math.abs(earliestWindow(p, r.v, tm) - tm) < 1e-7) {
            c.fillStyle = '#303030';
            c.fillRect(48 + i, 12, 1, h - 44)
        }
    }
    c.beginPath();
    for (let i = 0; i <= w - 64; i++) {
        let tm = start + i / (w - 64) * span,
            y = Y(depth + cfg.tideAmp * Math.sin(tm * 2 * Math.PI / cfg.tidePeriod + cfg.tidePhase));
        i ? c.lineTo(48 + i, y) : c.moveTo(48 + i, y)
    }
    c.strokeStyle = '#ddd';
    c.stroke();
    line(c, 48, Y(req), w - 16, Y(req), '#888');
    text(c, req.toFixed(1) + ' m', 4, Y(req));
    line(c, 48 + (t - start) / span * (w - 64), 12, 48 + (t - start) / span * (w - 64), h - 32, '#aaa');
    for (let i = 0; i < 3; i++) text(c, ((start + span * i / 2) / 60).toFixed(1), 48 + (w - 64) * i / 2 - 8, h - 18);
    $('tideInfo').textContent = `V${r.v+1} · draft ${r.draft.toFixed(2)} m · shaded: feasible entry`
}

function timeline() {
    let {
        c,
        w,
        h
    } = canvas('timeline', Math.max(160, rows.length * 20 + 30)), X = t => 54 + t / horizon * (w - 65);
    for (let i = 0; i <= 4; i++) {
        let t = horizon * i / 4;
        line(c, X(t), 15, X(t), h, '#333');
        text(c, clock(t), X(t) - 10, 10)
    }
    rows.forEach((r, i) => {
        let y = 20 + i * 20;
        text(c, 'V' + (r.v + 1), 3, y + 11);
        c.strokeStyle = '#777';
        c.strokeRect(X(r.arr), y, Math.max(0, X(r.entry) - X(r.arr)), 12);
        c.fillStyle = r.dir ? '#ddd' : '#888';
        c.fillRect(X(r.entry), y, Math.max(1, X(r.end) - X(r.entry)), 12)
    });
    line(c, X(num('time')), 15, X(num('time')), h, '#fff')
}

function draw() {
    if (data) {
        port();
        pareto();
        tide();
        timeline()
    }
}
$('run').onclick = run;
$('cancel').onclick = () => {
    worker?.terminate();
    busy(false);
    $('status').textContent = 'Cancelled';
    $('progress').value = 0
};
$('solution').onchange = update;
$('scenario').onchange = update;
$('time').oninput = () => {
    port();
    tide();
    timeline()
};
$('reset').onclick = () => {
    stop();
    $('time').value = 0;
    draw()
};
$('play').onclick = () => {
    if (!data) return;
    if (playing) {
        stop();
        return
    }
    if (num('time') >= horizon) $('time').value = 0;
    playing = true;
    last = performance.now();
    $('play').textContent = 'Pause';
    requestAnimationFrame(tick)
};
let sim = 0;

function tick(now) {
    if (!playing) return;
    sim += Math.min(.1, (now - last) / 1000) * num('speed') / 60;
    last = now;
    if (sim >= 1) {
        $('time').value = Math.min(horizon, num('time') + Math.floor(sim));
        sim %= 1;
        port();
        tide();
        timeline()
    }
    if (num('time') >= horizon) stop();
    else requestAnimationFrame(tick)
}
$('pareto').onclick = e => {
    let r = e.target.getBoundingClientRect(),
        x = e.clientX - r.left,
        y = e.clientY - r.top,
        p = points.reduce((a, b) => !a || Math.hypot(b.x - x, b.y - y) < Math.hypot(a.x - x, a.y - y) ? b : a, null);
    if (p && Math.hypot(p.x - x, p.y - y) < 18) {
        $('solution').value = p.key;
        update()
    }
};
$('vessels').onclick = e => {
    let r = e.target.closest('tr[data-v]');
    if (r) {
        selected = Number(r.dataset.v);
        draw()
    }
};
$('export').onclick = () => {
    if (!data) return;
    let blob = new Blob([JSON.stringify({
            solution: sol(),
            scenario: num('scenario'),
            rows,
            config: data.p.cfg
        }, null, 2)], {
            type: 'application/json'
        }),
        a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'schedule.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000)
};
$('trainingView').onchange = $('showCloud').onchange = () => {if(data) pareto()};
function extendGraph(open) {
    graphExpanded = open;
    $('paretoPanel').classList.toggle('expanded', open);
    document.body.classList.toggle('graph-expanded', open);
    $('graphScale').hidden = !open;
    if(open) $('graphScale').value = 'linear';
    $('extendGraph').textContent = open ? 'Close graph' : 'Extend graph';
    $('extendGraph').setAttribute('aria-expanded', String(open));
    if(data) pareto();
}
$('extendGraph').onclick = () => extendGraph(!graphExpanded);
$('graphScale').onchange = () => { if(data) pareto(); };
window.addEventListener('keydown', e => { if(e.key === 'Escape' && graphExpanded) extendGraph(false); });
window.addEventListener('resize', draw);
run();