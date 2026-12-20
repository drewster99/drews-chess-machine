// Chart drawing for the Engram series report. Two forms: a line chart (steps on x, one shared y scale, optional
// confidence bands, a zero rule, crosshair + tooltip listing every series at the hovered step) and a horizontal bar
// chart with error bars. Specs are declared as JSON in script elements of type application/json with a data-chart attribute naming their host elements;
// every label is inserted with textContent. Colors are CSS custom properties, so both themes follow the page tokens.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  const niceStep = (span, target) => {
    const raw = span / target, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    for (const m of [1, 2, 2.5, 5, 10]) if (raw <= m * mag) return m * mag;
    return 10 * mag;
  };
  const fmtStep = n => n >= 1000 ? (n / 1000).toLocaleString() + "k" : String(n);
  const fmtVal = (v, d) => v == null ? "–" : (v > 0 && d.signed ? "+" : "") + v.toFixed(d.digits ?? 1);

  function legend(host, series, kind) {
    const ul = document.createElement("ul");
    ul.className = "legend";
    for (const s of series) {
      const li = document.createElement("li");
      const key = document.createElement("span");
      key.className = kind === "bar" ? "key-box" : (s.dash ? "key-line dash" : "key-line");
      key.style.setProperty("--c", `var(${s.color})`);
      if (s.faint) key.style.opacity = "0.45";
      const name = document.createElement("span");
      name.textContent = s.name;
      li.append(key, name);
      ul.appendChild(li);
    }
    host.appendChild(ul);
  }

  function lineChart(host, spec) {
    const W = 760, H = spec.height || 300, L = 58, R = 16, T = 12, B = 40;
    if (spec.series.length > 1) legend(host, spec.series, "line");
    const box = document.createElement("div");
    box.className = "plot";
    host.appendChild(box);
    const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": spec.title || spec.yLabel}, box);
    const pts = spec.series.flatMap(s => s.points.filter(p => p[1] != null));
    const bandPts = spec.series.flatMap(s => (s.band || []).flatMap(b => [b[1], b[2]]));
    let xs = pts.map(p => p[0]);
    let x0 = spec.xMin ?? Math.min(...xs), x1 = spec.xMax ?? Math.max(...xs);
    // A chart whose points all sit at one step (a run with one checkpoint so far) gets a range around that step,
    // so the axis has width and its tick loop advances.
    if (x1 === x0) { x0 -= 1000; x1 += 1000; }
    let ys = pts.map(p => p[1]).concat(bandPts);
    if (spec.zero) ys.push(0);
    let y0 = spec.yMin ?? Math.min(...ys), y1 = spec.yMax ?? Math.max(...ys);
    const ystep = niceStep((y1 - y0) || 1, 5);
    y0 = Math.floor(y0 / ystep) * ystep; y1 = Math.ceil(y1 / ystep) * ystep;
    if (y1 === y0) y1 = y0 + ystep;
    const sx = x => L + (x - x0) / ((x1 - x0) || 1) * (W - L - R);
    const sy = y => T + (y1 - y) / (y1 - y0) * (H - T - B);
    for (let t = y0; t <= y1 + ystep * 1e-6; t += ystep) {
      el("line", {class: Math.abs(t) < ystep * 1e-6 && spec.zero ? "zero" : "grid", x1: L, x2: W - R, y1: sy(t), y2: sy(t)}, svg);
      const tx = el("text", {class: "tick", "text-anchor": "end", x: L - 8, y: sy(t) + 4}, svg);
      tx.textContent = (spec.signed && t > 0 ? "+" : "") + (Math.abs(ystep) < 0.01 ? t.toFixed(3) : Math.abs(ystep) < 1 ? t.toFixed(2) : Math.round(t));
    }
    const xstep = niceStep(x1 - x0, 8);
    for (let t = Math.ceil(x0 / xstep) * xstep; t <= x1; t += xstep) {
      const tx = el("text", {class: "tick", "text-anchor": "middle", x: sx(t), y: H - B + 18}, svg);
      tx.textContent = fmtStep(t);
    }
    el("text", {class: "axis", "text-anchor": "middle", x: (L + W - R) / 2, y: H - 4}, svg).textContent = spec.xLabel || "trainer step";
    el("text", {class: "axis", "text-anchor": "middle", transform: `translate(13,${(T + H - B) / 2}) rotate(-90)`}, svg).textContent = spec.yLabel;
    for (const s of spec.series) {
      if (s.band && s.band.length) {
        const up = s.band.map(b => `${sx(b[0]).toFixed(1)},${sy(b[2]).toFixed(1)}`);
        const dn = s.band.slice().reverse().map(b => `${sx(b[0]).toFixed(1)},${sy(b[1]).toFixed(1)}`);
        el("polygon", {points: up.concat(dn).join(" "), fill: `var(${s.color})`, "fill-opacity": 0.14, stroke: "none"}, svg);
      }
    }
    for (const s of spec.series) {
      let d = "", pen = false;
      for (const p of s.points) {
        if (p[1] == null) { pen = false; continue; }
        d += (pen ? "L" : "M") + sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1);
        pen = true;
      }
      el("path", {d, fill: "none", stroke: `var(${s.color})`, "stroke-width": s.width || 2, "stroke-linejoin": "round",
                  "stroke-dasharray": s.dash ? "5 4" : "none", opacity: s.faint ? 0.55 : 1}, svg);
      if (s.markers || (s.points.length < 12 && !s.width)) for (const p of s.points) if (p[1] != null)
        el("circle", {cx: sx(p[0]), cy: sy(p[1]), r: 4, fill: `var(${s.color})`, stroke: "var(--surface)", "stroke-width": 2}, svg);
      if (s.label) {
        const last = s.points.filter(p => p[1] != null).pop();
        if (last) {
          const t = el("text", {class: "direct", x: Math.min(sx(last[0]) + 6, W - R - 2), y: sy(last[1]) + 4, "text-anchor": sx(last[0]) + 60 > W ? "end" : "start"}, svg);
          t.textContent = s.label;
        }
      }
    }
    const allX = [...new Set(spec.series.flatMap(s => s.points.map(p => p[0])))].sort((a, b) => a - b);
    const hair = el("line", {class: "hair", y1: T, y2: H - B, x1: -10, x2: -10}, svg);
    const tip = document.createElement("div");
    tip.className = "tip";
    tip.hidden = true;
    box.appendChild(tip);
    const show = ev => {
      const r = svg.getBoundingClientRect();
      const px = (ev.clientX - r.left) / r.width * W;
      if (px < L || px > W - R) { hide(); return; }
      const xv = x0 + (px - L) / (W - L - R) * (x1 - x0);
      let best = allX[0];
      for (const x of allX) if (Math.abs(x - xv) < Math.abs(best - xv)) best = x;
      hair.setAttribute("x1", sx(best)); hair.setAttribute("x2", sx(best));
      tip.replaceChildren();
      const h = document.createElement("div");
      h.className = "tip-h";
      h.textContent = "step " + best.toLocaleString();
      tip.appendChild(h);
      for (const s of spec.series) {
        const p = s.points.find(q => q[0] === best);
        if (!p || p[1] == null) continue;
        const row = document.createElement("div");
        row.className = "tip-r";
        const key = document.createElement("span");
        key.className = "key-line";
        key.style.setProperty("--c", `var(${s.color})`);
        const v = document.createElement("b");
        let txt = fmtVal(p[1], spec);
        const b = (s.band || []).find(q => q[0] === best);
        if (b) txt += `  (${fmtVal(b[1], spec)} … ${fmtVal(b[2], spec)})`;
        v.textContent = txt;
        const n = document.createElement("span");
        n.textContent = s.name;
        row.append(key, v, n);
        tip.appendChild(row);
      }
      tip.hidden = false;
      const bx = box.getBoundingClientRect();
      let left = ev.clientX - bx.left + 14;
      if (left + tip.offsetWidth > bx.width) left = ev.clientX - bx.left - tip.offsetWidth - 14;
      tip.style.left = Math.max(0, left) + "px";
      tip.style.top = Math.max(0, ev.clientY - bx.top - 10) + "px";
    };
    const hide = () => { tip.hidden = true; hair.setAttribute("x1", -10); hair.setAttribute("x2", -10); };
    svg.addEventListener("pointermove", show);
    svg.addEventListener("pointerleave", hide);
  }

  function barChart(host, spec) {
    // spec.groups: [{label, bars: [{series index, value, lo, hi}]}]; one row per group, bars side by side vertically.
    const rowH = spec.rowHeight || 18, gap = 10, nS = spec.series.length;
    const W = 760, L = spec.labelWidth || 170, R = 70, T = 8;
    const groupH = nS * rowH + (nS - 1) * 2;
    const H = T + spec.groups.length * (groupH + gap) + 30;
    if (nS > 1) legend(host, spec.series, "bar");
    const box = document.createElement("div");
    box.className = "plot";
    host.appendChild(box);
    const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": spec.title || ""}, box);
    const vals = spec.groups.flatMap(g => g.bars.flatMap(b => [b.value, b.lo ?? b.value, b.hi ?? b.value])).concat([0]);
    let v0 = Math.min(...vals), v1 = Math.max(...vals);
    const st = niceStep((v1 - v0) || 1, 6);
    v0 = Math.floor(v0 / st) * st; v1 = Math.ceil(v1 / st) * st;
    const sx = v => L + (v - v0) / (v1 - v0) * (W - L - R);
    const bottom = H - 30;
    for (let t = v0; t <= v1 + st * 1e-6; t += st) {
      el("line", {class: Math.abs(t) < st * 1e-6 ? "zero" : "grid", x1: sx(t), x2: sx(t), y1: T, y2: bottom}, svg);
      el("text", {class: "tick", "text-anchor": "middle", x: sx(t), y: bottom + 16}, svg).textContent =
        (spec.signed && t > 0 ? "+" : "") + (st < 0.01 ? t.toFixed(3) : st < 1 ? t.toFixed(2) : Math.round(t));
    }
    el("text", {class: "axis", "text-anchor": "middle", x: (L + W - R) / 2, y: H - 2}, svg).textContent = spec.xLabel;
    const tip = document.createElement("div");
    tip.className = "tip";
    tip.hidden = true;
    box.appendChild(tip);
    spec.groups.forEach((g, gi) => {
      const gy = T + gi * (groupH + gap);
      el("text", {class: "cat", "text-anchor": "end", x: L - 10, y: gy + groupH / 2 + 4}, svg).textContent = g.label;
      g.bars.forEach((b, bi) => {
        if (b.value == null) return;
        const s = spec.series[b.series ?? bi];
        const y = gy + (b.series ?? bi) * (rowH + 2);   // a bar keeps its series' slot when another series has none here
        const a = sx(Math.min(0, b.value)), w = Math.abs(sx(b.value) - sx(0));
        const rect = el("rect", {x: a, y, width: Math.max(w, 1), height: rowH, rx: 3, fill: `var(${s.color})`, "fill-opacity": s.faint ? 0.4 : 1, class: "bar", tabindex: 0}, svg);
        if (b.lo != null) {
          el("line", {class: "err", x1: sx(b.lo), x2: sx(b.hi), y1: y + rowH / 2, y2: y + rowH / 2}, svg);
          for (const e of [b.lo, b.hi]) el("line", {class: "err", x1: sx(e), x2: sx(e), y1: y + 4, y2: y + rowH - 4}, svg);
        }
        const end = Math.max(sx(b.value), b.hi != null ? sx(b.hi) : 0, sx(0));
        el("text", {class: "val", x: end + 6, y: y + rowH / 2 + 4}, svg).textContent = fmtVal(b.value, spec);
        const showTip = ev => {
          tip.replaceChildren();
          const h = document.createElement("div"); h.className = "tip-h"; h.textContent = g.label;
          const r = document.createElement("div"); r.className = "tip-r";
          const v = document.createElement("b");
          v.textContent = fmtVal(b.value, spec) + (b.lo != null ? `  (95%: ${fmtVal(b.lo, spec)} … ${fmtVal(b.hi, spec)})` : "");
          const n = document.createElement("span"); n.textContent = s.name;
          r.append(v, n);
          tip.append(h, r);
          if (b.note) { const nn = document.createElement("div"); nn.className = "tip-n"; nn.textContent = b.note; tip.appendChild(nn); }
          tip.hidden = false;
          const bx = box.getBoundingClientRect(), rr = rect.getBoundingClientRect();
          tip.style.left = Math.min(rr.right - bx.left + 8, bx.width - tip.offsetWidth) + "px";
          tip.style.top = (rr.top - bx.top - 6) + "px";
        };
        rect.addEventListener("pointermove", showTip);
        rect.addEventListener("focus", showTip);
        rect.addEventListener("pointerleave", () => { tip.hidden = true; });
        rect.addEventListener("blur", () => { tip.hidden = true; });
      });
    });
  }

  for (const s of document.querySelectorAll('script[type="application/json"][data-chart]')) {
    const spec = JSON.parse(s.textContent);
    const host = document.getElementById(s.dataset.chart);
    (spec.kind === "bar" ? barChart : lineChart)(host, spec);
  }
})();
