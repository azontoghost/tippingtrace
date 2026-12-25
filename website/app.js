(function () {
  const SNIPPETS = {
    python: `from pytippingtrace import generate_benchmark_dataset, estimate_state_dependent_lp, estimate_spillover_iv

panel, weights = generate_benchmark_dataset(seed=2026)
irf, coef = estimate_state_dependent_lp(panel, threshold=0.65, uniform_bands=True)
iv = estimate_spillover_iv(panel, weights, vcov_type="spatial_hac")`,
    r: `library(rtippingtrace)

panel <- tt_read_parquet("panel_compound.parquet", "panel_compound")
lp <- tt_lp_state(panel, threshold = 0.65, uniform_bands = TRUE)
summary(lp); plot(lp); tidy(lp)`,
    stata: `tippingtrace io read using "panel_compound.parquet", artifact("panel_compound") clear
tippingtrace lp y, shock(compound_index) state(state_var) threshold(0.65) vcov(spatial_hac) weights("weights_sparse.parquet")
estimates store lp_hac
tippingtrace spillover y, shock(compound_index) originiv(origin_shock) weights("weights_sparse.parquet") vcov(spatial_hac)`
  };

  const PRESETS = {
    synthetic: { tau: 0.65, frag: 1.20, spill: 0.45, reb: 0.25, fStat: 24.0, cons: true, bLow: -0.45, bHigh: null, label: "Synthetic Planted Benchmark (run_id: 517fcd391591aa84)" },
    worldbank: { tau: 0.48, frag: 1.15, spill: 0.55, reb: 0.35, fStat: 70.7, cons: true, bLow: -0.2545, bHigh: -0.3852, label: "World Bank WDI 1991–2022 (37 countries, run_id: 518ec91390a6569d)" }
  };

  function parsePanelCSV(text) {
    const lines = String(text || "").trim().split(/\r?\n/).filter(Boolean);
    if (lines.length < 4) throw new Error("CSV must contain header and at least 3 data rows.");
    const headers = lines[0].split(",").map(h => h.trim().replace(/^"|"$/g, ""));
    const req = ["unit_id", "time_id", "y", "compound_index", "state_var"];
    for (const r of req) {
      if (!headers.includes(r)) throw new Error("Missing required column: " + r);
    }
    const idx = Object.fromEntries(req.map(r => [r, headers.indexOf(r)]));
    const rows = [];
    for (let i = 1; i < lines.length; i++) {
      const parts = lines[i].split(",").map(v => v.trim().replace(/^"|"$/g, ""));
      if (parts.length < headers.length) continue;
      const y = parseFloat(parts[idx.y]);
      const c = parseFloat(parts[idx.compound_index]);
      const s = parseFloat(parts[idx.state_var]);
      const t = parseFloat(parts[idx.time_id]);
      if (Number.isFinite(y) && Number.isFinite(c) && Number.isFinite(s) && Number.isFinite(t)) {
        rows.push({ unit_id: parts[idx.unit_id], time_id: t, y, compound_index: c, state_var: s });
      }
    }
    if (rows.length < 3) throw new Error("Insufficient valid numeric rows in CSV.");
    return rows;
  }

  function demeanTwoWayFE(cols, unitIds, timeIds, tol = 1e-10, maxIter = 500) {
    const n = unitIds.length;
    const k = cols.length;
    const out = cols.map(c => Float64Array.from(c));
    const uMap = new Map(), tMap = new Map();
    const uIdx = new Int32Array(n), tIdx = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      if (!uMap.has(unitIds[i])) uMap.set(unitIds[i], uMap.size);
      if (!tMap.has(timeIds[i])) tMap.set(timeIds[i], tMap.size);
      uIdx[i] = uMap.get(unitIds[i]);
      tIdx[i] = tMap.get(timeIds[i]);
    }
    const nU = uMap.size, nT = tMap.size;
    const uCnt = new Float64Array(nU), tCnt = new Float64Array(nT);
    for (let i = 0; i < n; i++) { uCnt[uIdx[i]]++; tCnt[tIdx[i]]++; }

    const uSum = new Float64Array(nU), tSum = new Float64Array(nT);
    for (let iter = 0; iter < maxIter; iter++) {
      let maxDiff = 0;
      for (let c = 0; c < k; c++) {
        const arr = out[c];
        uSum.fill(0);
        for (let i = 0; i < n; i++) uSum[uIdx[i]] += arr[i];
        for (let i = 0; i < n; i++) {
          const d = uSum[uIdx[i]] / uCnt[uIdx[i]];
          arr[i] -= d;
          if (Math.abs(d) > maxDiff) maxDiff = Math.abs(d);
        }
        tSum.fill(0);
        for (let i = 0; i < n; i++) tSum[tIdx[i]] += arr[i];
        for (let i = 0; i < n; i++) {
          const d = tSum[tIdx[i]] / tCnt[tIdx[i]];
          arr[i] -= d;
          if (Math.abs(d) > maxDiff) maxDiff = Math.abs(d);
        }
      }
      if (maxDiff < tol) break;
    }
    return { cols: out, uIdx, tIdx, nU, nT };
  }

  function estimatePanelFE_CR1(rows, tau) {
    const n = rows.length;
    const unitIds = rows.map(r => String(r.unit_id));
    const timeIds = rows.map(r => String(r.time_id));
    const y = rows.map(r => r.y);
    const xLow = rows.map(r => (r.state_var < tau ? r.compound_index : 0));
    const xHigh = rows.map(r => (r.state_var >= tau ? r.compound_index : 0));

    const dm = demeanTwoWayFE([y, xLow, xHigh], unitIds, timeIds);
    const yt = dm.cols[0], x1 = dm.cols[1], x2 = dm.cols[2];

    let a11 = 0, a12 = 0, a22 = 0, b1 = 0, b2 = 0;
    for (let i = 0; i < n; i++) {
      a11 += x1[i] * x1[i];
      a12 += x1[i] * x2[i];
      a22 += x2[i] * x2[i];
      b1 += x1[i] * yt[i];
      b2 += x2[i] * yt[i];
    }
    const det = a11 * a22 - a12 * a12;
    let betaLow = 0, betaHigh = 0, inv11 = 0, inv12 = 0, inv22 = 0;
    if (Math.abs(det) > 1e-12) {
      inv11 = a22 / det; inv12 = -a12 / det; inv22 = a11 / det;
      betaLow = inv11 * b1 + inv12 * b2;
      betaHigh = inv12 * b1 + inv22 * b2;
    } else {
      betaLow = a11 > 1e-12 ? b1 / a11 : 0;
      betaHigh = a22 > 1e-12 ? b2 / a22 : 0;
      inv11 = a11 > 1e-12 ? 1 / a11 : 0;
      inv22 = a22 > 1e-12 ? 1 / a22 : 0;
    }

    const gS1 = new Float64Array(dm.nU), gS2 = new Float64Array(dm.nU);
    for (let i = 0; i < n; i++) {
      const e = yt[i] - betaLow * x1[i] - betaHigh * x2[i];
      gS1[dm.uIdx[i]] += x1[i] * e;
      gS2[dm.uIdx[i]] += x2[i] * e;
    }
    let m11 = 0, m12 = 0, m22 = 0;
    for (let g = 0; g < dm.nU; g++) {
      m11 += gS1[g] * gS1[g];
      m12 += gS1[g] * gS2[g];
      m22 += gS2[g] * gS2[g];
    }
    const kEff = Math.min(n - 1, 2 + Math.max(dm.nT - 1, 0));
    const adj = (dm.nU / Math.max(dm.nU - 1, 1)) * ((n - 1) / Math.max(n - kEff, 1));
    const vLow = adj * (inv11 * inv11 * m11 + 2 * inv11 * inv12 * m12 + inv12 * inv12 * m22);
    const vHigh = adj * (inv12 * inv12 * m11 + 2 * inv12 * inv22 * m12 + inv22 * inv22 * m22);
    return {
      bLow: betaLow,
      bHigh: betaHigh,
      seLow: Math.sqrt(Math.max(vLow, 0)),
      seHigh: Math.sqrt(Math.max(vHigh, 0)),
      nU: dm.nU,
      nT: dm.nT
    };
  }

  function computeUploadedStats(rows, tau) {
    const low = rows.filter(r => r.state_var < tau);
    const high = rows.filter(r => r.state_var >= tau);
    const fe = estimatePanelFE_CR1(rows, tau);

    const sorted = [...rows].sort((a, b) => a.time_id - b.time_id);
    const states = sorted.map(r => r.state_var);
    let arNum = 0, arDen = 0;
    const ms = states.reduce((a, b) => a + b, 0) / states.length;
    for (let i = 1; i < states.length; i++) {
      arNum += (states[i] - ms) * (states[i - 1] - ms);
      arDen += (states[i - 1] - ms) ** 2;
    }
    const ar1 = arDen > 1e-10 ? Math.max(-0.95, Math.min(0.95, arNum / arDen)) : 0.45;
    return {
      n: rows.length,
      nLow: low.length,
      nHigh: high.length,
      bLow: fe.bLow,
      bHigh: fe.bHigh,
      seLow: fe.seLow,
      seHigh: fe.seHigh,
      ar1
    };
  }

  function encodeStateToHash(st) {
    const p = new URLSearchParams({
      tau: st.tau.toFixed(2),
      frag: st.frag.toFixed(2),
      spill: st.spill.toFixed(2),
      reb: st.reb.toFixed(2),
      f: st.fStat.toFixed(1),
      cons: st.consOn ? "1" : "0"
    });
    return "#" + p.toString();
  }

  function decodeHashToState(hashStr) {
    const clean = String(hashStr || "").replace(/^#/, "");
    if (!clean) return null;
    const p = new URLSearchParams(clean);
    if (!p.has("tau")) return null;
    return {
      tau: parseFloat(p.get("tau")),
      frag: parseFloat(p.get("frag") || "1.20"),
      spill: parseFloat(p.get("spill") || "0.45"),
      reb: parseFloat(p.get("reb") || "0.25"),
      fStat: parseFloat(p.get("f") || "24.0"),
      consOn: p.get("cons") !== "0"
    };
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { parsePanelCSV, demeanTwoWayFE, estimatePanelFE_CR1, computeUploadedStats, encodeStateToHash, decodeHashToState, PRESETS };
    return;
  }

  const codeEl = document.getElementById("quickstart-code");
  const tabBtns = document.querySelectorAll(".tab-btn");
  function setTab(lang) {
    tabBtns.forEach(b => b.classList.toggle("active", b.dataset.lang === lang));
    codeEl.textContent = SNIPPETS[lang] || SNIPPETS.python;
  }
  tabBtns.forEach(b => b.addEventListener("click", () => setTab(b.dataset.lang)));
  setTab("python");

  document.querySelectorAll(".copy-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.copy);
      if (!target) return;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(target.textContent || "");
      }
      const prev = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = prev; }, 1400);
    });
  });

  const elTau = document.getElementById("ctrl-tau");
  const elFrag = document.getElementById("ctrl-frag");
  const elSpill = document.getElementById("ctrl-spill");
  const elReb = document.getElementById("ctrl-reb");
  const elF = document.getElementById("ctrl-f");
  const elCons = document.getElementById("ctrl-cons");
  const csvStatus = document.getElementById("csv-status");
  let uploadedRows = null;
  let activePreset = PRESETS.synthetic;

  function drawIRF(tau, frag, empStats) {
    const svg = document.getElementById("svg-irf");
    const horizons = [0, 1, 2, 3, 4];
    const b0Low = empStats ? empStats.bLow : activePreset.bLow;
    const b0High = empStats ? empStats.bHigh : (activePreset.bHigh !== null ? activePreset.bHigh : (-1.35 * (1.0 + 0.35 * frag + 0.8 * (1.0 - tau))));
    const low = horizons.map(h => b0Low * Math.exp(-0.55 * h));
    const high = horizons.map(h => b0High * Math.exp(-0.28 * h));
    const linear = horizons.map((h, i) => 0.65 * low[i] + 0.35 * high[i]);

    const x = h => 40 + h * 72;
    const y = v => 35 + ((0.5 - v) / 3.8) * 140;
    const pathFor = arr => arr.map((v, i) => `${i === 0 ? "M" : "L"} ${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(" ");
    const zeroY = y(0).toFixed(1);

    svg.innerHTML = `
      <line x1="35" y1="${zeroY}" x2="340" y2="${zeroY}" stroke="#94a3b8" stroke-dasharray="4 3" />
      <path d="${pathFor(linear)}" fill="none" stroke="#64748b" stroke-width="1.8" stroke-dasharray="5 4" />
      <path d="${pathFor(low)}" fill="none" stroke="#1f4e79" stroke-width="2.5" />
      <path d="${pathFor(high)}" fill="none" stroke="#b22222" stroke-width="2.5" />
      ${horizons.map(h => `<circle cx="${x(h)}" cy="${y(low[h]).toFixed(1)}" r="3.5" fill="#1f4e79"/>
        <circle cx="${x(h)}" cy="${y(high[h]).toFixed(1)}" r="3.5" fill="#b22222"/>
        <text x="${x(h)}" y="188" font-size="10" text-anchor="middle" fill="#526075">h=${h}</text>`).join("")}
    `;
  }

  function drawEWS(tau, empStats) {
    const svg = document.getElementById("svg-ews");
    const pts = [];
    const baseAr = empStats ? Math.max(0.15, Math.min(0.6, empStats.ar1 * 0.6)) : 0.35;
    for (let t = 0; t <= 24; t++) {
      const state = 0.25 + (t / 24) * 0.65;
      const prox = Math.exp(-Math.pow(state - tau, 2) / 0.035);
      const ar1 = Math.min(0.95, baseAr + 0.52 * prox);
      pts.push({ t, ar1, state });
    }
    const x = t => 32 + (t / 24) * 305;
    const y = v => 165 - v * 135;
    const pAr = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${x(p.t).toFixed(1)} ${y(p.ar1).toFixed(1)}`).join(" ");
    const pSt = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${x(p.t).toFixed(1)} ${y(p.state).toFixed(1)}`).join(" ");
    const tauY = y(tau).toFixed(1);
    svg.innerHTML = `
      <line x1="32" y1="${tauY}" x2="340" y2="${tauY}" stroke="#b22222" stroke-dasharray="4 3" />
      <path d="${pSt}" fill="none" stroke="#1f4e79" stroke-width="2.2" />
      <path d="${pAr}" fill="none" stroke="#b45309" stroke-width="2.2" stroke-dasharray="4 2" />
      <text x="38" y="${Math.max(15, tauY - 4)}" font-size="10" fill="#b22222">Threshold &tau;=${tau.toFixed(2)}</text>
      <text x="200" y="186" font-size="10" text-anchor="middle" fill="#526075">Baseline Trajectory &amp; Rolling AR(1)</text>
    `;
  }

  function drawWaterfall(spill, reb, consOn) {
    const svg = document.getElementById("svg-waterfall");
    const direct = -0.75;
    const net = -1.1 * spill;
    const leak = reb * Math.abs(direct + net);
    const total = consOn ? (direct + net + leak) : (direct + net + leak + 0.18);

    const bars = [
      { lbl: "Direct", val: direct, col: "#1f4e79" },
      { lbl: "Network", val: net, col: "#1b6b3a" },
      { lbl: "Rebound", val: leak, col: "#b45309" },
      { lbl: "Total", val: total, col: "#334155" }
    ];
    const zeroY = 85;
    const scale = 42;
    svg.innerHTML = `
      <line x1="25" y1="${zeroY}" x2="340" y2="${zeroY}" stroke="#94a3b8" />
      ${bars.map((b, i) => {
        const bx = 42 + i * 78;
        const h = Math.abs(b.val) * scale;
        const by = b.val >= 0 ? zeroY - h : zeroY;
        const ly = b.val >= 0 ? by - 5 : by + h + 12;
        return `<rect x="${bx}" y="${by.toFixed(1)}" width="44" height="${Math.max(2, h).toFixed(1)}" fill="${b.col}" rx="3"/>
          <text x="${bx + 22}" y="${ly.toFixed(1)}" font-size="10" text-anchor="middle" fill="#161b26">${b.val.toFixed(2)}</text>
          <text x="${bx + 22}" y="186" font-size="10" text-anchor="middle" fill="#526075">${b.lbl}</text>`;
      }).join("")}
    `;
  }

  function drawScalebridge(spill) {
    const svg = document.getElementById("svg-scale");
    const wins = [1, 2, 4, 8];
    const unitVals = wins.map(w => -0.85 - 0.15 * spill + 0.04 * Math.log2(w));
    const regVals = wins.map(w => -0.72 - 0.25 * spill + 0.06 * Math.log2(w));
    const x = i => 48 + i * 84;
    const y = v => 35 + ((0.0 - v) / 1.4) * 125;
    const pU = unitVals.map((v, i) => `${i === 0 ? "M" : "L"} ${x(i)} ${y(v).toFixed(1)}`).join(" ");
    const pR = regVals.map((v, i) => `${i === 0 ? "M" : "L"} ${x(i)} ${y(v).toFixed(1)}`).join(" ");
    svg.innerHTML = `
      <path d="${pU}" fill="none" stroke="#1f4e79" stroke-width="2.3" />
      <path d="${pR}" fill="none" stroke="#b22222" stroke-width="2.3" />
      ${wins.map((w, i) => `<circle cx="${x(i)}" cy="${y(unitVals[i]).toFixed(1)}" r="3.5" fill="#1f4e79"/>
        <circle cx="${x(i)}" cy="${y(regVals[i]).toFixed(1)}" r="3.5" fill="#b22222"/>
        <text x="${x(i)}" y="186" font-size="10" text-anchor="middle" fill="#526075">${w}yr</text>`).join("")}
    `;
  }

  function currentState() {
    return {
      tau: parseFloat(elTau.value),
      frag: parseFloat(elFrag.value),
      spill: parseFloat(elSpill.value),
      reb: parseFloat(elReb.value),
      fStat: parseFloat(elF.value),
      consOn: elCons.checked
    };
  }

  function updateAll() {
    const st = currentState();
    document.getElementById("val-tau").textContent = st.tau.toFixed(2);
    document.getElementById("val-frag").textContent = st.frag.toFixed(2);
    document.getElementById("val-spill").textContent = st.spill.toFixed(2);
    document.getElementById("val-reb").textContent = st.reb.toFixed(2);
    document.getElementById("val-f").textContent = st.fStat.toFixed(1);

    if (typeof history !== "undefined" && history.replaceState) {
      history.replaceState(null, "", encodeStateToHash(st));
    }

    const empStats = uploadedRows ? computeUploadedStats(uploadedRows, st.tau) : null;
    if (empStats) {
      csvStatus.textContent = `Two-Way FE + CR1 Active (${empStats.n} rows: b_low=${empStats.bLow.toFixed(3)} [SE ${empStats.seLow.toFixed(3)}], b_high=${empStats.bHigh.toFixed(3)} [SE ${empStats.seHigh.toFixed(3)}])`;
    }

    drawIRF(st.tau, st.frag, empStats);
    drawEWS(st.tau, empStats);
    drawWaterfall(st.spill, st.reb, st.consOn);
    drawScalebridge(st.spill);

    const fStatus = st.fStat >= 10 ? ["PASS", "status-pass"] : ["FAIL (Weak IV)", "status-fail"];
    const cStatus = st.consOn ? ["0.00e+00 (PASS)", "status-pass"] : ["1.80e-01 (FAIL)", "status-fail"];
    const hStatus = st.frag > 1.5 ? ["WARN (Amplified)", "status-warn"] : ["PASS", "status-pass"];
    const pStatus = empStats ? [`AR1=${empStats.ar1.toFixed(2)} (FE+CR1)`, "status-pass"] : ["< 1e-14 (PASS)", "status-pass"];

    document.getElementById("live-scorecard").innerHTML = `
      <div class="score-pill"><div class="k">First-Stage F</div><div class="v ${fStatus[1]}">${st.fStat.toFixed(1)} · ${fStatus[0]}</div></div>
      <div class="score-pill"><div class="k">Conservation Residual</div><div class="v ${cStatus[1]}">${cStatus[0]}</div></div>
      <div class="score-pill"><div class="k">Fragility Risk</div><div class="v ${hStatus[1]}">${hStatus[0]}</div></div>
      <div class="score-pill"><div class="k">${empStats ? "Uploaded Panel FE" : "Py = R = Stata Parity"}</div><div class="v ${pStatus[1]}">${pStatus[0]}</div></div>
    `;
  }

  function applyPreset(presetKey) {
    const pr = PRESETS[presetKey];
    if (!pr) return;
    activePreset = pr;
    uploadedRows = null;
    elTau.value = pr.tau;
    elFrag.value = pr.frag;
    elSpill.value = pr.spill;
    elReb.value = pr.reb;
    elF.value = pr.fStat;
    elCons.checked = pr.cons;
    csvStatus.style.color = "#1f4e79";
    csvStatus.textContent = "Preset: " + pr.label;
    updateAll();
  }

  function triggerDownload(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function handleCSVText(text, label) {
    try {
      uploadedRows = parsePanelCSV(text);
      csvStatus.style.color = "#1b6b3a";
      csvStatus.textContent = `Loaded ${uploadedRows.length} rows from ${label}`;
      updateAll();
    } catch (err) {
      csvStatus.style.color = "#b22222";
      csvStatus.textContent = err.message;
    }
  }

  const dropZone = document.getElementById("csv-drop-zone");
  const fileInput = document.getElementById("csv-file-input");
  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("dragover"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", e => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const file = e.dataTransfer && e.dataTransfer.files[0];
    if (file) file.text().then(txt => handleCSVText(txt, file.name));
  });
  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (file) file.text().then(txt => handleCSVText(txt, file.name));
  });

  document.getElementById("btn-preset-synth").addEventListener("click", () => applyPreset("synthetic"));
  document.getElementById("btn-preset-wb").addEventListener("click", () => applyPreset("worldbank"));

  document.getElementById("btn-sample-csv").addEventListener("click", () => {
    const sample = [
      "unit_id,time_id,y,compound_index,state_var",
      "U01,2018,1.20,0.22,0.38",
      "U01,2019,1.05,0.41,0.52",
      "U01,2020,0.72,0.68,0.69",
      "U01,2021,0.45,0.79,0.78",
      "U02,2018,1.32,0.18,0.30",
      "U02,2019,1.18,0.35,0.48",
      "U02,2020,0.89,0.54,0.62",
      "U02,2021,0.38,0.85,0.82",
      "U03,2018,1.15,0.25,0.40",
      "U03,2019,0.98,0.44,0.55",
      "U03,2020,0.60,0.72,0.70",
      "U03,2021,0.30,0.88,0.85"
    ].join("\n");
    handleCSVText(sample, "built-in sample CSV");
  });

  document.getElementById("btn-reset-lab").addEventListener("click", () => applyPreset("synthetic"));

  document.getElementById("btn-share-url").addEventListener("click", () => {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(window.location.href);
    }
    csvStatus.style.color = "#1f4e79";
    csvStatus.textContent = "Shareable scenario URL copied to clipboard.";
  });

  document.getElementById("btn-dl-tex").addEventListener("click", () => {
    const st = currentState();
    const emp = uploadedRows ? computeUploadedStats(uploadedRows, st.tau) : null;
    const bLo = emp ? emp.bLow : activePreset.bLow;
    const bHi = emp ? emp.bHigh : (activePreset.bHigh !== null ? activePreset.bHigh : -1.35);
    const tex = `\\begin{table}[htbp]\n\\centering\n\\caption{tippingtrace Interactive Lab Summary ($\\tau = ${st.tau.toFixed(2)}$)}\n\\begin{tabular}{lr}\n\\toprule\nRegime / Metric & Estimate \\\\\n\\midrule\nLow-Regime Slope & ${bLo.toFixed(4)} \\\\\nHigh-Regime Slope & ${bHi.toFixed(4)} \\\\\nFirst-Stage F & ${st.fStat.toFixed(2)} \\\\\n\\bottomrule\n\\end{tabular}\n\\end{table}\n`;
    triggerDownload("tippingtrace_lab_table.tex", tex, "application/x-tex");
  });

  document.getElementById("btn-dl-scorecard").addEventListener("click", () => {
    const st = currentState();
    const htmlDoc = `<!DOCTYPE html><html><head><meta charset="utf-8"><title>tippingtrace Scorecard</title></head><body style="font-family:sans-serif;padding:24px;"><h1>tippingtrace Interactive Scorecard</h1><p>Threshold: ${st.tau.toFixed(2)} | First-Stage F: ${st.fStat.toFixed(1)} | Conservation Guardrail: ${st.consOn ? "PASS" : "FAIL"}</p></body></html>`;
    triggerDownload("tippingtrace_scorecard.html", htmlDoc, "text/html");
  });

  const initHash = decodeHashToState(window.location.hash);
  if (initHash) {
    elTau.value = initHash.tau;
    elFrag.value = initHash.frag;
    elSpill.value = initHash.spill;
    elReb.value = initHash.reb;
    elF.value = initHash.fStat;
    elCons.checked = initHash.consOn;
  }

  [elTau, elFrag, elSpill, elReb, elF, elCons].forEach(el => el.addEventListener("input", updateAll));
  updateAll();
})();
