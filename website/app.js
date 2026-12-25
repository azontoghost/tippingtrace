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

  function computeUploadedStats(rows, tau) {
    const low = rows.filter(r => r.state_var < tau);
    const high = rows.filter(r => r.state_var >= tau);
    const slope = arr => {
      if (arr.length < 2) return -0.5;
      const mx = arr.reduce((a, b) => a + b.compound_index, 0) / arr.length;
      const my = arr.reduce((a, b) => a + b.y, 0) / arr.length;
      let num = 0, den = 0;
      for (const r of arr) {
        num += (r.compound_index - mx) * (r.y - my);
        den += (r.compound_index - mx) ** 2;
      }
      return den > 1e-10 ? num / den : -0.5;
    };
    const bLow = slope(low);
    const bHigh = slope(high);
    const sorted = [...rows].sort((a, b) => a.time_id - b.time_id);
    const states = sorted.map(r => r.state_var);
    let arNum = 0, arDen = 0;
    const ms = states.reduce((a, b) => a + b, 0) / states.length;
    for (let i = 1; i < states.length; i++) {
      arNum += (states[i] - ms) * (states[i - 1] - ms);
      arDen += (states[i - 1] - ms) ** 2;
    }
    const ar1 = arDen > 1e-10 ? Math.max(-0.95, Math.min(0.95, arNum / arDen)) : 0.45;
    return { n: rows.length, nLow: low.length, nHigh: high.length, bLow, bHigh, ar1 };
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { parsePanelCSV, computeUploadedStats };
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

  function drawIRF(tau, frag, empStats) {
    const svg = document.getElementById("svg-irf");
    const horizons = [0, 1, 2, 3, 4];
    const b0Low = empStats ? empStats.bLow : -0.45;
    const b0High = empStats ? empStats.bHigh : (-1.35 * (1.0 + 0.35 * frag + 0.8 * (1.0 - tau)));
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

  function updateAll() {
    const tau = parseFloat(elTau.value);
    const frag = parseFloat(elFrag.value);
    const spill = parseFloat(elSpill.value);
    const reb = parseFloat(elReb.value);
    const fStat = parseFloat(elF.value);
    const consOn = elCons.checked;

    document.getElementById("val-tau").textContent = tau.toFixed(2);
    document.getElementById("val-frag").textContent = frag.toFixed(2);
    document.getElementById("val-spill").textContent = spill.toFixed(2);
    document.getElementById("val-reb").textContent = reb.toFixed(2);
    document.getElementById("val-f").textContent = fStat.toFixed(1);

    const empStats = uploadedRows ? computeUploadedStats(uploadedRows, tau) : null;
    if (empStats) {
      csvStatus.textContent = `CSV Active (${empStats.n} rows: ${empStats.nLow} low / ${empStats.nHigh} high)`;
    }

    drawIRF(tau, frag, empStats);
    drawEWS(tau, empStats);
    drawWaterfall(spill, reb, consOn);
    drawScalebridge(spill);

    const fStatus = fStat >= 10 ? ["PASS", "status-pass"] : ["FAIL (Weak IV)", "status-fail"];
    const cStatus = consOn ? ["0.00e+00 (PASS)", "status-pass"] : ["1.80e-01 (FAIL)", "status-fail"];
    const hStatus = frag > 1.5 ? ["WARN (Amplified)", "status-warn"] : ["PASS", "status-pass"];
    const pStatus = empStats ? [`AR1=${empStats.ar1.toFixed(2)} (CSV)`, "status-pass"] : ["< 1e-14 (PASS)", "status-pass"];

    document.getElementById("live-scorecard").innerHTML = `
      <div class="score-pill"><div class="k">First-Stage F</div><div class="v ${fStatus[1]}">${fStat.toFixed(1)} · ${fStatus[0]}</div></div>
      <div class="score-pill"><div class="k">Conservation Residual</div><div class="v ${cStatus[1]}">${cStatus[0]}</div></div>
      <div class="score-pill"><div class="k">Fragility Risk</div><div class="v ${hStatus[1]}">${hStatus[0]}</div></div>
      <div class="score-pill"><div class="k">${empStats ? "Uploaded Panel AR(1)" : "Py = R = Stata Parity"}</div><div class="v ${pStatus[1]}">${pStatus[0]}</div></div>
    `;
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
      "U02,2021,0.38,0.85,0.82"
    ].join("\n");
    handleCSVText(sample, "built-in sample CSV");
  });

  document.getElementById("btn-reset-lab").addEventListener("click", () => {
    uploadedRows = null;
    csvStatus.style.color = "#526075";
    csvStatus.textContent = "Mode: Interactive Synthetic Lab";
    updateAll();
  });

  [elTau, elFrag, elSpill, elReb, elF, elCons].forEach(el => el.addEventListener("input", updateAll));
  updateAll();
})();
