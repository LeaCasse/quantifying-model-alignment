(() => {
  "use strict";

  const DATA = window.QMAUDIT_DASHBOARD_DATA;
  if (!DATA) {
    document.body.innerHTML = "<p>Dashboard data are missing.</p>";
    return;
  }

  const SVG_NS = "http://www.w3.org/2000/svg";
  const claimsById = new Map(DATA.claims.map((claim) => [claim.id, claim]));
  const state = {
    view: "overview",
    claimId: (DATA.claims.find((claim) => claim.id === "grover:asymmetric_oracle_build") || DATA.claims[0]).id,
    candidateId: null,
    filter: { family: "all", proof: "all", scope: "all", direction: "all", query: "" },
    coalitionSelections: new Map(),
  };

  const $ = (selector, root = document) => root.querySelector(selector);
  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const svgEl = (tag, attrs = {}) => {
    const node = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, String(value)));
    return node;
  };
  const clear = (node) => { while (node.firstChild) node.removeChild(node.firstChild); };

  function formatNumber(value, digits = 4) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
    const number = Number(value);
    if (number === 0) return "0";
    const absolute = Math.abs(number);
    if (absolute >= 1e4 || absolute < 1e-3) return number.toExponential(2);
    return new Intl.NumberFormat("en-US", { maximumSignificantDigits: digits }).format(number);
  }

  function labelize(value) {
    if (value === null || value === undefined) return "—";
    return String(value).replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
  }

  function proofValue(proof) {
    if (proof.p !== null) return proof.p;
    if (proof.U !== null) return proof.U;
    if (proof.L !== null) return proof.L;
    return null;
  }

  function evidenceClass(tau) {
    if (tau === "exact") return "ok";
    if (tau === "upper_bound" || tau === "lower_bound") return "warn";
    if (tau === "undefined" || tau === "indeterminate") return "neutral";
    return "danger";
  }

  function directionFor(claim) {
    const status = claim.status.certification_direction;
    if (status.includes("classical")) return "classical";
    if (status.includes("quantum")) return "quantum";
    return "inconclusive";
  }

  function badge(text, className = "neutral") {
    return el("span", `badge ${className}`, text);
  }

  function metric(label, value) {
    const node = el("div", "metric");
    node.append(el("span", "", label), el("strong", "", value));
    return node;
  }

  function setHash() {
    const params = new URLSearchParams();
    params.set("view", state.view);
    if (state.view === "inspector") {
      params.set("claim", state.claimId);
      if (state.candidateId) params.set("candidate", state.candidateId);
    }
    history.replaceState(null, "", `#${params.toString()}`);
  }

  function loadHash() {
    const params = new URLSearchParams(location.hash.replace(/^#/, ""));
    const view = params.get("view");
    if (["overview", "inspector", "dimensions"].includes(view)) state.view = view;
    const claim = params.get("claim");
    if (claim && claimsById.has(claim)) state.claimId = claim;
    state.candidateId = params.get("candidate");
  }

  function renderReleaseBadge() {
    const target = $("#release-badge");
    clear(target);
    target.append(
      el("strong", "", DATA.release.release_id),
      el("span", "", `${DATA.release.claim_count} claims · ${DATA.release.candidate_certificate_count} candidate certificates`),
      el("span", "", `Summary ${DATA.release.scientific_summary_hash.slice(0, 12)}…`),
    );
  }

  function renderNavigation() {
    document.querySelectorAll("[data-view]").forEach((button) => {
      const active = button.dataset.view === state.view;
      button.setAttribute("aria-current", active ? "page" : "false");
      button.onclick = () => {
        state.view = button.dataset.view;
        render();
      };
    });
  }

  function showView() {
    for (const name of ["overview", "inspector", "dimensions"]) {
      $(`#${name}-view`).hidden = name !== state.view;
    }
  }

  function filteredClaims() {
    const query = state.filter.query.trim().toLowerCase();
    return DATA.claims.filter((claim) => {
      if (state.filter.family !== "all" && claim.family !== state.filter.family) return false;
      if (state.filter.proof !== "all" && claim.proof.global.tau !== state.filter.proof) return false;
      if (state.filter.scope !== "all" && claim.scope !== state.filter.scope) return false;
      if (state.filter.direction !== "all" && directionFor(claim) !== state.filter.direction) return false;
      if (query && !`${claim.label} ${claim.question} ${claim.task}`.toLowerCase().includes(query)) return false;
      return true;
    });
  }

  function controlSelect(label, values, current, onChange) {
    const wrapper = el("div", "control");
    const id = `control-${Math.random().toString(36).slice(2)}`;
    const labelNode = el("label", "", label);
    labelNode.htmlFor = id;
    const select = el("select");
    select.id = id;
    values.forEach(([value, text]) => {
      const option = el("option", "", text);
      option.value = value;
      option.selected = value === current;
      select.append(option);
    });
    select.onchange = () => onChange(select.value);
    wrapper.append(labelNode, select);
    return wrapper;
  }

  function renderOverview() {
    const root = $("#overview-view");
    clear(root);

    const controls = el("section", "panel");
    const title = el("div", "panel-title");
    title.append(el("h2", "", "Claim landscape"), badge("Browser is presentation-only", "neutral"));
    const controlRow = el("div", "controls");
    controlRow.append(
      controlSelect("Family", [["all", "All families"], ...DATA.families.map((item) => [item.label, item.label])], state.filter.family, (value) => { state.filter.family = value; renderOverview(); }),
      controlSelect("Evidence", [["all", "All evidence"], ["exact", "Exact"], ["upper_bound", "Upper bound"], ["lower_bound", "Lower bound"], ["stylized_estimate", "Stylized"], ["empirical_estimate", "Empirical"], ["undefined", "Undefined"], ["indeterminate", "Indeterminate"]], state.filter.proof, (value) => { state.filter.proof = value; renderOverview(); }),
      controlSelect("Classical scope", [["all", "All scopes"], ["complete_under_declared_model", "Complete in declared model"], ["declared_subset", "Declared subset"], ["empty", "Registry empty"]], state.filter.scope, (value) => { state.filter.scope = value; renderOverview(); }),
      controlSelect("Direction", [["all", "All directions"], ["quantum", "Quantum certified"], ["classical", "Classical certified"], ["inconclusive", "Inconclusive / scenario"]], state.filter.direction, (value) => { state.filter.direction = value; renderOverview(); }),
    );
    const searchWrap = el("div", "control");
    const searchLabel = el("label", "", "Search");
    searchLabel.htmlFor = "claim-search";
    const search = el("input");
    search.id = "claim-search";
    search.type = "search";
    search.value = state.filter.query;
    search.placeholder = "Claim, task, question";
    search.oninput = () => { state.filter.query = search.value; renderOverview(); };
    searchWrap.append(searchLabel, search);
    controlRow.append(searchWrap);
    controls.append(title, controlRow);

    const claims = filteredClaims();
    const metrics = el("div", "metric-grid");
    metrics.append(
      metric("Visible claims", String(claims.length)),
      metric("Admitted candidates", String(claims.reduce((sum, claim) => sum + claim.candidates.filter((candidate) => candidate.admitted).length, 0))),
      metric("QRAM-blocked", String(claims.filter((claim) => claim.resources.idealized_qram).length)),
      metric("Computed sensitivity", String(claims.filter((claim) => claim.sensitivity.status === "computed").length)),
    );

    const landscape = el("section", "panel");
    const landscapeTitle = el("div", "panel-title");
    landscapeTitle.append(el("h2", "", "Native and aligned ratios"), badge("Threshold Cc/Cq = 1", "neutral"));
    const chart = el("div", "chart");
    chart.setAttribute("aria-label", "Log-scale comparison of native and aligned ratios by claim");
    renderOverviewChart(chart, claims);
    landscape.append(landscapeTitle, chart);

    const listPanel = el("section", "panel");
    listPanel.append(el("h2", "", "Open a claim"));
    const list = el("div", "claim-list");
    claims.forEach((claim) => {
      const row = el("button", "claim-row");
      row.type = "button";
      const head = el("div", "claim-row-head");
      head.append(el("strong", "", claim.label), badge(labelize(claim.proof.global.tau), evidenceClass(claim.proof.global.tau)));
      row.append(head, el("small", "", `${claim.family} · ${labelize(claim.scope)} · ${labelize(claim.status.finite_status)}`));
      row.onclick = () => { state.claimId = claim.id; state.candidateId = null; state.view = "inspector"; render(); };
      list.append(row);
    });
    if (!claims.length) list.append(el("p", "callout warning", "No claims match the current filters."));
    listPanel.append(list);

    root.append(controls, metrics, landscape, listPanel);
  }

  function renderOverviewChart(container, claims) {
    clear(container);
    if (!claims.length) return;
    const numeric = [];
    claims.forEach((claim) => {
      [claim.representative.native_ratio, proofValue(claim.proof.global)].forEach((value) => {
        if (value && value > 0) numeric.push(Math.log10(value));
      });
    });
    const min = Math.min(-1, ...numeric) - 0.25;
    const max = Math.max(1, ...numeric) + 0.25;
    const left = 210, right = 34, top = 30, rowHeight = 34;
    const width = 1100, height = top + claims.length * rowHeight + 42;
    const x = (value) => left + ((value - min) / (max - min)) * (width - left - right);
    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
    const title = svgEl("title");
    title.textContent = "Native and aligned claim ratios on a logarithmic scale";
    svg.append(title);
    for (let tick = Math.ceil(min); tick <= Math.floor(max); tick += 1) {
      const xpos = x(tick);
      svg.append(svgEl("line", { x1: xpos, x2: xpos, y1: top - 12, y2: height - 28, stroke: tick === 0 ? "#172033" : "#d7dee9", "stroke-width": tick === 0 ? 1.6 : 1 }));
      const text = svgEl("text", { x: xpos, y: height - 8, "text-anchor": "middle", fill: "#667085", "font-size": 12 });
      text.textContent = `10^${tick}`;
      svg.append(text);
    }
    claims.forEach((claim, index) => {
      const y = top + index * rowHeight + 12;
      const group = svgEl("g", { tabindex: 0, role: "button", "aria-label": `Open ${claim.label}` });
      const label = svgEl("text", { x: left - 12, y: y + 4, "text-anchor": "end", fill: "#172033", "font-size": 12 });
      label.textContent = claim.label;
      group.append(label);
      const native = claim.representative.native_ratio;
      if (native && native > 0) group.append(svgEl("rect", { x: x(Math.log10(native)) - 4, y: y - 4, width: 8, height: 8, rx: 1, fill: "#8b96a7" }));
      const aligned = proofValue(claim.proof.global);
      if (aligned && aligned > 0) {
        const xpos = x(Math.log10(aligned));
        if (claim.proof.global.tau === "upper_bound") {
          group.append(svgEl("line", { x1: x(min), x2: xpos, y1: y, y2: y, stroke: "#315c9b", "stroke-width": 2 }));
          group.append(svgEl("path", { d: `M ${xpos} ${y - 6} L ${xpos + 9} ${y} L ${xpos} ${y + 6} Z`, fill: "#315c9b" }));
        } else if (claim.proof.global.tau === "lower_bound") {
          group.append(svgEl("line", { x1: xpos, x2: x(max), y1: y, y2: y, stroke: "#315c9b", "stroke-width": 2 }));
          group.append(svgEl("path", { d: `M ${xpos} ${y - 6} L ${xpos - 9} ${y} L ${xpos} ${y + 6} Z`, fill: "#315c9b" }));
        } else {
          group.append(svgEl("circle", { cx: xpos, cy: y, r: 5.5, fill: claim.proof.global.tau === "exact" ? "#315c9b" : "#b46637", stroke: "white", "stroke-width": 1.5 }));
        }
      } else {
        const text = svgEl("text", { x: x(0), y: y + 4, fill: "#667085", "font-size": 11, "text-anchor": "middle" });
        text.textContent = claim.proof.global.tau;
        group.append(text);
      }
      group.onclick = () => { state.claimId = claim.id; state.candidateId = null; state.view = "inspector"; render(); };
      group.onkeydown = (event) => { if (event.key === "Enter" || event.key === " ") group.onclick(); };
      svg.append(group);
    });
    container.append(svg);
    const legend = el("div", "legend");
    legend.append(
      legendItem("native", "Native"),
      legendItem("aligned", "Aligned evidence"),
      el("span", "legend-item", "Bounds extend in the certified direction"),
    );
    container.append(legend);
  }

  function legendItem(className, text) {
    const item = el("span", "legend-item");
    item.append(el("span", `legend-swatch ${className}`), document.createTextNode(text));
    return item;
  }

  function renderInspector() {
    const root = $("#inspector-view");
    clear(root);
    const claim = claimsById.get(state.claimId) || DATA.claims[0];
    state.claimId = claim.id;
    if (!claim.candidates.some((candidate) => candidate.id === state.candidateId)) {
      state.candidateId = (claim.candidates.find((candidate) => candidate.admitted) || claim.candidates[0] || {}).id || null;
    }

    const selectorPanel = el("section", "panel");
    const row = el("div", "controls");
    row.append(controlSelect("Claim", DATA.claims.map((item) => [item.id, item.label]), claim.id, (value) => { state.claimId = value; state.candidateId = null; render(); }));
    selectorPanel.append(row);

    const header = el("section", "panel");
    const heading = el("div", "panel-title");
    const headingText = el("div");
    headingText.append(el("p", "eyebrow", claim.family), el("h2", "", claim.label));
    heading.append(headingText, badge(labelize(claim.status.claim_status), evidenceClass(claim.proof.global.tau)));
    header.append(heading, el("p", "", claim.question));
    const headerMetrics = el("div", "metric-grid");
    headerMetrics.append(
      metric("Task", labelize(claim.task)),
      metric("Classical scope", labelize(claim.scope)),
      metric("Finite status", labelize(claim.status.finite_status)),
      metric("Asymptotic status", labelize(claim.status.asymptotic_status)),
    );
    header.append(headerMetrics);
    if (claim.conclusions.length) {
      const conclusions = el("div", "conclusion-block");
      conclusions.append(el("h3", "", "Validated conclusions"));
      const list = el("ul", "conclusion-list");
      claim.conclusions.forEach((item) => list.append(el("li", "", item)));
      conclusions.append(list);
      header.append(conclusions);
    }

    const topGrid = el("div", "grid-2");
    const curvePanel = el("section", "panel");
    curvePanel.append(el("h2", "", "Ratio across the declared domain"));
    const curve = el("div", "chart");
    renderCurveChart(curve, claim);
    curvePanel.append(curve);
    const evidencePanel = el("section", "panel");
    evidencePanel.append(el("h2", "", "Evidence and scope"), renderEvidence(claim), renderResourceSummary(claim));
    topGrid.append(curvePanel, evidencePanel);

    const candidatePanel = el("section", "panel");
    candidatePanel.append(el("h2", "", "Candidate admissibility"));
    candidatePanel.append(renderCandidates(claim));

    const diagnosticGrid = el("div", "grid-2");
    const waterfallPanel = el("section", "panel");
    waterfallPanel.append(el("h2", "", "Native → aligned"));
    const waterfall = el("div", "chart");
    renderWaterfall(waterfall, claim);
    waterfallPanel.append(waterfall);
    const coalitionPanel = el("section", "panel");
    coalitionPanel.append(el("h2", "", "Executable coalition replay"));
    coalitionPanel.append(renderCoalitionExplorer(claim));
    diagnosticGrid.append(waterfallPanel, coalitionPanel);

    root.append(selectorPanel, header, topGrid, candidatePanel, diagnosticGrid);
  }

  function renderCurveChart(container, claim) {
    clear(container);
    const xs = claim.series.problem_sizes;
    const native = claim.series.native_ratio;
    const aligned = claim.series.aligned_ratio;
    if (!xs.length || (!native.some((value) => value !== null) && !aligned.some((value) => value !== null))) {
      container.append(el("p", "callout warning", "No numeric series is defined for this qualitative or indeterminate claim."));
      return;
    }
    const points = [];
    for (let index = 0; index < xs.length; index += 1) {
      if (xs[index] > 0) {
        if (native[index] && native[index] > 0) points.push([xs[index], native[index]]);
        if (aligned[index] && aligned[index] > 0) points.push([xs[index], aligned[index]]);
      }
    }
    if (!points.length) return;
    const minX = Math.log10(Math.min(...points.map((point) => point[0])));
    const maxX = Math.log10(Math.max(...points.map((point) => point[0])));
    const minY = Math.min(-8, Math.log10(Math.min(...points.map((point) => point[1])))) - .2;
    const maxY = Math.max(4, Math.log10(Math.max(...points.map((point) => point[1])))) + .2;
    const width = 850, height = 330, left = 62, right = 20, top = 18, bottom = 50;
    const x = (value) => left + ((Math.log10(value) - minX) / Math.max(maxX - minX, .001)) * (width - left - right);
    const y = (value) => top + ((maxY - Math.log10(value)) / (maxY - minY)) * (height - top - bottom);
    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
    const title = svgEl("title");
    title.textContent = `${claim.label} ratio curves`;
    svg.append(title);
    for (let tick = Math.ceil(minY); tick <= Math.floor(maxY); tick += 2) {
      const ypos = y(10 ** tick);
      svg.append(svgEl("line", { x1: left, x2: width - right, y1: ypos, y2: ypos, stroke: tick === 0 ? "#172033" : "#e1e6ee", "stroke-width": tick === 0 ? 1.5 : 1 }));
      const text = svgEl("text", { x: left - 8, y: ypos + 4, "text-anchor": "end", fill: "#667085", "font-size": 11 });
      text.textContent = `10^${tick}`;
      svg.append(text);
    }
    function line(values, color, dash = "") {
      let path = "";
      values.forEach((value, index) => {
        if (value && value > 0 && xs[index] > 0) path += `${path ? " L" : "M"} ${x(xs[index])} ${y(value)}`;
      });
      if (path) svg.append(svgEl("path", { d: path, fill: "none", stroke: color, "stroke-width": 2.4, "stroke-dasharray": dash }));
    }
    line(native, "#8b96a7", "6 4");
    line(aligned, "#315c9b");
    const xLabel = svgEl("text", { x: (left + width - right) / 2, y: height - 8, "text-anchor": "middle", fill: "#667085", "font-size": 11 });
    xLabel.textContent = "Problem size / precision parameter (log scale)";
    svg.append(xLabel);
    container.append(svg);
    const legend = el("div", "legend");
    legend.append(legendItem("native", "Native ratio"), legendItem("aligned", "Aligned ratio"));
    container.append(legend);
    if (xs.length > 1) {
      const sliderWrap = el("div", "control");
      const label = el("label", "", "Inspect a sampled point");
      const slider = el("input");
      slider.type = "range";
      slider.min = "0";
      slider.max = String(xs.length - 1);
      slider.value = String(Math.max(0, xs.findIndex((value) => value >= (claim.representative.problem_size || xs[xs.length - 1]))));
      const readout = el("strong", "", "");
      readout.setAttribute("aria-live", "polite");
      const update = () => {
        const index = Number(slider.value);
        readout.textContent = `x=${formatNumber(xs[index])} · native=${formatNumber(native[index])} · aligned=${formatNumber(aligned[index])}`;
      };
      slider.oninput = update;
      update();
      sliderWrap.append(label, slider, readout);
      container.append(sliderWrap);
    }
  }

  function renderEvidence(claim) {
    const wrapper = el("div", "evidence-stack");
    wrapper.append(evidenceCard("Global claim", claim.proof.global), evidenceCard("Finite declared set", claim.proof.finite));
    return wrapper;
  }

  function evidenceCard(title, proof) {
    const card = el("div", "evidence-card");
    const head = el("div", "panel-title");
    head.append(el("h3", "", title), badge(labelize(proof.tau), evidenceClass(proof.tau)));
    const list = el("dl", "definition-list");
    [["LΠ", formatNumber(proof.L)], ["UΠ", formatNumber(proof.U)], ["p", formatNumber(proof.p)], ["Level", labelize(proof.level)], ["Relation", labelize(proof.relation)]].forEach(([term, value]) => list.append(el("dt", "", term), el("dd", "", value)));
    card.append(head, list);
    return card;
  }

  function renderResourceSummary(claim) {
    const resources = claim.resources;
    const section = el("div");
    section.append(el("h3", "", "Resource ceiling"));
    const list = el("dl", "definition-list");
    const rows = [
      ["Quantum technology", labelize(resources.quantum.technology)],
      ["Accounting scope", labelize(resources.quantum.scope)],
      ["Certification ceiling", labelize(resources.quantum.ceiling)],
      ["End-to-end allowed", resources.end_to_end_allowed ? "Yes" : "No"],
      ["Hardware scalar certified", resources.hardware_scalar_certified ? "Yes" : "No"],
    ];
    rows.forEach(([term, value]) => list.append(el("dt", "", term), el("dd", "", value)));
    section.append(list);
    if (resources.idealized_qram) section.append(el("p", "callout warning", "Idealized QRAM is present: query-level accounting cannot certify an end-to-end hardware result."));
    if (!resources.hardware_scalar_certified) section.append(el("p", "chart-note", resources.hardware_scalar_reason));
    return section;
  }

  function renderCandidates(claim) {
    const layout = el("div", "candidate-layout");
    const list = el("div", "claim-list");
    claim.candidates.forEach((candidate) => {
      const row = el("button", `candidate-row ${candidate.id === state.candidateId ? "active" : ""}`);
      row.type = "button";
      const head = el("div", "candidate-row-head");
      head.append(el("strong", "", candidate.label), badge(labelize(candidate.decision), candidate.admitted ? "ok" : "danger"));
      row.append(head, el("small", "", `${labelize(candidate.model.access)} · ${labelize(candidate.model.output)} · ${labelize(candidate.pairwise_evidence)}`));
      row.onclick = () => { state.candidateId = candidate.id; renderInspector(); setHash(); };
      list.append(row);
    });
    const details = el("div");
    const candidate = claim.candidates.find((item) => item.id === state.candidateId) || claim.candidates[0];
    if (candidate) renderCandidateDetails(details, candidate);
    else details.append(el("p", "callout warning", "No baseline candidates are registered for this claim."));
    layout.append(list, details);
    return layout;
  }

  function renderCandidateDetails(container, candidate) {
    const head = el("div", "panel-title");
    head.append(el("h3", "", candidate.label), badge(labelize(candidate.decision), candidate.admitted ? "ok" : "danger"));
    container.append(head);
    const metrics = el("div", "metric-grid");
    metrics.append(metric("Pairwise ratio", formatNumber(candidate.pairwise_ratio)), metric("Evidence", labelize(candidate.pairwise_evidence)), metric("Scope", labelize(candidate.classical_set_scope)));
    container.append(metrics);

    const model = el("div", "model-grid");
    model.append(modelCard("Candidate contract", candidate.model));
    if (candidate.alignment) {
      model.append(modelCard("Quantum source", candidate.alignment.quantum_source), modelCard("Aligned classical", candidate.alignment.classical_aligned));
    }
    container.append(model);

    if (candidate.reasons.length) {
      const reasons = el("div");
      reasons.append(el("h3", "", "Decision reasons"));
      const list = el("ul", "code-list");
      candidate.reasons.forEach((reason) => {
        const item = el("li");
        item.append(badge(reason.code || "REASON", reason.code === "ADMITTED_AFTER_EXECUTED_CONVERSIONS" ? "ok" : "danger"), document.createTextNode(` ${reason.message || ""}`));
        list.append(item);
      });
      reasons.append(list);
      container.append(reasons);
    }
    if (candidate.missing_cost_models.length) container.append(el("p", "callout danger", `Missing cost models: ${candidate.missing_cost_models.join(", ")}`));
    if (candidate.domain_failures.length) container.append(el("p", "callout danger", `${candidate.domain_failures.length} conversion domain failure(s).`));

    if (candidate.alignment) {
      container.append(el("h3", "", "Executed alignment"));
      const lanes = el("div", "path-lanes");
      lanes.append(renderPathLane("Quantum", candidate.alignment.trace.filter((step) => step.side === "quantum")), renderPathLane("Classical", candidate.alignment.trace.filter((step) => step.side === "classical")));
      container.append(lanes);
      const detail = el("div");
      detail.id = "conversion-detail";
      detail.append(el("p", "chart-note", "Select a conversion to inspect its domain, evidence, and cost transformation."));
      container.append(detail);
    }
  }

  function modelCard(title, model) {
    const card = el("div", "model-card");
    card.append(el("strong", "", title));
    const list = el("dl", "definition-list");
    [["Input", labelize(model.input)], ["Oracle", labelize(model.oracle)], ["Output", labelize(model.output)], ["Access", labelize(model.access)], ["Cost", model.cost_model]].forEach(([term, value]) => list.append(el("dt", "", term), el("dd", "", value)));
    card.append(list);
    return card;
  }

  function renderPathLane(label, steps) {
    const lane = el("div", "path-lane");
    lane.append(el("div", "path-lane-label", label));
    const stepWrap = el("div", "path-steps");
    if (!steps.length) stepWrap.append(el("span", "chart-note", "No conversion on this side."));
    steps.forEach((step) => {
      const node = el("div", "path-step");
      node.append(el("span", "dimension", `${step.dimension} · ${labelize(step.conversion_evidence)}`));
      const button = el("button", "", step.label);
      button.type = "button";
      button.onclick = () => renderConversionDetail(step);
      node.append(button, el("small", "", `${formatNumber(step.cost_before)} → ${formatNumber(step.cost_after)}`));
      stepWrap.append(node);
    });
    lane.append(stepWrap);
    return lane;
  }

  function renderConversionDetail(step) {
    const target = $("#conversion-detail");
    if (!target) return;
    clear(target);
    const title = el("div", "panel-title");
    title.append(el("h3", "", step.label), badge(step.domain_valid ? "Domain valid" : "Domain failed", step.domain_valid ? "ok" : "danger"));
    const list = el("dl", "definition-list");
    [["Conversion", step.conversion_id], ["Cost transform", step.cost_transform], ["Error transform", step.error_transform], ["Cost", `${formatNumber(step.cost_before)} → ${formatNumber(step.cost_after)}`], ["Evidence", labelize(step.conversion_evidence)], ["Changed fields", step.changed_fields.join(", ") || "—"], ["Execution hash", step.execution_hash]].forEach(([term, value]) => list.append(el("dt", "", term), el("dd", "", value)));
    target.append(title, list, el("p", "chart-note", step.domain_message));
    if (step.assumptions.length) {
      const details = el("details");
      details.append(el("summary", "", "Assumptions and citations"));
      const ul = el("ul", "code-list");
      step.assumptions.forEach((item) => ul.append(el("li", "", item)));
      details.append(ul, el("p", "chart-note", `Citations: ${step.citations.join(", ") || "—"}`));
      target.append(details);
    }
  }

  function renderWaterfall(container, claim) {
    clear(container);
    const native = claim.representative.native_ratio;
    const factors = claim.sensitivity.factors.filter((factor) => factor.rho_canonical !== null);
    if (!native || native <= 0 || !factors.length) {
      container.append(el("p", "callout warning", "No numeric canonical path is defined for this claim."));
      return;
    }
    let current = Math.log(native);
    const points = [{ label: "Native", value: current, rho: null }];
    factors.forEach((factor) => {
      current -= factor.rho_canonical;
      points.push({ label: factor.label, value: current, rho: factor.rho_canonical, side: factor.side });
    });
    const values = points.map((point) => point.value);
    const min = Math.min(0, ...values) - .4;
    const max = Math.max(0, ...values) + .4;
    const width = 850, height = 330, left = 50, right = 20, top = 24, bottom = 100;
    const x = (index) => left + index * ((width - left - right) / Math.max(points.length - 1, 1));
    const y = (value) => top + ((max - value) / (max - min)) * (height - top - bottom);
    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
    const title = svgEl("title");
    title.textContent = `${claim.label} native-to-aligned log-ratio path`;
    svg.append(title);
    const threshold = y(0);
    svg.append(svgEl("line", { x1: left, x2: width - right, y1: threshold, y2: threshold, stroke: "#172033", "stroke-width": 1.4, "stroke-dasharray": "4 3" }));
    for (let index = 0; index < points.length; index += 1) {
      const point = points[index];
      const xpos = x(index), ypos = y(point.value);
      if (index > 0) {
        const previous = points[index - 1];
        svg.append(svgEl("line", { x1: x(index - 1), x2: xpos, y1: y(previous.value), y2: ypos, stroke: point.rho > 0 ? "#b46637" : point.rho < 0 ? "#2e7d63" : "#8b96a7", "stroke-width": 3 }));
      }
      svg.append(svgEl("circle", { cx: xpos, cy: ypos, r: 5.5, fill: index === 0 ? "#8b96a7" : "#315c9b", stroke: "white", "stroke-width": 1.5 }));
      const ratio = Math.exp(point.value);
      const valueText = svgEl("text", { x: xpos, y: ypos - 10, "text-anchor": "middle", fill: "#172033", "font-size": 11 });
      valueText.textContent = formatNumber(ratio);
      svg.append(valueText);
      const label = svgEl("text", { x: xpos, y: height - 74, "text-anchor": "end", fill: "#667085", "font-size": 10, transform: `rotate(-42 ${xpos} ${height - 74})` });
      label.textContent = point.label;
      svg.append(label);
    }
    container.append(svg, el("p", "chart-note", "Positive ρ lowers Cc/Cq and weakens the quantum direction; negative ρ strengthens it."));
  }

  function renderCoalitionExplorer(claim) {
    const wrapper = el("div");
    if (claim.sensitivity.status !== "computed") {
      wrapper.append(el("p", "callout warning", "Conditional sensitivity is not computed for this claim."));
      return wrapper;
    }
    wrapper.append(el("p", "callout", "Cost diagnostic only. A coalition replay is not a separately validated scientific claim."));
    const factors = claim.sensitivity.factors;
    if (!state.coalitionSelections.has(claim.id)) state.coalitionSelections.set(claim.id, new Set(factors.map((factor) => factor.id)));
    const selected = state.coalitionSelections.get(claim.id);
    const buttons = el("div", "button-row");
    const nativeButton = el("button", "secondary-button", "Native");
    nativeButton.type = "button";
    nativeButton.onclick = () => { selected.clear(); refresh(); };
    const alignedButton = el("button", "secondary-button", "All repairs");
    alignedButton.type = "button";
    alignedButton.onclick = () => { selected.clear(); factors.forEach((factor) => selected.add(factor.id)); refresh(); };
    buttons.append(nativeButton, alignedButton);
    wrapper.append(buttons);
    const list = el("div", "factor-list");
    const result = el("div");
    result.setAttribute("aria-live", "polite");
    const refresh = () => {
      clear(list);
      factors.forEach((factor) => {
        const label = el("label", "factor-toggle");
        const input = el("input");
        input.type = "checkbox";
        input.checked = selected.has(factor.id);
        input.onchange = () => { if (input.checked) selected.add(factor.id); else selected.delete(factor.id); refresh(); };
        const text = el("span");
        text.append(el("strong", "", factor.label), el("small", "", `${factor.side} · ${factor.dimension} · ρ=${formatNumber(factor.rho_canonical)}`));
        label.append(input, text, badge(factor.spread && factor.spread > 1e-10 ? `OS ${formatNumber(factor.spread)}` : "order-stable", factor.spread && factor.spread > 1e-10 ? "warn" : "neutral"));
        list.append(label);
      });
      renderCoalitionResult(result, claim, selected);
    };
    wrapper.append(list, result);
    refresh();
    return wrapper;
  }

  function renderCoalitionResult(container, claim, selected) {
    clear(container);
    const ids = [...selected].sort();
    const coalition = claim.sensitivity.coalitions.find((item) => item.factor_ids.length === ids.length && [...item.factor_ids].sort().every((value, index) => value === ids[index]));
    if (!coalition) {
      container.append(el("p", "callout danger", "This selection is not present in the validated coalition set."));
      return;
    }
    const head = el("div", "panel-title");
    head.append(el("h3", "", ids.length ? `${ids.length} active factor${ids.length === 1 ? "" : "s"}` : "Native model"), badge(coalition.valid ? "Executable" : "Invalid", coalition.valid ? "ok" : "danger"));
    container.append(head);
    if (!coalition.valid) {
      container.append(el("p", "callout danger", coalition.failure_reason || "A conversion prerequisite is not satisfied."));
      return;
    }
    const metrics = el("div", "metric-grid");
    metrics.append(metric("Cc/Cq", formatNumber(coalition.advantage_ratio)), metric("log(Cq/Cc)", formatNumber(coalition.log_cost_ratio)), metric("Reference point", formatNumber(claim.sensitivity.representative_problem_size)));
    container.append(metrics);
  }

  function renderDimensions() {
    const root = $("#dimensions-view");
    clear(root);
    const panel = el("section", "panel");
    const title = el("div", "panel-title");
    title.append(el("h2", "", "Dimension activity"), badge("Exhaustive audit view", "neutral"));
    panel.append(title, el("p", "", "This view retains inactive and zero-effect dimensions that are intentionally omitted from the compact paper synthesis."));
    const wrap = el("div", "matrix-wrap");
    const table = el("table", "dimension-matrix");
    const thead = el("thead");
    const header = el("tr");
    header.append(el("th", "", "Claim"));
    DATA.dimensions.forEach((dimension) => header.append(el("th", "", labelize(dimension))));
    thead.append(header);
    const tbody = el("tbody");
    DATA.claims.forEach((claim) => {
      const row = el("tr");
      const label = el("td", "label");
      const claimButton = el("button", "matrix-claim-button", claim.label);
      claimButton.type = "button";
      claimButton.onclick = () => { state.claimId = claim.id; state.view = "inspector"; render(); };
      label.append(claimButton);
      row.append(label);
      DATA.dimensions.forEach((dimension) => {
        const item = DATA.dimension_activity.find((entry) => entry.claim_id === claim.id && entry.dimension === dimension);
        const symbols = { active_nonzero: "+", active_zero: "0", inactive: "·", not_computed: "n/a" };
        const cell = el("td", `state-${item.state}`, symbols[item.state]);
        const description = `${claim.label} · ${dimension}: ${item.state.replaceAll("_", " ")}`;
        cell.title = description;
        cell.setAttribute("aria-label", description);
        row.append(cell);
      });
      tbody.append(row);
    });
    table.append(thead, tbody);
    wrap.append(table);
    const legend = el("div", "legend");
    [["active_nonzero", "active, non-zero"], ["active_zero", "active, zero"], ["inactive", "inactive"], ["not_computed", "not computed"]].forEach(([key, text]) => {
      const item = el("span", "legend-item");
      item.append(el("span", `badge state-${key}`, " "), document.createTextNode(text));
      legend.append(item);
    });
    panel.append(wrap, legend);
    root.append(panel);
  }

  function render() {
    showView();
    renderNavigation();
    if (state.view === "overview") renderOverview();
    if (state.view === "inspector") renderInspector();
    if (state.view === "dimensions") renderDimensions();
    setHash();
  }

  loadHash();
  renderReleaseBadge();
  render();
})();
