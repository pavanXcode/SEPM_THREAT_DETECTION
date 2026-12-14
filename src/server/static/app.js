/* Sentinel Range Live Dashboard */

let cy = null;
let ws = null;
let trafficChart = null;
let selectedHost = null;
let currentT = 0;

const hostState = {}; // host -> { risk, isolated, rateLimited, locked, gtStage, nextProbs }
const activeActions = []; // { id, ts, host_or_target, action, reason_alert_id, expires_at, result, guardrail_notes }

function fmtBytes(bytes) {
  if (bytes >= 1_000_000) return `${(bytes / 1_000_000).toFixed(2)} MB`;
  if (bytes >= 1_000) return `${(bytes / 1_000).toFixed(1)} KB`;
  return `${bytes} B`;
}

function riskColor(risk, isolated) {
  if (isolated) return "#64748b";
  if (risk >= 0.8) return "#ef4444";
  if (risk >= 0.6) return "#f97316";
  if (risk >= 0.35) return "#eab308";
  return "#22c55e";
}

function initChart() {
  const ctx = document.getElementById("traffic-chart").getContext("2d");
  trafficChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "Flows / tick",
          data: [],
          borderColor: "#38bdf8",
          backgroundColor: "rgba(56, 189, 248, 0.12)",
          tension: 0.25,
          yAxisID: "y",
        },
        {
          label: "Exfiltrated (KB)",
          data: [],
          borderColor: "#ef4444",
          backgroundColor: "rgba(239, 68, 68, 0.12)",
          tension: 0.25,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      scales: {
        x: { ticks: { color: "#93a4c3", maxTicksLimit: 8 }, grid: { color: "#1e293b" } },
        y: { position: "left", ticks: { color: "#38bdf8" }, grid: { color: "#1e293b" } },
        y1: { position: "right", ticks: { color: "#ef4444" }, grid: { drawOnChartArea: false } },
      },
      plugins: { legend: { labels: { color: "#e6edf7" } } },
    },
  });
}

async function initTopology() {
  const res = await fetch("/topology");
  const topo = await res.json();
  const zones = [...new Set(topo.nodes.map((n) => n.zone))];

  const elements = [];
  for (const z of zones) {
    elements.push({ data: { id: `zone:${z}`, label: z.replace("_", " ").toUpperCase(), isZone: true } });
  }
  for (const n of topo.nodes) {
    hostState[n.id] = { risk: 0, isolated: false, rateLimited: false, locked: false, gtStage: null, nextProbs: {} };
    elements.push({
      data: {
        id: n.id,
        parent: `zone:${n.zone}`,
        label: n.id,
        role: n.role,
        criticality: n.criticality,
      },
    });
  }
  for (const e of topo.edges) {
    elements.push({
      data: { id: `${e.source}->${e.target}`, source: e.source, target: e.target },
    });
  }

  cy = cytoscape({
    container: document.getElementById("cy"),
    elements,
    layout: { name: "cose", animate: false, nodeRepulsion: 4500, idealEdgeLength: 60 },
    style: [
      {
        selector: "node[?isZone]",
        style: {
          "background-color": "#0f172a",
          "background-opacity": 0.45,
          "border-color": "#24304d",
          "border-width": 1,
          label: "data(label)",
          color: "#93a4c3",
          "font-size": 10,
          "text-valign": "top",
          "text-halign": "center",
          padding: "10px",
        },
      },
      {
        selector: "node[!isZone]",
        style: {
          "background-color": "#22c55e",
          label: "data(label)",
          color: "#e6edf7",
          "font-size": 9,
          width: 18,
          height: 18,
          "text-margin-y": -4,
        },
      },
      {
        selector: "node.isolated",
        style: {
          "background-color": "#64748b",
          "border-color": "#f8fafc",
          "border-width": 2,
          "border-style": "dashed",
        },
      },
      {
        selector: "edge",
        style: {
          width: 1,
          "line-color": "#1e293b",
          "target-arrow-color": "#1e293b",
          "target-arrow-shape": "triangle",
          "curve-style": "bezier",
          opacity: 0.45,
        },
      },
      {
        selector: "edge.active-flow",
        style: {
          width: 2.2,
          "line-color": "#38bdf8",
          "target-arrow-color": "#38bdf8",
          opacity: 0.95,
        },
      },
      {
        selector: "edge.blocked-edge",
        style: {
          "line-style": "dashed",
          "line-color": "#ef4444",
          opacity: 0.7,
        },
      },
    ],
  });

  cy.on("tap", "node[!isZone]", (evt) => {
    selectHost(evt.target.id());
  });
}

function updateNodeVisual(host) {
  if (!cy) return;
  const node = cy.getElementById(host);
  if (!node || node.empty()) return;
  const st = hostState[host] || { risk: 0, isolated: false, rateLimited: false };
  node.style("background-color", riskColor(st.risk, st.isolated));
  if (st.isolated) {
    node.addClass("isolated");
  } else {
    node.removeClass("isolated");
  }
  const badge = st.isolated ? " [ISO]" : st.rateLimited ? " 🔒" : "";
  node.data("label", `${host}${badge}`);
}

function selectHost(host) {
  selectedHost = host;
  renderPredictionPanel();
}

function renderPredictionPanel() {
  const hostEl = document.getElementById("pred-host");
  const riskEl = document.getElementById("pred-risk");
  const barsEl = document.getElementById("pred-bars");
  const gtEl = document.getElementById("gt-stage-text");

  if (!selectedHost || !hostState[selectedHost]) {
    hostEl.textContent = "No host selected";
    riskEl.textContent = "Risk: 0.00";
    return;
  }
  const st = hostState[selectedHost];
  hostEl.textContent = selectedHost;
  riskEl.textContent = `Risk: ${st.risk.toFixed(2)}`;
  gtEl.textContent = st.gtStage || "benign / none";

  const entries = Object.entries(st.nextProbs || {}).sort((a, b) => b[1] - a[1]);
  if (entries.length === 0) {
    barsEl.innerHTML = '<div class="card-meta">No stage predictions recorded for this host yet.</div>';
    return;
  }
  barsEl.innerHTML = entries
    .map(
      ([stage, prob]) => `
      <div class="pred-bar-row">
        <div class="pred-bar-label">
          <span>${stage}</span>
          <span>${(prob * 100).toFixed(0)}%</span>
        </div>
        <div class="pred-track">
          <div class="pred-fill" style="width:${Math.min(100, Math.round(prob * 100))}%"></div>
        </div>
      </div>`
    )
    .join("");
}

function prependAlert(al) {
  const feed = document.getElementById("alert-feed");
  const cls = al.risk >= 0.75 ? "risk-high" : al.risk >= 0.5 ? "risk-med" : "risk-low";
  const div = document.createElement("div");
  div.className = `feed-item ${cls}`;
  div.onclick = () => selectHost(al.host);
  const reasons = (al.top_features || []).slice(0, 3).map((r) => `<li>${r}</li>`).join("");
  div.innerHTML = `
    <div class="feed-top">
      <span><strong>${al.host}</strong> · t=${al.ts}s</span>
      <span><span class="badge">${al.attack_type}</span> <span class="badge badge-red">risk ${al.risk.toFixed(2)}</span></span>
    </div>
    <ul class="reason-list">${reasons}</ul>
  `;
  feed.prepend(div);
  while (feed.children.length > 60) {
    feed.removeChild(feed.lastChild);
  }
}

function renderActionTimeline() {
  const list = document.getElementById("response-timeline");
  list.innerHTML = activeActions
    .slice(0, 50)
    .map((act) => {
      const rem = Math.max(0, act.expires_at - currentT);
      const badgeCls = act.result === "applied" ? "badge-green" : "badge-amber";
      const expiryTxt = act.action === "restore" ? "rollback" : rem > 0 ? `expires in ${rem}s` : "expired";
      return `
        <div class="feed-item" onclick="selectHost('${act.host_or_target}')">
          <div class="feed-top">
            <span><strong>${act.action}</strong> → ${act.host_or_target} (t=${act.ts}s)</span>
            <span class="badge ${badgeCls}">${act.result} · ${expiryTxt}</span>
          </div>
          <div class="card-meta">Alert: ${act.reason_alert_id} · ${act.guardrail_notes}</div>
        </div>
      `;
    })
    .join("");
}

function updateMetrics(m) {
  document.getElementById("kpi-ttd").textContent = m.time_to_detect_s != null ? `${m.time_to_detect_s}s` : "—";
  document.getElementById("kpi-ttr").textContent = m.time_to_respond_s != null ? `${m.time_to_respond_s}s` : "—";
  document.getElementById("kpi-exfil").textContent = fmtBytes(m.exfiltrated_bytes || 0);
  document.getElementById("kpi-isolated").textContent = String(m.hosts_isolated || 0);
  document.getElementById("kpi-counts").textContent = `${m.alerts_count || 0} / ${m.actions_count || 0}`;
  document.getElementById("kpi-disruption").textContent = `${(m.business_disruption_min || 0).toFixed(2)} min`;

  if (trafficChart && m.t != null) {
    const labels = trafficChart.data.labels;
    if (labels.length === 0 || labels[labels.length - 1] !== `${m.t}s`) {
      labels.push(`${m.t}s`);
      trafficChart.data.datasets[1].data.push(Math.round((m.exfiltrated_bytes || 0) / 1024));
      if (labels.length > 40) {
        labels.shift();
        trafficChart.data.datasets[0].data.shift();
        trafficChart.data.datasets[1].data.shift();
      }
      trafficChart.update("none");
    }
  }
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => {
    document.getElementById("ws-status").textContent = "connected";
  };
  ws.onclose = () => {
    document.getElementById("ws-status").textContent = "disconnected";
    setTimeout(connectWS, 1500);
  };
  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    currentT = msg.t || currentT;
    document.getElementById("sim-clock").textContent = String(currentT);

    if (msg.type === "run_status") {
      document.getElementById("run-status").textContent = String(msg.data.status || "idle").toUpperCase();
    } else if (msg.type === "flow_summary") {
      if (cy) {
        cy.edges().removeClass("active-flow");
        for (const e of msg.data.active_edges || []) {
          const edgeEl = cy.getElementById(`${e.src}->${e.dst}`);
          if (edgeEl && !edgeEl.empty()) edgeEl.addClass("active-flow");
        }
      }
      if (trafficChart) {
        const ds0 = trafficChart.data.datasets[0].data;
        const labels = trafficChart.data.labels;
        if (labels.length === ds0.length) {
          labels.push(`${msg.t}s`);
          trafficChart.data.datasets[1].data.push(
            trafficChart.data.datasets[1].data[trafficChart.data.datasets[1].data.length - 1] || 0
          );
        }
        ds0[labels.length - 1] = msg.data.flow_count || 0;
        if (labels.length > 40) {
          labels.shift();
          ds0.shift();
          trafficChart.data.datasets[1].data.shift();
        }
        trafficChart.update("none");
      }
    } else if (msg.type === "alert") {
      const al = msg.data;
      if (!hostState[al.host]) hostState[al.host] = { risk: 0, isolated: false, rateLimited: false, gtStage: null, nextProbs: {} };
      hostState[al.host].risk = al.risk;
      hostState[al.host].nextProbs = al.next_stage_probs || {};
      updateNodeVisual(al.host);
      prependAlert(al);
      if (!selectedHost) selectedHost = al.host;
      if (selectedHost === al.host) renderPredictionPanel();
    } else if (msg.type === "action") {
      activeActions.unshift(msg.data);
      renderActionTimeline();
    } else if (msg.type === "state") {
      const snap = msg.data;
      for (const h of Object.keys(hostState)) {
        hostState[h].isolated = Boolean(snap.isolated_hosts && snap.isolated_hosts[h]);
        hostState[h].rateLimited = Boolean(snap.rate_limited_hosts && snap.rate_limited_hosts[h]);
        updateNodeVisual(h);
      }
      if (cy) {
        cy.edges().removeClass("blocked-edge");
        for (const h of Object.keys(snap.isolated_hosts || {})) {
          cy.getElementById(h).connectedEdges().addClass("blocked-edge");
        }
      }
    } else if (msg.type === "ground_truth") {
      const lbl = msg.data;
      if (!hostState[lbl.attacker_host]) hostState[lbl.attacker_host] = { risk: 0, isolated: false, rateLimited: false, gtStage: null, nextProbs: {} };
      hostState[lbl.attacker_host].gtStage = `${lbl.campaign_id}: ${lbl.stage}`;
      if (selectedHost === lbl.attacker_host) renderPredictionPanel();
    } else if (msg.type === "metric") {
      updateMetrics(msg.data);
      renderActionTimeline();
    }
  };
}

function getRunPayload() {
  const campaigns = [...document.querySelectorAll(".camp-cb:checked")].map((c) => c.value);
  return {
    seed: Number(document.getElementById("inp-seed").value) || 7,
    difficulty: document.getElementById("sel-difficulty").value,
    speedup: Number(document.getElementById("rng-speed").value) || 30,
    response_on: document.getElementById("chk-response").checked,
    campaigns: campaigns.length ? campaigns : ["credential_theft"],
    duration_s: 900,
    detector: document.getElementById("sel-detector").value,
  };
}

function resetUI() {
  document.getElementById("alert-feed").innerHTML = "";
  document.getElementById("response-timeline").innerHTML = "";
  activeActions.length = 0;
  selectedHost = null;
  for (const h of Object.keys(hostState)) {
    hostState[h] = { risk: 0, isolated: false, rateLimited: false, locked: false, gtStage: null, nextProbs: {} };
    updateNodeVisual(h);
  }
  if (trafficChart) {
    trafficChart.data.labels = [];
    trafficChart.data.datasets[0].data = [];
    trafficChart.data.datasets[1].data = [];
    trafficChart.update("none");
  }
  renderPredictionPanel();
}

function bindControls() {
  document.getElementById("rng-speed").addEventListener("input", (e) => {
    document.getElementById("lbl-speed").textContent = `${e.target.value}x`;
  });

  document.getElementById("chk-gt").addEventListener("change", (e) => {
    document.getElementById("gt-overlay-box").classList.toggle("hidden", !e.target.checked);
  });

  document.getElementById("btn-start").addEventListener("click", async () => {
    resetUI();
    await fetch("/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getRunPayload()),
    });
  });

  document.getElementById("btn-pause").addEventListener("click", () => fetch("/pause", { method: "POST" }));
  document.getElementById("btn-resume").addEventListener("click", () => fetch("/resume", { method: "POST" }));

  document.getElementById("btn-close-compare").addEventListener("click", () => {
    document.getElementById("compare-panel").classList.add("hidden");
  });

  document.getElementById("btn-compare").addEventListener("click", async () => {
    const panel = document.getElementById("compare-panel");
    const content = document.getElementById("compare-content");
    panel.classList.remove("hidden");
    content.innerHTML = "Running same seed with Response OFF vs Response ON...";
    const res = await fetch("/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getRunPayload()),
    });
    const data = await res.json();
    const off = data.response_off;
    const on = data.response_on;
    const saved = off.exfiltrated_bytes > 0
      ? (((off.exfiltrated_bytes - on.exfiltrated_bytes) / off.exfiltrated_bytes) * 100).toFixed(1)
      : "0.0";
    content.innerHTML = `
      <div class="compare-grid">
        <div class="compare-col">
          <h3 style="color:#ef4444;">Response OFF (Baseline Loss)</h3>
          <table class="compare-table">
            <tr><th>Exfiltrated Data</th><td>${fmtBytes(off.exfiltrated_bytes)}</td></tr>
            <tr><th>Alerts</th><td>${off.alerts_count}</td></tr>
            <tr><th>Actions</th><td>${off.actions_count}</td></tr>
            <tr><th>Time to Detect</th><td>${off.time_to_detect_s ?? "—"}s</td></tr>
            <tr><th>Disruption</th><td>${off.business_disruption_min} min</td></tr>
          </table>
        </div>
        <div class="compare-col">
          <h3 style="color:#22c55e;">Response ON (Damage Avoided: ${saved}%)</h3>
          <table class="compare-table">
            <tr><th>Exfiltrated Data</th><td>${fmtBytes(on.exfiltrated_bytes)}</td></tr>
            <tr><th>Alerts</th><td>${on.alerts_count}</td></tr>
            <tr><th>Actions</th><td>${on.actions_count}</td></tr>
            <tr><th>Time to Detect / Respond</th><td>${on.time_to_detect_s ?? "—"}s / ${on.time_to_respond_s ?? "—"}s</td></tr>
            <tr><th>Disruption</th><td>${on.business_disruption_min} min</td></tr>
          </table>
        </div>
      </div>
    `;
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  initChart();
  await initTopology();
  bindControls();
  connectWS();
});
