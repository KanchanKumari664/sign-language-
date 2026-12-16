// Browser front end: webcam + MediaPipe hand tracking + feature extraction + UI.
// Feature extraction mirrors slr/landmarks.py exactly, so samples recorded here
// and in collect_data.py are interchangeable.
import { FilesetResolver, HandLandmarker } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/vision_bundle.mjs";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm";
const PER_HAND = 65;          // 21*3 normalised coords + wrist x,y
const MIN_SAMPLES = 15;       // recommended minimum per sign
const CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[9,10],[10,11],[11,12],
  [13,14],[14,15],[15,16],[0,17],[17,18],[18,19],[19,20],[5,9],[9,13],[13,17]];
const HAND_COLORS = { Left: "#ffb020", Right: "#3ec6ff" };
const RING_LEN = 2 * Math.PI * 52;

const ICONS = {
  hand: '<path d="M18 11V6a2 2 0 0 0-4 0"/><path d="M14 10V4a2 2 0 0 0-4 0v2"/><path d="M10 10.5V6a2 2 0 0 0-4 0v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-6-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/>',
  check: '<polyline points="20 6 9 17 4 12"/>',
  camera: '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/>',
  volume: '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M19 5a10 10 0 0 1 0 14"/>',
  copy: '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
  backspace: '<path d="M21 4H8l-7 8 7 8h13a2 2 0 0 0 2-2V6a2 2 0 0 0-2-2z"/><line x1="18" y1="9" x2="12" y2="15"/><line x1="12" y1="9" x2="18" y2="15"/>',
  trash: '<polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/>',
  undo: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  arrow: '<path d="M5 12h14M12 5l7 7-7 7"/>',
  sparkles: '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  shuffle: '<polyline points="16 3 21 3 21 8"/><line x1="4" y1="20" x2="21" y2="3"/><polyline points="21 16 21 21 16 21"/><line x1="15" y1="15" x2="21" y2="21"/><line x1="4" y1="4" x2="9" y2="9"/>',
  timer: '<circle cx="12" cy="13" r="8"/><path d="M12 9v4l2 2M9 2h6"/>',
  record: '<circle cx="12" cy="12" r="6" fill="currentColor" stroke="none"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" stroke="none"/>',
  info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
  alert: '<circle cx="12" cy="12" r="10"/><path d="M12 8v4M12 16h.01"/>',
  x: '<path d="M18 6 6 18M6 6l12 12"/>',
};
const icon = (name) =>
  `<svg class="i" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ""}</svg>`;
function hydrateIcons(root = document) {
  root.querySelectorAll("[data-icon]:not([data-hydrated])").forEach((el) => {
    el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon));
    el.dataset.hydrated = "1";
  });
}

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v) => `${Math.round(v * 100)}%`;
const canvas = $("stage"), ctx = canvas.getContext("2d"), video = $("video");

const state = {
  step: null,
  seqLen: 30, featureDim: 130,
  status: { samples: {}, model_loaded: false, labels: [], metrics: {}, default_labels: [] },
  localLabels: [], selected: null,
  window: [], noHand: 0, inFlight: false, recent: [], sentence: [], probs: null, labels: [],
  rec: null,
  cameraReady: false, lastVideoTime: -1, lastTs: 0, fps: 0, lastFrameAt: 0, lastFpsPaint: 0, handsShown: -1,
  train: { running: false, points: [], total: 0, startedAt: 0, returncode: null },
};

// ======================================================================= helpers
async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" }, ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function toast(msg, kind = "info", ms = 3200) {
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.innerHTML = `${icon(kind === "ok" ? "check" : kind === "error" ? "alert" : "info")}<span>${esc(msg)}</span>`;
  $("toasts").append(el);
  setTimeout(() => { el.classList.add("out"); setTimeout(() => el.remove(), 260); }, ms);
}

function setPill(text, cls) {
  const p = $("model-pill");
  p.className = "pill " + cls;
  p.querySelector("span").textContent = text;
}

// ============================================================ feature extraction
function normalizeHand(lms) {
  const w = lms[0];
  const rel = [];
  let scale = 0;
  for (const l of lms) {
    const dx = l.x - w.x, dy = l.y - w.y, dz = l.z - w.z;
    rel.push(dx, dy, dz);
    scale = Math.max(scale, Math.hypot(dx, dy));
  }
  const out = scale > 1e-6 ? rel.map((v) => v / scale) : rel;
  out.push(w.x, w.y);
  return out;
}

function extractFeatures(result) {
  const f = new Array(state.featureDim).fill(0);
  const handed = result.handedness || result.handednesses || [];
  let found = false;
  result.landmarks.forEach((lms, i) => {
    const side = handed[i]?.[0]?.categoryName;
    const slot = side === "Left" ? 0 : 1;
    f.splice(slot * PER_HAND, PER_HAND, ...normalizeHand(lms));
    found = true;
  });
  return { f, found };
}

// ======================================================================= drawing
function drawHands(result) {
  const { width: W, height: H } = canvas;
  const handed = result.handedness || result.handednesses || [];
  result.landmarks.forEach((lms, i) => {
    const color = HAND_COLORS[handed[i]?.[0]?.categoryName] || "#9a8dff";
    ctx.lineCap = "round";
    ctx.strokeStyle = color; ctx.globalAlpha = 0.9; ctx.lineWidth = 3.5;
    ctx.beginPath();
    for (const [a, b] of CONNECTIONS) {
      ctx.moveTo(lms[a].x * W, lms[a].y * H);
      ctx.lineTo(lms[b].x * W, lms[b].y * H);
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
    for (const [k, l] of lms.entries()) {
      const r = k % 4 === 0 ? 5 : 3.8;   // fingertips + wrist slightly larger
      ctx.beginPath();
      ctx.arc(l.x * W, l.y * H, r, 0, Math.PI * 2);
      ctx.fillStyle = "#fff"; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = color; ctx.stroke();
    }
  });
}

function setHandsChip(n) {
  if (n === state.handsShown) return;
  state.handsShown = n;
  const chip = $("chip-hands");
  chip.classList.toggle("on", n > 0);
  chip.querySelector("span").textContent = n === 0 ? "No hands" : n === 1 ? "1 hand" : "2 hands";
}

function showCenter(count, caption, warn = false) {
  const box = $("hud-center"), c = $("hud-count");
  box.classList.remove("hidden");
  if (c.textContent !== String(count ?? "")) {
    c.textContent = count ?? "";
    c.classList.remove("tick"); void c.offsetWidth; c.classList.add("tick");
  }
  const cap = $("hud-caption");
  cap.textContent = caption;
  cap.classList.toggle("warn", warn);
  cap.classList.toggle("hidden", !caption);
}
const hideCenter = () => $("hud-center").classList.add("hidden");

// ======================================================================= stepper
function signEntries() {
  const s = state.status.samples;
  const names = [...new Set([...Object.keys(s), ...state.localLabels])];
  return names.map((n) => [n, s[n] || 0]);
}

function renderStepper() {
  const s = state.status;
  const signs = signEntries().filter(([, n]) => n > 0);
  const total = signs.reduce((a, [, n]) => a + n, 0);
  const acc = s.metrics?.val_acc;
  $("sub-collect").textContent = signs.length ? `${signs.length} sign${signs.length > 1 ? "s" : ""} · ${total} samples` : "Record your signs";
  $("sub-train").textContent = state.train.running
    ? `Training… ${state.train.points.length}/${state.train.total}`
    : s.model_loaded ? `${acc != null ? pct(acc) + " accuracy" : "Model ready"}` : "Teach the network";
  $("sub-recognize").textContent = s.model_loaded ? `${s.labels.length} signs ready` : "Needs a trained model";
  const done = { collect: signs.length >= 2, train: s.model_loaded && !state.train.running, recognize: false };
  document.querySelectorAll(".step").forEach((b) => {
    b.classList.toggle("active", b.dataset.step === state.step);
    b.classList.toggle("done", done[b.dataset.step]);
  });
  if (state.train.running) setPill("Training…", "busy");
  else if (s.model_loaded) setPill(`Model ready · ${s.labels.length} signs`, "ok");
  else setPill("No model yet", "warn");
}

function goStep(step) {
  if (state.rec && step !== "collect") stopRecording();
  state.step = step;
  history.replaceState(null, "", "#" + step);
  for (const m of ["collect", "train", "recognize"]) $("panel-" + m).classList.toggle("hidden", m !== step);
  $("transcript").classList.toggle("hidden", step !== "recognize");
  $("collect-tips").classList.toggle("hidden", step !== "collect");
  $("hud-pred").classList.add("hidden");
  hideCenter();
  resetRecognition();
  renderStepper();
  if (step === "recognize") renderRecognize();
}

// ===================================================================== recognize
function renderRecognize() {
  const has = state.status.model_loaded;
  $("rec-empty").classList.toggle("hidden", has);
  $("rec-main").classList.toggle("hidden", !has);
  $("model-signs").textContent = has ? `${state.status.labels.length} signs` : "";
  if (has && !state.probs) $("bars").innerHTML = `<div class="placeholder">Predictions appear when your hands are in view.</div>`;
}

function renderSentence(newWord = false) {
  const el = $("sentence");
  if (!state.sentence.length) {
    el.innerHTML = `<span class="placeholder">Recognised words appear here…</span>`;
    return;
  }
  el.innerHTML = state.sentence.map((w, i) =>
    `<span class="word${newWord && i === state.sentence.length - 1 ? " new" : ""}">${esc(w)}</span>`).join("");
}

function setPrediction(label, p, accepted) {
  const thr = +$("thr").value;
  $("pred-label").textContent = label;
  $("pred-label").classList.toggle("accepted", accepted);
  $("pred-sub").textContent = p >= thr ? "Hold steady to confirm" : "Low confidence";
  $("ring-pct").textContent = pct(p);
  const ring = $("ring-fg");
  ring.style.strokeDashoffset = RING_LEN * (1 - p);
  ring.classList.toggle("ok", p >= thr);
  const hp = $("hud-pred");
  hp.classList.remove("hidden");
  hp.classList.toggle("accepted", accepted);
  $("hud-pred-label").textContent = label;
  $("hud-pred-conf").textContent = pct(p);
}

function renderBars(top) {
  const thr = +$("thr").value;
  const order = state.probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 6);
  $("bars").innerHTML = order.map(([p, i], r) => `
    <div class="bar${r === 0 ? " top" : ""}${r === 0 && p >= thr ? " ok" : ""}">
      <span class="name" title="${esc(state.labels[i])}">${esc(state.labels[i])}</span>
      <span class="track"><span class="fill" style="width:${(p * 100).toFixed(1)}%"></span></span>
      <span class="val">${pct(p)}</span>
    </div>`).join("");
}

function acceptWord(word) {
  setTimeout(() => {
    $("pred-label").classList.remove("accepted");
    $("hud-pred").classList.remove("accepted");
  }, 700);
  if (state.sentence.at(-1) === word) return;
  state.sentence.push(word);
  state.sentence = state.sentence.slice(-14);
  renderSentence(true);
  if ($("speak").checked) speak(word);
}

function speak(text) {
  if (!text || !("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}

async function predict() {
  if (state.inFlight || !state.status.model_loaded) return;
  state.inFlight = true;
  try {
    const { labels, probs } = await api("/api/predict", { method: "POST", body: { frames: state.window } });
    if (state.step !== "recognize" || state.window.length < state.seqLen) return;
    state.labels = labels; state.probs = probs;
    const thr = +$("thr").value, stable = +$("stb").value;
    let top = 0;
    probs.forEach((p, i) => { if (p > probs[top]) top = i; });
    state.recent.push(probs[top] >= thr ? top : -1);
    state.recent = state.recent.slice(-stable);
    const accepted = state.recent.length === stable && state.recent.every((v) => v === top && v >= 0);
    setPrediction(labels[top], probs[top], accepted);
    renderBars(top);
    if (accepted) { acceptWord(labels[top]); state.recent = []; }
  } catch (e) {
    $("pred-sub").textContent = e.message;
  } finally {
    state.inFlight = false;
  }
}

function resetRecognition() {
  state.window = []; state.recent = []; state.probs = null;
  $("pred-label").textContent = "—";
  $("pred-label").classList.remove("accepted");
  $("pred-sub").textContent = "Show your hands to start";
  $("ring-pct").textContent = "—";
  $("ring-fg").style.strokeDashoffset = RING_LEN;
  $("hud-pred").classList.add("hidden");
  if (state.status.model_loaded) {
    $("bars").innerHTML = `<div class="placeholder">Predictions appear when your hands are in view.</div>`;
  }
}

function stepRecognize(f, found) {
  if (!state.status.model_loaded) return;
  state.noHand = found ? 0 : state.noHand + 1;
  if (state.noHand > state.seqLen / 2) {
    if (state.window.length) resetRecognition();
    return;
  }
  state.window.push(f);
  if (state.window.length > state.seqLen) state.window.shift();
  if (state.window.length === state.seqLen) predict();
}

// ======================================================================= collect
function renderSigns() {
  const target = +$("target").value || 30;
  const entries = signEntries();
  const total = entries.reduce((a, [, n]) => a + n, 0);
  $("sign-total").textContent = entries.length ? `${total} samples` : "";
  if (!state.selected && entries.length) state.selected = entries[0][0];

  const ul = $("sign-list");
  if (!entries.length) {
    ul.innerHTML = `<li class="empty-list">No signs yet. Add one above or pick a suggestion.</li>`;
  } else {
    ul.innerHTML = entries.map(([label, n]) => {
      const rec = state.rec?.label === label;
      const done = n >= target;
      const actions = rec
        ? `<span class="rec-status"><i></i>Recording ${state.rec.done}/${state.rec.total}</span>
           <button class="btn danger sm" data-act="stop">${icon("stop")}Stop</button>`
        : `<button class="btn primary sm" data-act="record" title="${state.cameraReady ? "Record samples (Space)" : "Turn on the camera first"}" ${state.rec || !state.cameraReady ? "disabled" : ""}>${icon("record")}Record</button>
           <button class="icon-btn" data-act="undo" title="Remove last sample" aria-label="Remove last sample of ${esc(label)}" ${n && !state.rec ? "" : "disabled"}>${icon("undo")}</button>
           <button class="icon-btn" data-act="delete" title="Delete sign" aria-label="Delete ${esc(label)}" ${state.rec ? "disabled" : ""}>${icon("trash")}</button>`;
      return `<li class="sign${label === state.selected ? " selected" : ""}${rec ? " recording" : ""}" data-label="${esc(label)}">
        <div class="sign-top"><b>${esc(label)}</b><span class="count${done ? " done" : ""}">${n} / ${target}</span></div>
        <div class="meter${done ? " done" : ""}"><span style="width:${Math.min(100, (n / target) * 100)}%"></span></div>
        <div class="sign-actions">${actions}</div>
      </li>`;
    }).join("");
  }

  const have = new Set(entries.map(([l]) => l));
  $("suggestions").innerHTML = (state.status.default_labels || []).filter((l) => !have.has(l))
    .map((l) => `<button class="suggestion" data-suggest="${esc(l)}">+ ${esc(l)}</button>`).join("");

  const ready = entries.filter(([, n]) => n > 0);
  $("collect-next").classList.toggle("hidden", ready.length < 2 || !!state.rec);
  $("collect-next-sub").textContent = `${ready.length} signs recorded`;
  renderChecklist();
  renderStepper();
}

function addLabel(raw) {
  const label = raw.trim().toLowerCase().replace(/\s+/g, "_");
  if (!/^[a-z0-9_\-]{1,32}$/.test(label)) {
    toast("Use letters, numbers, _ or - (max 32 characters).", "error");
    return false;
  }
  if (!signEntries().some(([l]) => l === label)) state.localLabels.push(label);
  state.selected = label;
  renderSigns();
  return true;
}

function startRecording(label) {
  if (!state.cameraReady) { toast("Turn on the camera first.", "error"); return; }
  const target = +$("target").value || 30;
  const have = state.status.samples[label] || 0;
  state.selected = label;
  state.rec = {
    label, total: Math.max(target - have, 0) || 10, done: 0,
    pause: (+$("pause").value || 1.5) * 1000, phase: "ready", phaseStart: performance.now(),
    frames: [], hands: 0, msg: "", first: true,
  };
  renderSigns();
}

function stopRecording() {
  const r = state.rec;
  state.rec = null;
  hideCenter();
  $("chip-rec").classList.add("hidden");
  $("stage-wrap").classList.remove("recording");
  $("rec-bar").style.width = "0";
  if (r && r.done) toast(`Saved ${r.done} sample${r.done > 1 ? "s" : ""} of “${r.label}”`, "ok");
  renderSigns();
}

function stepCollect(f, found, now) {
  const r = state.rec;
  if (!r) return;
  if (r.phase === "ready") {
    // A longer countdown before the first sample of a session.
    const pause = r.first ? Math.max(r.pause, 3000) : r.pause;
    const left = Math.max(0, pause - (now - r.phaseStart));
    showCenter(Math.ceil(left / 1000) || "", r.msg || `Get ready: “${r.label}” · sample ${r.done + 1} of ${r.total}`, !!r.msg);
    if (left <= 0) {
      r.phase = "rec"; r.frames = []; r.hands = 0; r.first = false;
      $("chip-rec").classList.remove("hidden");
      $("stage-wrap").classList.add("recording");
    }
    return;
  }
  if (r.phase === "rec") {
    r.frames.push(f);
    r.hands += found ? 1 : 0;
    showCenter("", `Sign “${r.label}” now`);
    $("rec-bar").style.width = `${(r.frames.length / state.seqLen) * 100}%`;
    if (r.frames.length < state.seqLen) return;

    $("chip-rec").classList.add("hidden");
    $("stage-wrap").classList.remove("recording");
    $("rec-bar").style.width = "0";
    if (r.hands < state.seqLen / 2) {
      r.msg = "Hands not visible enough. Retrying this sample.";
      r.phase = "ready"; r.phaseStart = now;
      return;
    }
    r.phase = "saving";
    showCenter("", "Saving…");
    api("/api/samples", { method: "POST", body: { label: r.label, frames: r.frames } })
      .then(({ samples }) => {
        state.status.samples = samples;
        if (state.rec !== r) { renderSigns(); return; }
        r.done += 1; r.msg = "";
        if (r.done >= r.total) { stopRecording(); return; }
        r.phase = "ready"; r.phaseStart = performance.now();
        renderSigns();
      })
      .catch((e) => { toast("Saving failed: " + e.message, "error"); stopRecording(); });
  }
}

$("sign-list").addEventListener("click", async (e) => {
  const li = e.target.closest("li[data-label]");
  if (!li) return;
  const label = li.dataset.label;
  const act = e.target.closest("[data-act]")?.dataset.act;
  if (!act) {
    if (!state.rec) { state.selected = label; renderSigns(); }
    return;
  }
  if (act === "record") startRecording(label);
  if (act === "stop") stopRecording();
  if (act === "undo") {
    const { samples } = await api(`/api/samples/${encodeURIComponent(label)}/last`, { method: "DELETE" });
    state.status.samples = samples;
    renderSigns();
    toast(`Removed the last sample of “${label}”`);
  }
  if (act === "delete") {
    const btn = e.target.closest("[data-act]");
    if (!btn.classList.contains("confirm")) {
      btn.classList.add("confirm");
      btn.textContent = "Delete?";
      setTimeout(() => btn.isConnected && renderSigns(), 3000);
      return;
    }
    const { samples } = await api(`/api/samples/${encodeURIComponent(label)}`, { method: "DELETE" });
    state.status.samples = samples;
    state.localLabels = state.localLabels.filter((l) => l !== label);
    if (state.selected === label) state.selected = null;
    renderSigns();
    toast(`Deleted “${label}”`);
  }
});

$("add-form").addEventListener("submit", (e) => {
  e.preventDefault();
  if (addLabel($("new-label").value)) $("new-label").value = "";
});
$("suggestions").addEventListener("click", (e) => {
  const b = e.target.closest("[data-suggest]");
  if (b) addLabel(b.dataset.suggest);
});
$("target").addEventListener("change", renderSigns);

// ========================================================================= train
function renderChecklist() {
  const entries = signEntries().filter(([, n]) => n > 0);
  const low = entries.filter(([, n]) => n < MIN_SAMPLES);
  const items = [
    entries.length >= 2
      ? ["ok", `${entries.length} signs recorded`]
      : ["bad", `Record at least 2 signs (you have ${entries.length})`],
    !entries.length ? ["bad", `At least ${MIN_SAMPLES} samples per sign recommended`]
      : low.length ? ["warn", `Few samples for ${low.map(([l, n]) => `${l} (${n})`).join(", ")}. Aim for ${MIN_SAMPLES} or more.`]
      : ["ok", `Every sign has ${MIN_SAMPLES} or more samples`],
  ];
  $("checklist").innerHTML = items.map(([cls, text]) =>
    `<li class="${cls}"><span class="ck">${icon(cls === "ok" ? "check" : cls === "warn" ? "alert" : "x")}</span><span>${esc(text)}</span></li>`).join("");
  $("btn-train").disabled = entries.length < 2 || state.train.running;
}

const EPOCH_RE = /epoch\s+(\d+)\s*\|\s*train loss ([\d.]+) acc ([\d.]+)\s*\|\s*val loss ([\d.]+) acc ([\d.]+)/;
function parseLog(lines) {
  const pts = [];
  for (const line of lines) {
    const m = EPOCH_RE.exec(line);
    if (m) pts.push({ epoch: +m[1], train: +m[3], val: +m[5] });
  }
  return pts;
}

function renderTrainView() {
  const t = state.train, pts = t.points;
  $("train-progress").classList.toggle("hidden", !t.running);
  if (t.running) {
    const n = pts.length;
    $("train-epoch").textContent = n ? `Epoch ${n} of ${t.total}` : "Preparing data…";
    $("train-bar").style.width = `${(n / t.total) * 100}%`;
    if (n >= 2) {
      const secs = ((performance.now() - t.startedAt) / 1000 / n) * (t.total - n);
      $("train-eta").textContent = secs > 60 ? `~${Math.ceil(secs / 60)} min left` : `~${Math.ceil(secs)} s left`;
    } else $("train-eta").textContent = "";
  }
  const hasPts = pts.length > 0;
  $("stats").classList.toggle("hidden", !hasPts);
  $("chart-wrap").classList.toggle("hidden", !hasPts);
  if (hasPts) {
    $("stat-val").textContent = pct(Math.max(...pts.map((p) => p.val)));
    $("stat-train").textContent = pct(pts.at(-1).train);
    $("stat-epoch").textContent = pts.length;
    renderChart(pts, t.running ? t.total : pts.length);
  }
  $("btn-train").innerHTML = t.running ? `<span class="spinner" style="width:16px;height:16px;border-width:2px"></span>Training…`
    : `${icon("sparkles")}${state.status.model_loaded ? "Retrain model" : "Start training"}`;
  renderChecklist();
  renderStepper();
}

let pollTimer = null;
async function startTraining() {
  const total = Math.max(5, Math.min(500, +$("epochs").value || 80));
  try {
    await api("/api/train", { method: "POST", body: { epochs: total } });
  } catch (e) { toast(e.message, "error"); return; }
  state.train = { running: true, points: [], total, startedAt: performance.now(), returncode: null };
  $("train-result").classList.add("hidden");
  renderTrainView();
  pollTraining();
}

async function pollTraining() {
  clearTimeout(pollTimer);
  let t;
  try { t = await api("/api/train"); } catch { pollTimer = setTimeout(pollTraining, 2000); return; }
  const log = $("log");
  if (t.log.length) {
    const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 20;
    log.textContent = t.log.join("\n");
    if (atBottom) log.scrollTop = log.scrollHeight;
  }
  state.train.points = parseLog(t.log);
  const m = t.log[0]?.match(/--epochs (\d+)/);
  if (m) state.train.total = +m[1];
  if (t.running) {
    if (!state.train.running) Object.assign(state.train, { running: true, startedAt: performance.now() });
    renderTrainView();
    pollTimer = setTimeout(pollTraining, 1000);
    return;
  }
  const wasRunning = state.train.running;
  state.train.running = false;
  state.train.returncode = t.returncode;
  await refreshStatus();
  renderTrainView();
  if (wasRunning) {
    if (t.returncode === 0) {
      toast(`Training complete: ${pct(state.status.metrics.val_acc ?? 0)} validation accuracy`, "ok", 5000);
    } else {
      toast("Training failed. See the training log.", "error", 6000);
      $("log-wrap").open = true;
    }
  }
}

async function loadHistory() {
  try {
    const res = await fetch("/reports/history.json?t=" + Date.now());
    if (!res.ok) return;
    const h = await res.json();
    state.train.points = h.train_acc.map((v, i) => ({ epoch: i + 1, train: v, val: h.val_acc[i] }));
    renderTrainView();
  } catch { /* no history yet */ }
}

// Line chart: train vs validation accuracy. One y-axis (0-100%), direct end labels + legend.
function renderChart(pts, totalEpochs) {
  const svg = $("chart");
  const W = 356, H = 190, m = { l: 34, r: 86, t: 10, b: 24 };
  const maxE = Math.max(totalEpochs, pts.at(-1).epoch, 2);
  const x = (e) => m.l + ((e - 1) / (maxE - 1)) * (W - m.l - m.r);
  const y = (v) => m.t + (1 - v) * (H - m.t - m.b);
  let s = "";
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    s += `<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}"/>`;
    s += `<text class="axis-label" x="${m.l - 6}" y="${y(v) + 3.5}" text-anchor="end">${v * 100}%</text>`;
  }
  const ticks = [...new Set([1, Math.round((maxE + 1) / 2), maxE])];
  for (const e of ticks) s += `<text class="axis-label" x="${x(e)}" y="${H - 6}" text-anchor="middle">${e}</text>`;
  s += `<text class="axis-label" x="${W - m.r}" y="${H - 6}" dx="14" text-anchor="start">epoch</text>`;
  for (const [key, cls] of [["train", "s1"], ["val", "s2"]]) {
    s += `<polyline class="line ${cls}" points="${pts.map((p) => `${x(p.epoch).toFixed(1)},${y(p[key]).toFixed(1)}`).join(" ")}"/>`;
  }
  // Direct labels at the line ends, nudged apart if they would collide.
  const last = pts.at(-1);
  let yt = y(last.train), yv = y(last.val);
  if (Math.abs(yt - yv) < 13) {
    const mid = (yt + yv) / 2, up = yt <= yv ? -1 : 1;
    yt = mid + up * 6.5; yv = mid - up * 6.5;
  }
  const lx = x(last.epoch) + 8;
  s += `<text class="end-label" x="${lx}" y="${yt + 3.5}">Train ${pct(last.train)}</text>`;
  s += `<text class="end-label" x="${lx}" y="${yv + 3.5}">Val ${pct(last.val)}</text>`;
  s += `<line class="cross" id="cross" y1="${m.t}" y2="${H - m.b}" visibility="hidden"/>`;
  s += `<circle class="marker s1" id="mk1" r="4" visibility="hidden"/><circle class="marker s2" id="mk2" r="4" visibility="hidden"/>`;
  s += `<rect id="hit" x="${m.l}" y="0" width="${W - m.l - m.r}" height="${H}" fill="transparent"/>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = s;

  const tip = $("chart-tip");
  const hit = svg.querySelector("#hit");
  const hide = () => {
    tip.classList.add("hidden");
    for (const id of ["cross", "mk1", "mk2"]) svg.querySelector("#" + id).setAttribute("visibility", "hidden");
  };
  hit.addEventListener("mouseleave", hide);
  hit.addEventListener("mousemove", (ev) => {
    const r = svg.getBoundingClientRect();
    const vx = ((ev.clientX - r.left) / r.width) * W;
    const e = Math.round(1 + ((vx - m.l) / (W - m.l - m.r)) * (maxE - 1));
    const p = pts[Math.max(0, Math.min(pts.length - 1, e - 1))];
    const cx = x(p.epoch);
    const cross = svg.querySelector("#cross");
    cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("visibility", "visible");
    const mk1 = svg.querySelector("#mk1"), mk2 = svg.querySelector("#mk2");
    mk1.setAttribute("cx", cx); mk1.setAttribute("cy", y(p.train)); mk1.setAttribute("visibility", "visible");
    mk2.setAttribute("cx", cx); mk2.setAttribute("cy", y(p.val)); mk2.setAttribute("visibility", "visible");
    tip.innerHTML = `<b>Epoch ${p.epoch}</b>
      <span><i class="sw s1"></i>Train ${pct(p.train)}</span>
      <span><i class="sw s2"></i>Validation ${pct(p.val)}</span>`;
    tip.classList.remove("hidden");
    const px = (cx / W) * r.width;
    tip.style.left = `${px + 12 + tip.offsetWidth > r.width ? px - tip.offsetWidth - 12 : px + 12}px`;
    tip.style.top = "8px";
  });
}

// ======================================================================== status
async function refreshStatus() {
  const s = await api("/api/status");
  state.status = s;
  state.seqLen = s.seq_len; state.featureDim = s.feature_dim;
  state.localLabels = state.localLabels.filter((l) => !(l in s.samples));
  const acc = s.metrics?.val_acc;
  if (s.model_loaded) {
    $("train-result").classList.remove("hidden");
    $("result-title").textContent = "Model ready";
    $("result-sub").textContent = acc != null ? `${pct(acc)} validation accuracy` : `${s.labels.length} signs`;
    $("reports").classList.remove("hidden");
    const bust = "?t=" + Date.now();
    $("img-cm").src = "/reports/confusion_matrix.png" + bust;
    $("img-curves").src = "/reports/training_curves.png" + bust;
  }
  renderSigns();
  renderRecognize();
  renderStepper();
  return s;
}

// ===================================================================== bindings
document.querySelectorAll(".step").forEach((b) => b.addEventListener("click", () => goStep(b.dataset.step)));
document.addEventListener("click", (e) => {
  const g = e.target.closest("[data-goto]");
  if (g) goStep(g.dataset.goto);
});
$("thr").addEventListener("input", (e) => $("thr-out").textContent = pct(+e.target.value));
$("stb").addEventListener("input", (e) => $("stb-out").textContent = e.target.value);
$("btn-clear").addEventListener("click", () => { state.sentence = []; renderSentence(); });
$("btn-undo").addEventListener("click", () => { state.sentence.pop(); renderSentence(); });
$("btn-speak").addEventListener("click", () => {
  if (!state.sentence.length) { toast("Nothing to read yet."); return; }
  speak(state.sentence.join(" "));
});
$("btn-copy").addEventListener("click", async () => {
  if (!state.sentence.length) { toast("Nothing to copy yet."); return; }
  try { await navigator.clipboard.writeText(state.sentence.join(" ")); toast("Sentence copied", "ok"); }
  catch { toast("Copy failed. Your browser blocked clipboard access.", "error"); }
});
$("btn-train").addEventListener("click", startTraining);

document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, textarea, select") || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "1") goStep("collect");
  else if (e.key === "2") goStep("train");
  else if (e.key === "3") goStep("recognize");
  else if (state.step === "collect" && e.code === "Space") {
    e.preventDefault();
    if (state.rec) stopRecording();
    else if (state.selected) startRecording(state.selected);
    else toast("Add a sign first.");
  } else if (state.step === "recognize" && e.key === "Backspace") {
    e.preventDefault(); state.sentence.pop(); renderSentence();
  } else if (state.step === "recognize" && e.key.toLowerCase() === "c") {
    state.sentence = []; renderSentence();
  }
});

// ===================================================================== main loop
let landmarker;

function loop() {
  requestAnimationFrame(loop);
  if (video.readyState < 2 || video.currentTime === state.lastVideoTime) return;
  state.lastVideoTime = video.currentTime;
  const now = performance.now();
  if (state.lastFrameAt) state.fps = 0.9 * state.fps + 0.1 * (1000 / Math.max(now - state.lastFrameAt, 1));
  state.lastFrameAt = now;
  if (now - state.lastFpsPaint > 500) { $("chip-fps").textContent = `${Math.round(state.fps)} FPS`; state.lastFpsPaint = now; }

  // Mirror the frame first (like cv2.flip in Python) and detect on the mirrored image,
  // so handedness labels match samples recorded with collect_data.py.
  ctx.save();
  ctx.translate(canvas.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  ctx.restore();

  const ts = Math.max(now, state.lastTs + 1);
  state.lastTs = ts;
  const result = landmarker.detectForVideo(canvas, ts);
  const { f, found } = extractFeatures(result);
  drawHands(result);
  setHandsChip(result.landmarks.length);

  if (state.step === "recognize") stepRecognize(f, found);
  else if (state.step === "collect") stepCollect(f, found, now);
}

const CAMERA_ERRORS = {
  NotAllowedError: ["Camera access is blocked",
    "Click Enable camera and choose Allow. If no prompt appears, click the icon at the left of the address bar → Permissions for this site → Camera → Allow, then reload."],
  NotFoundError: ["No camera found", "Connect a webcam, then click Enable camera."],
  NotReadableError: ["Camera is in use",
    "Close other apps that use the camera (Teams, Zoom, the Camera app, realtime.py), then click Enable camera."],
};

function gate(mode, title = "", help = "") {
  $("cam-gate").classList.toggle("hidden", mode === "off");
  $("cam-spinner").classList.toggle("hidden", mode !== "loading");
  $("cam-icon").classList.toggle("hidden", mode === "loading");
  $("btn-camera").classList.toggle("hidden", mode !== "error");
  $("cam-title").textContent = title;
  $("cam-help").textContent = help;
}

let looping = false;
async function startCamera() {
  gate("waiting", "Waiting for camera permission", "Choose Allow in your browser's prompt.");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false,
    });
    video.srcObject = stream;
    await video.play();
  } catch (e) {
    const [title, help] = CAMERA_ERRORS[e.name] || ["Couldn't start the camera", `${e.message || e.name}. Click Enable camera to try again.`];
    gate("error", title, help);
    return;
  }
  canvas.width = video.videoWidth || 1280;
  canvas.height = video.videoHeight || 720;
  canvas.style.aspectRatio = `${canvas.width} / ${canvas.height}`;
  gate("off");
  state.cameraReady = true;
  renderSigns();
  if (!looping) { looping = true; loop(); }
}

async function init() {
  hydrateIcons();
  renderSentence();
  $("btn-camera").addEventListener("click", startCamera);
  try {
    await refreshStatus();
  } catch {
    setPill("Server offline", "warn");
    toast("Can't reach the server. Is app.py running?", "error", 8000);
  }
  const fromHash = location.hash.slice(1);
  goStep(["collect", "train", "recognize"].includes(fromHash) ? fromHash
    : state.status.model_loaded ? "recognize" : "collect");
  if (state.status.model_loaded) loadHistory();
  if (state.status.training) pollTraining();

  gate("loading", "Loading hand tracking…", "Downloading the MediaPipe model. This takes a few seconds the first time.");
  try {
    const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
    const opts = (delegate) => ({
      baseOptions: { modelAssetPath: "/assets/hand_landmarker.task", delegate },
      runningMode: "VIDEO", numHands: 2,
      minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    try { landmarker = await HandLandmarker.createFromOptions(fileset, opts("GPU")); }
    catch { landmarker = await HandLandmarker.createFromOptions(fileset, opts("CPU")); }
  } catch (e) {
    gate("error", "Couldn't load hand tracking", `${e.message}. Check your internet connection and reload the page.`);
    $("btn-camera").classList.add("hidden");
    return;
  }
  await startCamera();
}

init();
