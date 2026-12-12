// Live demo: one sign, read by the two selected final models side by side.
// Talks only to demo/server.py; every number on screen comes from a real checkpoint.
import { STRINGS, CLASS_ZH, CLASS_FAMILY, FAMILY_NAME } from "./i18n.js";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const STRIP_COUNT = 12;
const MAX_UPLOAD_SIDE = 1600;
// quantised Grad-CAM ramp: six steps, pale yellow to deep crimson (never jet)
const RAMP = [[255, 240, 166], [255, 210, 63], [245, 160, 26], [232, 99, 30], [204, 50, 40], [134, 20, 55]];
const CAM_FLOOR = 0.15;

const state = {
  lang: localStorage.getItem("tsr.lang") === "zh" ? "zh" : "en",
  meta: null,
  status: null,
  online: true,
  source: "gtsrb",
  filter: "all",
  cls: "",
  seed: Math.floor(Math.random() * 1e6),
  samples: [],
  total: 0,
  stripState: "idle",      // idle | pending | none | missing
  cursor: -1,
  result: null,            // last /api/predict response
  viewImg: null,           // decoded 48x48 model view
  explainMode: "pred",      // Grad-CAM for the predicted class or the true class
  busy: false,
  camToken: 0,
  camCache: new Map(),      // true-class Grad-CAM per input + model
  upload: null,            // { src, w, h, origW, origH, name, box: [x1, y1, x2, y2] }
};

// ------------------------------------------------------------------ text
function t(key, vars = {}) {
  const s = STRINGS[state.lang][key] ?? STRINGS.en[key] ?? key;
  return s.replace(/\{(\w+)\}/g, (_, k) => (vars[k] ?? `{${k}}`));
}
const nf = (v, d = 0) => new Intl.NumberFormat(state.lang === "zh" ? "zh-CN" : "en-US",
  { minimumFractionDigits: d, maximumFractionDigits: d }).format(v);
const pct = (v, d = 1) => (v == null ? "—" : `${nf(v * 100, d)}%`);
function conf(p) {
  if (p >= 0.9995) return "100%";
  if (p < 0.001) return "<0.1%";
  return pct(p, 1);
}
function className(id) {
  if (id == null) return "";
  return state.lang === "zh" ? CLASS_ZH[id] : (state.meta?.classes?.[id] ?? `#${id}`);
}
const familyName = (id) => FAMILY_NAME[state.lang][CLASS_FAMILY[id]];
const pad2 = (n) => String(n).padStart(2, "0");
function layerName(name) {
  if (state.lang !== "zh") return name;
  return name.replace(/^stage (\d+)$/, "阶段 $1").replace(/^conv (\d+)$/, "卷积 $1").replace(/^block (\d+)$/, "模块 $1");
}

// ------------------------------------------------------------------ api
async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  let res;
  try {
    res = await fetch(path, opts);
  } catch {
    setOnline(false);
    const err = new Error(t("err.offline"));
    err.network = true;
    throw err;
  }
  setOnline(true);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

// ------------------------------------------------------------------ language
function applyLang() {
  const zh = state.lang === "zh";
  document.documentElement.lang = zh ? "zh-CN" : "en";
  document.title = `${t("app.title")} · ${zh ? "现场演示" : "Live demo"}`;
  $$("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  $$("[data-i18n-aria]").forEach((el) => { el.setAttribute("aria-label", t(el.dataset.i18nAria)); });
  $$(".lang button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === state.lang)));
  if (!state.meta) return;
  buildClassSelects();
  renderStatus();
  renderStripCount();
  renderThumbLabels();
  renderPlateCaption();
  renderTruth();
  renderFinals(false);
  renderCropCaption();
}
function setLang(lang) {
  if (lang === state.lang) return;
  state.lang = lang;
  localStorage.setItem("tsr.lang", lang);
  applyLang();
  if (state.result) loadCams();
}

// ------------------------------------------------------------------ status
function setOnline(ok) {
  if (state.online === ok) return;
  state.online = ok;
  document.body.dataset.stale = String(!ok && !!state.result);
  if (ok) $("#bench-error").hidden = true;
  renderStatus();
  renderFinals(false);
}
// the top bar stays quiet; it speaks only when the server cannot be reached
function renderStatus() {
  $("#status").hidden = state.online;
  if (!state.online) $("#status-text").textContent = t("status.offline");
}
async function pollStatus() {
  let delay = 1500;
  try {
    const prev = state.status?.evaluation?.status;
    const prevDone = state.status?.evaluation?.done;
    state.status = await api("/api/status");
    const ev = state.status.evaluation;
    if (!state.meta) await boot();
    else if (ev.done !== prevDone || ev.status !== prev) {
      // live accuracies arrive one checkpoint at a time
      const meta = await api("/api/meta");
      state.meta.models = meta.models;
      renderFinals(false);
      if (state.stripState === "pending" && ev.status === "done") loadSamples(true);
      else if (state.stripState === "pending") renderStripNotice();
    }
    renderStatus();
    if (ev.status === "done" || ev.status === "error") delay = 15000;
  } catch {
    delay = 4000;
  }
  setTimeout(pollStatus, delay);
}

// ------------------------------------------------------------------ class selects
function buildClassSelects() {
  const n = state.meta.num_classes;
  const opts = [...Array(n).keys()].map((i) => `<option value="${i}">${pad2(i)} · ${esc(className(i))}</option>`).join("");
  const cs = $("#class-select");
  cs.innerHTML = `<option value="">${esc(t("class.all"))}</option>${opts}`;
  cs.value = state.cls;
  const ts = $("#truth-select");
  const tv = ts.value;
  ts.innerHTML = `<option value="">${esc(t("upload.truthNone"))}</option>${opts}`;
  ts.value = tv;
  const fs = $("#filter-select");
  fs.value = state.filter;
}
function esc(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
// chart lettering is set in caps; units keep their own case (km/h, t)
function readingHTML(id) {
  return esc(className(id)).replace(/(\d)(km\/h|t)\b/g, '$1<span class="unit">$2</span>');
}
// optotype fit: the letters stay expanded. A name narrows in 5% steps only to 100% on one line;
// a final reading then takes a second line (expanded again), a candidate ends in "…"
const STRETCHES = [125, 120, 115, 110, 105, 100, 95, 90, 85, 80, 75, 70, 65, 62];
const ONE_LINE = STRETCHES.filter((w) => w >= 100);
function fitReading(el, wrap) {
  el.dataset.wrap = "false";
  el.style.fontStretch = "";
  if (!el.textContent || !el.clientWidth || el.querySelector(".final__prompt")) return;
  for (const w of ONE_LINE) {
    el.style.fontStretch = `${w}%`;
    if (el.scrollWidth <= el.clientWidth + 1) return;
  }
  if (!wrap) return;
  el.dataset.wrap = "true";
  const twoLines = parseFloat(getComputedStyle(el).lineHeight) * 2 + 2;
  for (const w of STRETCHES) {
    el.style.fontStretch = `${w}%`;
    if (el.scrollHeight <= twoLines && el.scrollWidth <= el.clientWidth + 1) return;
  }
}
let fitQueued = false;
function fitReadings() {
  if (fitQueued) return;
  fitQueued = true;
  requestAnimationFrame(() => {
    fitQueued = false;
    $$(".final__reading").forEach((el) => fitReading(el, true));
    $$(".alt__name").forEach((el) => fitReading(el, false));
  });
}

// ------------------------------------------------------------------ final models
const MODEL_TITLE = { B6: "CNN", C4c: "MyResNet-32 (4c)" };
function buildFinals() {
  const box = $("#finals");
  const ms = state.meta.models;
  box.dataset.count = String(ms.length);
  box.innerHTML = ms.map((m, k) => `
    <article class="final final--${esc(m.family)}" data-code="${esc(m.code)}" data-verdict="none" data-empty="true"
             style="--d:${k * 120}ms" aria-labelledby="final-${k}">
      <header class="final__band">
        <h3 id="final-${k}">${esc(MODEL_TITLE[m.code] ?? m.family)}</h3>
      </header>
      <div class="final__read">
        <p class="final__reading"></p>
        <p class="final__conf num"><b></b><small></small></p>
        <span class="final__mark"><svg aria-hidden="true"><use href="#i-check"/></svg><span class="sr-only"></span></span>
      </div>
      <div class="final__body">
        <section class="final__block">
          <h4 class="block-title" data-i18n="final.alts">Other candidates</h4>
          <ol class="alts"></ol>
        </section>
        <section class="final__block">
          <h4 class="block-title" data-i18n="final.cam">Grad-CAM activation maps</h4>
          <div class="cams"></div>
        </section>
      </div>
    </article>`).join("");
}
const finalEl = (code) => $(`.final[data-code="${CSS.escape(code)}"]`);
function resultFor(code) {
  return state.result?.results.find((r) => r.code === code);
}
function truthLabel() {
  const v = state.result?.input?.label;
  return v == null ? null : v;
}
// the predicted / true class switch only matters when a model's reading misses the truth
function mismatch() {
  const truth = truthLabel();
  return truth != null && (state.result?.results ?? []).some((r) => r.top[0][0] !== truth);
}
function renderFinals(animate) {
  if (!state.meta) return;
  const truth = truthLabel();
  const showToggle = mismatch();
  if (!showToggle) state.explainMode = "pred";
  $("#explain-toggle").hidden = !showToggle;
  $$("#explain-toggle button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.explain === state.explainMode)));
  $("#ramp").hidden = !state.result;
  for (const m of state.meta.models) {
    const el = finalEl(m.code);
    if (!el) continue;
    const r = resultFor(m.code);
    const reading = $(".final__reading", el);
    if (!r) {
      el.dataset.empty = "true";
      el.dataset.verdict = "none";
      reading.innerHTML = state.busy ? ""
        : `<span class="final__prompt">${esc(t(state.source === "upload" ? "insp.emptyUpload" : "insp.emptySample"))}</span>`;
      $(".final__conf b", el).textContent = "";
      $(".final__conf small", el).textContent = "";
      $(".alts", el).innerHTML = "";
      continue;
    }
    const [pred, p] = r.top[0];
    el.dataset.empty = "false";
    reading.innerHTML = readingHTML(pred);
    $(".final__conf b", el).textContent = conf(p);
    $(".final__conf small", el).textContent = t("final.conf");
    const verdict = truth == null ? "none" : (pred === truth ? "right" : "wrong");
    el.dataset.verdict = verdict;
    $(".final__mark use", el).setAttribute("href", verdict === "wrong" ? "#i-cross" : "#i-check");
    $(".final__mark .sr-only", el).textContent = verdict === "none" ? "" : t(`line.${verdict}`);
    // the runners-up, each rank set a size smaller, as on an acuity chart
    $(".alts", el).innerHTML = r.top.slice(1).map(([cls, q], i) => `
      <li style="--r:${i};--n:${i + 2}"${cls === truth ? ' data-truth="true"' : ""}>
        <span class="alt__rank num">${i + 2}</span>
        <img src="/api/class/${cls}/example" alt="" width="32" height="32">
        <span class="alt__name" title="${esc(className(cls))}">${readingHTML(cls)}</span>
        <span class="alt__truth">${cls === truth ? `<svg aria-hidden="true"><use href="#i-check"/></svg><span class="sr-only">${esc(t("gt.term"))}</span>` : ""}</span>
        <span class="alt__pct num">${conf(q)}</span>
      </li>`).join("");
  }
  fitReadings();
  if (animate) {
    $$(".final").forEach((c) => { c.dataset.phase = "reset"; });
    void document.body.offsetHeight;          // commit the reset before the readings come in
    requestAnimationFrame(() => $$(".final").forEach((c) => { c.dataset.phase = "in"; }));
  }
}
function setBusy(on) {
  state.busy = on;
  $$(".final").forEach((c) => { if (on) c.dataset.phase = "busy"; else if (c.dataset.phase === "busy") c.dataset.phase = "in"; });
  for (const id of ["#next-btn", "#crop-run", "#crop-whole"]) {
    const b = $(id);
    b.disabled = on;
    b.setAttribute("aria-busy", String(on));
  }
}

// ------------------------------------------------------------------ grad-cam drawing
function clearCanvas(c) {
  c.getContext("2d").clearRect(0, 0, c.width, c.height);
}
function decodeCam(cam) {
  const bin = atob(cam.data);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
function drawCam(canvas, cam, base) {
  const W = canvas.width, H = canvas.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(base, 0, 0, W, H);
  // the input, desaturated and lifted so the steps read on top of it
  const img = ctx.getImageData(0, 0, W, H);
  const d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    const g = 0.3 * d[i] + 0.59 * d[i + 1] + 0.11 * d[i + 2];
    const v = 0.45 * g + 0.55 * 236;
    d[i] = d[i + 1] = d[i + 2] = v;
  }
  ctx.putImageData(img, 0, 0);
  if (cam.empty) return;
  const vals = decodeCam(cam);
  const off = document.createElement("canvas");
  off.width = cam.w; off.height = cam.h;
  const octx = off.getContext("2d");
  const heat = octx.createImageData(cam.w, cam.h);
  for (let i = 0; i < vals.length; i++) {
    const v = vals[i] / 255;
    if (v < CAM_FLOOR) continue;
    const step = Math.min(RAMP.length - 1, Math.floor(((v - CAM_FLOOR) / (1 - CAM_FLOOR)) * RAMP.length));
    const [r, g, b] = RAMP[step];
    heat.data.set([r, g, b, 205], i * 4);
  }
  octx.putImageData(heat, 0, 0);
  ctx.drawImage(off, 0, 0, W, H);
}

// ------------------------------------------------------------------ grad-cam per model
// The predicted-class maps arrive with the reading; true-class maps are fetched on request.
async function loadCams() {
  const token = ++state.camToken;
  const truth = truthLabel();
  for (const m of state.meta?.models ?? []) {
    const el = finalEl(m.code);
    const r = resultFor(m.code);
    if (!el) continue;
    if (!r || !state.viewImg) {
      $(".cams", el).innerHTML = "";
      continue;
    }
    if (state.explainMode !== "truth" || !mismatch()) {
      drawCams(el, { target: r.target, cams: r.cams });
      continue;
    }
    const key = `${state.result.input_id}|${m.code}|${truth}`;
    if (state.camCache.has(key)) { drawCams(el, state.camCache.get(key)); continue; }
    $(".cams", el).style.setProperty("--k", m.stage_layers.length);
    $(".cams", el).innerHTML = m.stage_layers.map(() =>
      `<figure><span class="skeleton" style="aspect-ratio:1"></span><figcaption>&nbsp;</figcaption></figure>`).join("");
    api("/api/explain", { input_id: state.result.input_id, model: m.code, class: truth })
      .then((data) => {
        state.camCache.set(key, data);
        if (token === state.camToken) drawCams(el, data);
      })
      .catch((err) => {
        if (token === state.camToken) $(".cams", el).innerHTML = `<p class="notice notice--error">${esc(err.message)}</p>`;
      });
  }
}
function drawCams(el, data) {
  const box = $(".cams", el);
  box.style.setProperty("--k", data.cams.length);
  box.innerHTML = data.cams.map((c) => `
    <figure>
      <div class="cam"><canvas width="96" height="96"></canvas>${c.empty ? `<span class="cam__empty">${esc(t("insp.camEmpty"))}</span>` : ""}</div>
      <figcaption><span>${esc(layerName(c.layer))}</span><span class="num">${c.h}×${c.w}</span></figcaption>
    </figure>`).join("");
  $$("canvas", box).forEach((cv, i) => drawCam(cv, data.cams[i], state.viewImg));
}

// ------------------------------------------------------------------ plate, input, truth
function renderPlate() {
  const info = state.result?.input;
  const pic = $("#plate-pic");
  if (!info || info.source === "upload") return;
  const img = $("#plate-img");
  const src = `/api/image/${info.source}/${info.index}`;
  if (img.getAttribute("src") !== src) img.src = src;
  img.alt = className(info.label);
  pic.hidden = false;
  $("#plate-empty").hidden = true;
  sizePlate();
  renderPlateCaption();
}
function sizePlate() {
  const info = state.result?.input;
  if (!info || info.source === "upload" || !info.width) return;
  const frame = $("#plate-frame");
  const fw = frame.clientWidth - 24, fh = frame.clientHeight - 24;   // inside the 0.75rem padding
  let s = Math.min(fw / info.width, fh / info.height);
  if (s > 2) s = Math.floor(s);            // whole-pixel upscale keeps the plate crisp
  const pic = $("#plate-pic");
  pic.style.width = `${Math.round(info.width * s)}px`;
  pic.style.height = `${Math.round(info.height * s)}px`;
  const [x1, y1, x2, y2] = info.crop;
  Object.assign($("#plate-roi").style, {
    left: `${(x1 / info.width) * 100}%`, top: `${(y1 / info.height) * 100}%`,
    width: `${((x2 - x1) / info.width) * 100}%`, height: `${((y2 - y1) / info.height) * 100}%`,
  });
}
function renderPlateCaption() {
  const info = state.result?.input;
  if (!info || info.source === "upload" || !info.width) { $("#plate-size").textContent = "—"; return; }
  $("#plate-size").textContent = t("plate.size", { w: info.width, h: info.height });
}
function drawInput() {
  const c = $("#input-canvas");
  const ctx = c.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, 48, 48);
  if (state.viewImg) ctx.drawImage(state.viewImg, 0, 0, 48, 48);
}
function renderTruth() {
  const info = state.result?.input;
  const box = $("#truth");
  const label = info?.label;
  const pick = $("#truth-pick");
  pick.hidden = state.source !== "upload";
  const body = $("#truth-body");
  const term = `<span class="truth__term">${esc(t("gt.term"))}</span> `;
  if (!info) {
    box.dataset.known = "false";
    body.innerHTML = `<p class="truth__name">${term}—</p>`;
    return;
  }
  if (label == null) {
    box.dataset.known = "false";
    body.innerHTML = `<p class="truth__name">${term}${esc(t("gt.unknown"))}</p><p class="truth__meta">${esc(t("gt.unknownNote"))}</p>`;
    return;
  }
  box.dataset.known = "true";
  const lines = [t("gt.class", { id: pad2(label), family: familyName(label) })];
  if (info.source === "belgium" && info.belgium_code) lines.push(t("gt.belgium", { code: info.belgium_code }));
  if (info.file) lines.push(info.file);
  body.innerHTML = `
    <p class="truth__name">${term}${esc(className(label))}</p>
    <img class="truth__example" src="/api/class/${label}/example" alt="" width="56" height="56">
    <p class="truth__meta">${lines.map(esc).join("<br>")}</p>`;
}

// ------------------------------------------------------------------ results
// wait for load, not decode(): a page that is not being painted can hold decode() back
const loaded = (img, src) => new Promise((ok) => {
  img.onload = () => ok(true);
  img.onerror = () => ok(false);
  img.src = src;
});
async function showResult(res) {
  const img = new Image();
  await loaded(img, res.model_view);
  state.result = res;
  state.viewImg = img;
  state.camCache.clear();
  $("#bench-error").hidden = true;
  drawInput();
  renderPlate();
  renderTruth();
  renderFinals(true);
  loadCams();
}
function showError(msg) {
  const el = $("#bench-error");
  el.textContent = msg;
  el.hidden = false;
}
const failMessage = (err) => (err.network ? err.message : t("err.predict", { msg: err.message }));
async function runSample(i) {
  const s = state.samples[i];
  if (!s || state.busy) return;
  setBusy(true);
  renderFinals(false);
  try {
    const res = await api("/api/predict", { sample: { source: s.source, index: s.index } });
    state.cursor = i;               // the strip moves only once the reading is in
    $$(".thumb").forEach((b, j) => b.setAttribute("aria-current", String(j === i)));
    await showResult(res);
  } catch (err) {
    showError(failMessage(err));
  } finally {
    setBusy(false);
  }
}
async function next() {
  if (state.busy || state.source === "upload") return;
  if (state.cursor + 1 < state.samples.length) return runSample(state.cursor + 1);
  state.seed += 1;
  await loadSamples(false);
  if (state.samples.length) runSample(0);
}

// ------------------------------------------------------------------ sample strip
async function loadSamples(runFirst) {
  const q = new URLSearchParams({ source: state.source, count: STRIP_COUNT, seed: state.seed, filter: state.filter });
  if (state.cls !== "") q.set("class", state.cls);
  let data;
  try {
    data = await api(`/api/samples?${q}`);
  } catch (err) {
    showError(err.message);
    return;
  }
  state.samples = data.items;
  state.total = data.total;
  state.cursor = -1;
  const available = state.status?.datasets?.[state.source] ?? 0;
  state.stripState = data.pending ? "pending" : !available ? "missing" : !data.items.length ? "none" : "idle";
  $("#strip").innerHTML = data.items.map((s, i) => `
    <li><button type="button" class="thumb" data-i="${i}" aria-current="false">
      <img src="/api/image/${s.source}/${s.index}?crop=1" alt="" loading="lazy">
    </button></li>`).join("");
  $$(".thumb").forEach((b) => b.addEventListener("click", () => runSample(Number(b.dataset.i))));
  renderThumbLabels();
  renderStripCount();
  renderStripNotice();
  if (runFirst && data.items.length) runSample(0);
}
function renderThumbLabels() {
  $$(".thumb").forEach((b) => {
    const s = state.samples[Number(b.dataset.i)];
    if (s) b.setAttribute("aria-label", t("strip.item", { index: s.index, id: s.label }) + ` · ${className(s.label)}`);
  });
}
function renderStripCount() {
  const filtered = state.filter !== "all" || state.cls !== "";
  $("#strip-count").textContent = state.samples.length
    ? t(filtered ? "strip.countFiltered" : "strip.count", { shown: state.samples.length, total: nf(state.total) })
    : "";
}
function renderStripNotice() {
  const el = $("#strip-notice");
  const ev = state.status?.evaluation || {};
  const msg = { pending: t("strip.pending", { done: ev.done ?? 0, total: ev.total ?? 0 }),
    none: t("strip.none"), missing: t("strip.missing") }[state.stripState];
  el.textContent = msg || "";
  el.hidden = !msg;
}

// ------------------------------------------------------------------ source switching
function setSource(src) {
  if (src === state.source && state.meta) return;
  state.source = src;
  $$(".source").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.source === src)));
  const up = src === "upload";
  $("#sample-view").hidden = up;
  $("#upload-view").hidden = !up;
  $("#query").hidden = up;
  $("#strip-wrap").hidden = up;
  $("#next-btn").hidden = up;
  $("#bench-error").hidden = true;
  state.result = null;
  state.viewImg = null;
  state.camCache.clear();
  drawInput();
  $("#plate-pic").hidden = true;
  $("#plate-empty").hidden = false;
  $("#plate-size").textContent = "—";
  renderTruth();
  renderFinals(false);
  loadCams();
  if (!up) { state.cls = ""; buildClassSelects(); loadSamples(true); }
  else showUploadStage();
}

// ------------------------------------------------------------------ upload + crop
function showUploadStage() {
  const has = !!state.upload;
  $("#dropzone").hidden = has;
  $("#cropper").hidden = !has;
  if (has) layoutCrop();
}
async function readFile(file) {
  if (!file || !file.type.startsWith("image/")) { showError(t("upload.bad")); return; }
  const url = URL.createObjectURL(file);
  const img = new Image();
  if (!(await loaded(img, url))) { URL.revokeObjectURL(url); showError(t("upload.bad")); return; }
  let { naturalWidth: w, naturalHeight: h } = img;
  const origW = w, origH = h;
  let src;
  const scale = Math.min(1, MAX_UPLOAD_SIDE / Math.max(w, h));
  const c = document.createElement("canvas");
  w = Math.round(w * scale); h = Math.round(h * scale);
  c.width = w; c.height = h;
  c.getContext("2d").drawImage(img, 0, 0, w, h);
  src = c.toDataURL(scale < 1 ? "image/jpeg" : "image/png", 0.92);
  URL.revokeObjectURL(url);
  const side = Math.round(Math.min(w, h) * (Math.min(w, h) < 160 ? 1 : 0.7));
  const x1 = Math.round((w - side) / 2), y1 = Math.round((h - side) / 2);
  state.upload = { src, w, h, origW, origH, name: file.name || "pasted image", box: [x1, y1, x1 + side, y1 + side] };
  $("#bench-error").hidden = true;
  const ci = $("#crop-img");
  ci.hidden = false;
  await loaded(ci, src);
  if (state.source !== "upload") setSource("upload");
  showUploadStage();
  renderCropCaption();
}
function layoutCrop() {
  const u = state.upload;
  const img = $("#crop-img");
  const room = $("#cropper").clientWidth;
  if (!u || !room) return;
  // fit the photo to the bench: up to 18rem tall, upscaled by whole pixels when small
  const maxH = 18 * parseFloat(getComputedStyle(document.documentElement).fontSize);
  let fit = Math.min(room / u.w, maxH / u.h);
  if (fit > 2) fit = Math.floor(fit);
  img.style.width = `${Math.round(u.w * fit)}px`;
  img.style.height = `${Math.round(u.h * fit)}px`;
  const k = Math.round(u.w * fit) / u.w;
  const [x1, y1, x2, y2] = u.box;
  Object.assign($("#crop-box").style, {
    left: `${x1 * k}px`, top: `${y1 * k}px`, width: `${(x2 - x1) * k}px`, height: `${(y2 - y1) * k}px`,
  });
}
function renderCropCaption() {
  const u = state.upload;
  if (!u) return;
  const [x1, y1, x2, y2] = u.box;
  let s = `${u.w}×${u.h} px · ${x1},${y1} → ${x2},${y2} (${x2 - x1}×${y2 - y1})`;
  if (u.origW !== u.w) s += ` · ${t("upload.scaled", { w: u.origW, h: u.origH })}`;
  $("#crop-size").textContent = s;
}
function setBox(box) {
  const u = state.upload;
  const min = Math.max(8, Math.round(Math.min(u.w, u.h) * 0.02));
  let [x1, y1, x2, y2] = box.map(Math.round);
  x1 = Math.max(0, Math.min(x1, u.w - min)); y1 = Math.max(0, Math.min(y1, u.h - min));
  x2 = Math.max(x1 + min, Math.min(x2, u.w)); y2 = Math.max(y1 + min, Math.min(y2, u.h));
  u.box = [x1, y1, x2, y2];
  layoutCrop();
  renderCropCaption();
}
function bindCropper() {
  const boxEl = $("#crop-box");
  let drag = null;
  boxEl.addEventListener("pointerdown", (e) => {
    const u = state.upload;
    if (!u) return;
    e.preventDefault();
    boxEl.setPointerCapture(e.pointerId);
    const k = parseFloat($("#crop-img").style.width) / u.w;
    drag = { h: e.target.dataset.h || "move", x: e.clientX, y: e.clientY, box: [...u.box], k };
  });
  boxEl.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dx = (e.clientX - drag.x) / drag.k, dy = (e.clientY - drag.y) / drag.k;
    let [x1, y1, x2, y2] = drag.box;
    const u = state.upload;
    if (drag.h === "move") {
      const w = x2 - x1, h = y2 - y1;
      x1 = Math.max(0, Math.min(x1 + dx, u.w - w)); y1 = Math.max(0, Math.min(y1 + dy, u.h - h));
      x2 = x1 + w; y2 = y1 + h;
    } else {
      if (drag.h.includes("w")) x1 += dx; else x2 += dx;
      if (drag.h.includes("n")) y1 += dy; else y2 += dy;
    }
    setBox([x1, y1, x2, y2]);
  });
  const end = () => { drag = null; };
  boxEl.addEventListener("pointerup", end);
  boxEl.addEventListener("pointercancel", end);
  boxEl.addEventListener("keydown", (e) => {
    const u = state.upload;
    if (!u) return;
    const step = Math.max(1, Math.round(Math.min(u.w, u.h) / 50));
    const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    if (!d) { if (e.key === "Enter") runUpload(); return; }
    e.preventDefault();
    e.stopPropagation();
    const [x1, y1, x2, y2] = u.box;
    if (e.shiftKey) setBox([x1, y1, x2 + d[0], y2 + d[1]]);      // shift + arrows resizes
    else {
      const dx = Math.max(-x1, Math.min(d[0], u.w - x2)), dy = Math.max(-y1, Math.min(d[1], u.h - y2));
      setBox([x1 + dx, y1 + dy, x2 + dx, y2 + dy]);
    }
  });
  window.addEventListener("resize", () => { layoutCrop(); sizePlate(); fitReadings(); });
}
async function runUpload(whole = false) {
  const u = state.upload;
  if (!u || state.busy) return;
  if (whole) setBox([0, 0, u.w, u.h]);
  setBusy(true);
  renderFinals(false);
  const label = $("#truth-select").value;
  try {
    const res = await api("/api/predict", { image: u.src, crop: u.box, label: label === "" ? null : Number(label), name: u.name });
    await showResult(res);
  } catch (err) {
    showError(failMessage(err));
  } finally {
    setBusy(false);
  }
}

// ------------------------------------------------------------------ wiring
function bindUI() {
  $$(".lang button").forEach((b) => b.addEventListener("click", () => setLang(b.dataset.lang)));
  $$(".source").forEach((b) => b.addEventListener("click", () => setSource(b.dataset.source)));
  $("#next-btn").addEventListener("click", next);
  $("#filter-select").addEventListener("change", (e) => { state.filter = e.target.value; state.seed += 1; loadSamples(true); });
  $("#class-select").addEventListener("change", (e) => { state.cls = e.target.value; state.seed += 1; loadSamples(true); });
  $$("#explain-toggle button").forEach((b) => b.addEventListener("click", () => {
    if (b.disabled || state.explainMode === b.dataset.explain) return;
    state.explainMode = b.dataset.explain;
    $$("#explain-toggle button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    loadCams();
  }));
  // upload
  const fileInput = $("#file-input");
  fileInput.addEventListener("change", () => { readFile(fileInput.files[0]); fileInput.value = ""; });
  const dz = $("#dropzone");
  for (const ev of ["dragenter", "dragover"]) dz.addEventListener(ev, (e) => { e.preventDefault(); dz.dataset.over = "true"; });
  for (const ev of ["dragleave", "drop"]) dz.addEventListener(ev, () => { dz.dataset.over = "false"; });
  dz.addEventListener("drop", (e) => { e.preventDefault(); readFile(e.dataTransfer.files[0]); });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) readFile(e.dataTransfer.files[0]); });
  window.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) readFile(item.getAsFile());
  });
  $("#crop-run").addEventListener("click", () => runUpload(false));
  $("#crop-whole").addEventListener("click", () => runUpload(true));
  $("#crop-img").addEventListener("load", layoutCrop);
  $("#truth-select").addEventListener("change", (e) => {
    if (!state.result || state.result.input.source !== "upload") return;
    state.result.input.label = e.target.value === "" ? null : Number(e.target.value);
    renderTruth();
    renderFinals(false);
    loadCams();
  });
  bindCropper();
  // keyboard: N next sign, L language
  document.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target instanceof Element && e.target.closest("input, select, textarea, #crop-box")) return;
    const k = e.key.toLowerCase();
    if (k === "n") { e.preventDefault(); next(); }
    else if (k === "l") { e.preventDefault(); setLang(state.lang === "en" ? "zh" : "en"); }
  });
}

async function boot() {
  try {
    state.meta = await api("/api/meta");
  } catch {
    renderStatus();
    return;
  }
  state.status = state.meta.status;
  buildFinals();
  applyLang();
  await loadSamples(true);
}

// the legend is drawn from the same ramp the heat-maps use
$$(".ramp i").forEach((el, i) => el.style.setProperty("--c", `rgb(${RAMP[i].join(" ")})`));
bindUI();
applyLang();
document.fonts?.ready.then(() => fitReadings());
boot().finally(() => setTimeout(pollStatus, 1500));
