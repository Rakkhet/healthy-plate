"use strict";

const GROUPS = [
  { key: "vegetable", th: "ผัก", color: "var(--veg)" },
  { key: "carb", th: "ข้าว-แป้ง", color: "var(--carb)" },
  { key: "protein", th: "โปรตีน", color: "var(--protein)" },
  { key: "fruit", th: "ผลไม้", color: "var(--fruit)" },
  { key: "other", th: "อื่น ๆ", color: "var(--other)" },
];
const CORE = GROUPS.slice(0, 3);
const TARGET = { vegetable: 0.5, carb: 0.25, protein: 0.25 };
const STAT_ID = { vegetable: "statVeg", carb: "statCarb", protein: "statProtein" };
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const $ = (id) => document.getElementById(id);
const state = { file: null, photoUrl: null, standard: "thai", result: null, showMask: true, shownShares: { ...TARGET } };

/* ---------------- plate drawing ---------------- */
const SVGNS = "http://www.w3.org/2000/svg";
function el(name, attrs = {}) {
  const n = document.createElementNS(SVGNS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
}
function wedgePath(cx, cy, r, a0, a1) {
  if (a1 - a0 >= Math.PI * 2 - 1e-6) {
    return `M${cx - r},${cy}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0`;
  }
  const x0 = cx + r * Math.cos(a0), y0 = cy + r * Math.sin(a0);
  const x1 = cx + r * Math.cos(a1), y1 = cy + r * Math.sin(a1);
  const large = a1 - a0 > Math.PI ? 1 : 0;
  return `M${cx},${cy}L${x0},${y0}A${r},${r} 0 ${large},1 ${x1},${y1}Z`;
}
function drawPlate(svg, shares, { labels = true } = {}) {
  svg.replaceChildren();
  svg.append(el("circle", { cx: 100, cy: 100, r: 97, class: "rim" }));
  svg.append(el("circle", { cx: 100, cy: 100, r: 82, class: "well" }));
  const total = CORE.reduce((s, g) => s + (shares[g.key] || 0), 0);
  if (total <= 0) {
    const t = el("text", { x: 100, y: 104, class: "empty-label" });
    t.textContent = "ไม่พบอาหารหลัก";
    svg.append(t);
    return;
  }
  let a = -Math.PI / 2;
  for (const g of CORE) {
    const s = (shares[g.key] || 0) / total;
    if (s <= 0.0005) continue;
    const a1 = a + s * Math.PI * 2;
    svg.append(el("path", { d: wedgePath(100, 100, 76, a, a1), class: "wedge", fill: g.color }));
    if (labels && s >= 0.09) {
      const mid = (a + a1) / 2;
      const t = el("text", { x: 100 + 47 * Math.cos(mid), y: 100 + 47 * Math.sin(mid), class: "wedge-label" });
      t.textContent = `${Math.round(s * 100)}%`;
      svg.append(t);
    }
    a = a1;
  }
}
function animatePlate(svg, from, to, ms = 750, { labels = true } = {}) {
  if (reduceMotion) { drawPlate(svg, to, { labels }); return; }
  const t0 = performance.now();
  const ease = (t) => 1 - Math.pow(1 - t, 3);
  const step = (now) => {
    const t = Math.min(1, (now - t0) / ms), e = ease(t);
    const mix = {};
    for (const g of CORE) mix[g.key] = from[g.key] + (to[g.key] - from[g.key]) * e;
    drawPlate(svg, mix, { labels: labels && t === 1 });
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/* ---------------- small helpers ---------------- */
function pct(x) { return `${Math.round(x * 100)}%`; }
function setStep(n) {
  for (const li of $("steps").children) li.classList.toggle("is-on", Number(li.dataset.step) <= n);
}
function renderLegend() {
  $("legend").replaceChildren(...GROUPS.map((g) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="dot" style="background:${g.color}"></span>${g.th}`;
    return li;
  }));
}
function renderStats(shares, target, scorable = true) {
  for (const g of CORE) {
    const v = shares[g.key] || 0, t = target[g.key];
    $(STAT_ID[g.key]).innerHTML = `${Math.round(v * 100)}<em>%</em>`;
    const d = Math.round((v - t) * 100);
    // the gap to the target, shown only when it matters (same 7-point tolerance as the advice)
    const gap = scorable && Math.abs(v - t) >= 0.07
      ? `<span class="gap ${d > 0 ? "up" : "down"}">${d > 0 ? "เกิน" : "ขาด"} ${Math.abs(d)}%</span>` : "";
    $(STAT_ID[g.key] + "T").innerHTML = `เป้า ${pct(t)}${gap}`;
  }
}
function renderShares(shares, foodShares, target, standard) {
  const rows = CORE.map((g) =>
    `<li><i class="vbar" style="background:${g.color}"></i><div><b>${Math.round((shares[g.key] || 0) * 100)}<em>%</em></b>
      <span>${g.th} (เป้า ${pct(target[g.key])})</span></div></li>`);
  const aside = GROUPS.slice(3).filter((g) => (foodShares[g.key] || 0) > 0.005).map((g) =>
    `<li class="aside"><i class="vbar" style="background:${g.color}"></i><div><b>${pct(foodShares[g.key])}</b>
      <span>${g.th} ไม่นับในสูตร${standard === "harvard" && g.key === "fruit" ? " (Harvard นับรวมกับผัก)" : ""}</span></div></li>`);
  $("shares").innerHTML = rows.join("") + aside.join("");
}
const TONE = { vegetable: "veg", carb: "carb", protein: "protein", fruit: "fruit", other: "other" };
function renderAdvice(items, scorable) {
  const todo = items.filter((t) => t.kind === "add" || t.kind === "cut").length;
  $("advice").replaceChildren(...items.map((t, i) => {
    const li = document.createElement("li");
    li.className = "advice-row" + (i === 0 && todo > 0 ? " is-first" : "");
    li.innerHTML = `<span class="advice-icon tone-${TONE[t.group] || "other"}"></span>
      <div><b></b>${t.want != null ? `<small>มี ${t.have}% ควรมี ${t.want}%</small>` : ""}<p></p></div>`;
    li.querySelector("b").textContent = t.title;
    li.querySelector("p").textContent = t.detail;
    return li;
  }));
  $("adviceCount").textContent = !scorable ? "ลองใหม่อีกครั้ง"
    : todo > 1 ? "เริ่มจากข้อแรกก่อน" : todo === 1 ? "ปรับแค่ข้อเดียว" : "ไม่ต้องปรับอะไร";
}

/* ---------------- photo input ---------------- */
function showPhoto(url) {
  $("shotEmpty").hidden = true;
  $("photo").hidden = false;
  $("photo").src = url;
  $("dropEmpty").hidden = true;
  $("dropThumb").hidden = false;
  $("thumb").src = url;
  $("drop").classList.add("has-photo");
}
function takeFile(file, sampleBtn = null) {
  if (!file) return;
  if (!file.type.startsWith("image/")) { showError("ไฟล์นี้ไม่ใช่รูปภาพ เลือกไฟล์ JPG หรือ PNG"); return; }
  for (const b of document.querySelectorAll(".tile")) b.setAttribute("aria-pressed", String(b === sampleBtn));
  if (state.photoUrl) URL.revokeObjectURL(state.photoUrl);
  state.file = file;
  state.photoUrl = URL.createObjectURL(file);
  showPhoto(state.photoUrl);
  analyze(true);
}

/* ---------------- API ---------------- */
async function analyze(save) {
  if (!state.file) return;
  $("error").hidden = true;
  $("busy").hidden = false;
  setStep(2);
  const fd = new FormData();
  fd.append("image", state.file);
  fd.append("standard", state.standard);
  fd.append("save", save ? "1" : "0");
  try {
    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `วิเคราะห์ไม่สำเร็จ (HTTP ${res.status})`);
    state.result = data;
    renderResult(data);
    setStep(3);
    if (save) loadHistory();
  } catch (err) {
    setStep(1);
    showError(err.message.includes("Failed to fetch")
      ? "ติดต่อเซิร์ฟเวอร์ไม่ได้ ตรวจว่า api/app.py ยังทำงานอยู่" : err.message);
  } finally {
    $("busy").hidden = true;
  }
}
function showError(msg) {
  $("error").textContent = msg;
  $("error").hidden = false;
}

/* ---------------- result ---------------- */
const VERDICT = {
  A: "สัดส่วนดีมาก ใกล้จานสุขภาพแล้ว",
  B: "ใกล้แล้ว ปรับอีกนิดเดียว",
  C: "ยังห่างจากเป้าพอสมควร",
  D: "ยังไม่สมดุล ลองปรับตามคำแนะนำ",
};
const UNSCORABLE = {
  no_food: "ไม่พบอาหารในรูปนี้",
  no_core_food: "ไม่พบผัก ข้าว-แป้ง หรือโปรตีน จึงให้คะแนนไม่ได้",
  mostly_other: "จานนี้ส่วนใหญ่แยกกลุ่มอาหารไม่ได้ จึงไม่ให้คะแนน 2:1:1",
  too_little_food: "เห็นอาหารเล็กเกินไป ลองถ่ายใกล้ขึ้น",
};

function showOverlay() {
  if (!state.result) return;
  $("photo").src = state.showMask ? state.result.overlay_png : state.photoUrl;
  $("legend").hidden = !state.showMask;
  $("maskToggle").setAttribute("aria-pressed", String(state.showMask));
  $("maskToggle").setAttribute("aria-label", state.showMask ? "ซ่อนสีกลุ่มอาหาร" : "แสดงสีกลุ่มอาหาร");
  $("shotTitle").textContent = state.showMask ? "สีแบ่งกลุ่มอาหาร" : "รูปต้นฉบับ";
}

function renderResult(r) {
  const scorable = r.scorable !== false;
  const target = r.target || TARGET;

  $("resultKicker").textContent = scorable ? `คะแนน ${r.score} จาก 100` : "ให้คะแนนจานนี้ไม่ได้";
  $("verdict").textContent = !r.food_px ? "ไม่พบอาหารในรูปนี้"
    : scorable ? VERDICT[r.grade] : (UNSCORABLE[r.unscorable_reason] || UNSCORABLE.no_core_food);

  renderStats(r.shares, target, scorable);

  $("shotCap").hidden = false;
  $("maskToggle").hidden = false;
  showOverlay();

  $("scoreNum").textContent = scorable ? r.score : "–";
  $("grade").textContent = scorable ? r.grade : "–";
  $("grade").dataset.g = scorable ? r.grade : "";
  $("fill").textContent = r.plate && r.plate.found && r.plate_fill != null ? pct(r.plate_fill) : "–";

  const bits = [r.engine === "yolo" ? "แยกด้วยโมเดล YOLO26-seg" : "แยกด้วยสี (โหมดสำรอง)"];
  bits.push(r.plate && r.plate.found ? "พบขอบจาน" : "หาขอบจานไม่เจอ");
  const t = r.timing_ms || {};
  bits.push(`${(t.plate || 0) + (t.segment || 0) + (t.score_render || 0)} ms`);
  $("meta").textContent = bits.join(", ");

  $("planTitle").textContent = "จานของคุณเทียบกับเป้าหมาย";
  renderShares(r.shares, r.food_shares || {}, target, r.standard);
  // the big plate runs off the panel edge, so its numbers would be cut; the list beside it shows them
  animatePlate($("yourPlate"), state.shownShares, r.shares, 750, { labels: false });
  state.shownShares = { ...r.shares };
  $("yourPlate").setAttribute("aria-label",
    `จานของคุณ ผัก ${pct(r.shares.vegetable)} ข้าว-แป้ง ${pct(r.shares.carb)} โปรตีน ${pct(r.shares.protein)}`);
  drawPlate($("targetPlate"), target, { labels: false });
  renderAdvice(r.advice_items, scorable);

  for (const b of document.querySelectorAll(".standard button")) {
    b.setAttribute("aria-checked", String(b.dataset.std === r.standard));
  }
}

/* ---------------- history ---------------- */
function fmtDate(iso) {
  const d = new Date(iso);
  return d.toLocaleDateString("th-TH", { weekday: "short", day: "numeric", month: "short" }) +
    " " + d.toLocaleTimeString("th-TH", { hour: "2-digit", minute: "2-digit" });
}
async function loadHistory() {
  try {
    const [h, s] = await Promise.all([
      fetch("/api/history?limit=24").then((r) => r.json()),
      fetch("/api/summary?days=7").then((r) => r.json()),
    ]);
    if (s.meals) {
      const a = s.avg_shares;
      $("week").textContent = `${s.meals} มื้อ คะแนนเฉลี่ย ${s.avg_score} · ผัก ${pct(a.vegetable)} ` +
        `ข้าว-แป้ง ${pct(a.carb)} โปรตีน ${pct(a.protein)} (เป้า 50/25/25)` +
        (s.unscorable ? ` · ไม่นับ ${s.unscorable} มื้อที่ให้คะแนนไม่ได้` : "");
    } else if (s.unscorable) {
      $("week").textContent = `บันทึกไว้ ${s.unscorable} มื้อ แต่ยังไม่มีมื้อที่ให้คะแนน 2:1:1 ได้`;
    } else {
      $("week").textContent = "ยังไม่มีมื้อที่บันทึกไว้ ถ่ายจานแรกเพื่อเริ่มดูแนวโน้ม";
    }
    if (!h.meals.length) {
      const li = document.createElement("li");
      li.className = "meals-empty";
      li.textContent = "มื้อที่ตรวจแล้วจะเก็บไว้ที่นี่";
      $("meals").replaceChildren(li);
      return;
    }
    $("meals").replaceChildren(...h.meals.map((m) => {
      const li = document.createElement("li");
      li.className = "meal";
      const sc = m.scorable === false ? "–" : m.score;
      li.innerHTML = `<img src="${m.thumb || ""}" alt="มื้อเมื่อ ${fmtDate(m.created_at)} คะแนน ${sc}">
        <div class="meal-score"><b>${sc}<small>/100</small></b><time datetime="${m.created_at}">${fmtDate(m.created_at)}</time></div>
        <button class="meal-del" type="button" aria-label="ลบมื้อนี้" data-id="${m.id}">×</button>`;
      return li;
    }));
  } catch {
    $("week").textContent = "โหลดประวัติไม่ได้";
  }
}

/* ---------------- wiring ---------------- */
function init() {
  renderLegend();
  drawPlate($("targetIntro"), TARGET);
  drawPlate($("targetPlate"), TARGET, { labels: false });
  drawPlate($("yourPlate"), TARGET, { labels: false });
  renderShares(TARGET, {}, TARGET, "thai");

  // fill the frame like a food photo, but never crop a portrait or very wide photo (food could be cut off)
  $("photo").addEventListener("load", () => {
    const img = $("photo"), ratio = img.naturalWidth / img.naturalHeight;
    $("shot").classList.toggle("is-contain", ratio < 1.35 || ratio > 1.9);
  });
  $("file").addEventListener("change", (e) => takeFile(e.target.files[0]));
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("is-over"); }));
  drop.addEventListener("drop", (e) => takeFile(e.dataTransfer.files[0]));
  window.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) takeFile(item.getAsFile());
  });

  $("samples").addEventListener("click", async (e) => {
    const btn = e.target.closest("button[data-src]");
    if (!btn) return;
    const blob = await fetch(btn.dataset.src).then((r) => r.blob());
    takeFile(new File([blob], btn.dataset.src.split("/").pop(), { type: blob.type || "image/jpeg" }), btn);
  });
  $("maskToggle").addEventListener("click", () => { state.showMask = !state.showMask; showOverlay(); });
  for (const b of document.querySelectorAll(".standard button")) {
    b.addEventListener("click", () => {
      if (state.standard === b.dataset.std) return;
      state.standard = b.dataset.std;
      for (const x of document.querySelectorAll(".standard button")) x.setAttribute("aria-checked", String(x === b));
      if (state.file) analyze(false);  // re-score the same photo; history keeps the first save
    });
  }
  $("meals").addEventListener("click", async (e) => {
    const btn = e.target.closest(".meal-del");
    if (!btn) return;
    await fetch(`/api/history/${btn.dataset.id}`, { method: "DELETE" });
    loadHistory();
  });
  loadHistory();
}
init();
