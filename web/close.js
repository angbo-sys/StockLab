"use strict";
const $ = (id) => document.getElementById(id),
  out = $("output"),
  store = localStorage;

let tab = "sentiment",
  ticket = 0,
  entries = [],
  exported = null,
  sentDay = "",
  sentArchives = [],
  sentState = null,
  lastSentimentData = null,
  activeSection = "all",
  activePoolTab = "focus",
  activeVerifyTab = "auto",
  activeLedgerTab = "g1",
  lastAuctionData = null,
  lastOpeningData = null,
  lastLiveData = null,
  liveTimer = null,
  liveTrading = false,
  chartSeq = 0;

const esc = (x) =>
  String(x ?? "—")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");

const pct = (x) =>
  x == null
    ? "—"
    : `<span class="mono ${x > 0 ? "up" : x < 0 ? "down" : ""}">${x > 0 ? "+" : ""}${Number(x).toFixed(2)}%</span>`;

function stockLink(code, name, extra = "") {
  const c = String(code || "").slice(0, 6);
  if (!/^\d{6}$/.test(c)) return esc((code || "") + (name ? " " + name : ""));
  const cleanName = String(name || "").trim();
  const label =
    cleanName && cleanName !== c
      ? `${esc(cleanName)}<span class="code-tag">${esc(c)}</span>`
      : `<span class="code-tag" style="font-size:12.5px;color:var(--ink)">${esc(c)}</span>`;
  return `<span class="stock-link" data-checkup="${esc(c)}" title="点击唤起 ${esc(c)} 短线五关排雷与量价体检">${label}</span>${extra}`;
}

function badgeify(raw) {
  const txt = String(raw ?? "");
  if (!txt) return "—";
  return txt
    .split(/[｜|]/)
    .map((part) => {
      const s = part.trim();
      if (!s) return "";
      if (
        s.includes("🚨") ||
        s.includes("🗡") ||
        s.includes("🔴") ||
        s.includes("断魂") ||
        s.includes("渣男股") ||
        s.includes("诱多") ||
        s.includes("恶劣") ||
        s.includes("否决") ||
        s.includes("死亡换手") ||
        s.includes("派发")
      )
        return `<span class="pill pill-danger">${esc(s)}</span>`;
      if (s.includes("⚡") || s.includes("🪞") || s.includes("自动熔断") || s.includes("淘汰层"))
        return `<span class="pill pill-purple">${esc(s)}</span>`;
      if (
        s.includes("⚠") ||
        s.includes("🥀") ||
        s.includes("背离") ||
        s.includes("限高") ||
        s.includes("套牢") ||
        s.includes("超买") ||
        s.includes("偷袭")
      )
        return `<span class="pill pill-amber">${esc(s)}</span>`;
      if (
        s.includes("★") ||
        s.includes("🔥") ||
        s.includes("🟢") ||
        s.includes("♻") ||
        s.includes("🚀") ||
        s.includes("站稳均线") ||
        s.includes("封板晋级") ||
        s.includes("超预期") ||
        s.includes("妖股溢价") ||
        s.includes("高容错") ||
        s.includes("合力") ||
        s.includes("优等") ||
        s.includes("真主线") ||
        s.includes("空中加油")
      )
        return `<span class="pill pill-up">${esc(s)}</span>`;
      if (s.includes("🔒") || s.includes("🛡") || s.includes("🌱") || s.includes("锁仓") || s.includes("安全"))
        return `<span class="pill pill-sea">${esc(s)}</span>`;
      return `<span>${esc(s)}</span>`;
    })
    .filter(Boolean)
    .join(" ");
}

function scoreBadge(score) {
  const n = Number(score || 0);
  const cls = n >= 78 ? "pill-up" : n >= 62 ? "pill-sea" : n >= 45 ? "pill-amber" : "pill-danger";
  return `<span class="score-badge ${cls}">${esc(n)}</span>`;
}

const box = (title, body, sec = "", actionHtml = "") =>
  `<div class="box"${sec ? ` data-sec-box="${esc(sec)}"` : ""}><h2><span>${esc(title)}</span>${actionHtml}</h2>${body}</div>`;

const stats = (rows) =>
  '<div class="stats">' +
  rows
    .map(
      ([k, v]) =>
        `<div class="stat"><small>${esc(k)}</small><strong>${v}</strong></div>`,
    )
    .join("") +
  "</div>";

const table = (labels, rows, wrapCols = []) =>
  rows.length
    ? `<div class="scroll"><table><thead><tr>${labels
        .map((x, idx) => `<th${wrapCols.includes(idx) ? ' style="text-align:left"' : ""}>${x}</th>`)
        .join("")}</tr></thead><tbody>${rows
        .map(
          (row) =>
            "<tr>" +
            row
              .map(
                (x, idx) =>
                  `<td${wrapCols.includes(idx) ? ' class="wrap-cell"' : ""}>${x}</td>`,
              )
              .join("") +
            "</tr>",
        )
        .join("")}</tbody></table></div>`
    : '<p class="muted">暂无可用记录</p>';

/* ---------------- Theme Toggle ---------------- */
function applyTheme(mode) {
  const m = mode === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", m);
  store.setItem("lab.theme", m);
  const btn = $("theme-toggle");
  if (btn) btn.textContent = m === "dark" ? "☀ 浅色" : "🌙 深色";
}
applyTheme(store.getItem("lab.theme") || "dark");
if ($("theme-toggle")) {
  $("theme-toggle").onclick = () => {
    const cur = document.documentElement.getAttribute("data-theme");
    applyTheme(cur === "dark" ? "light" : "dark");
  };
}

/* ---------------- Interactive Hover-Crosshair SVG Chart ---------------- */
const CHART_STORE = new Map();

function chart(xs, keys, keyLabels = {}, customPalette = null, compact = false) {
  if (!xs || xs.length < 2) return '<p class="muted">样本点不足</p>';
  const id = "ch_" + ++chartSeq;
  const vbW = compact ? 440 : 835,
    vbH = compact ? 168 : 202,
    x0 = compact ? 38 : 74,
    xEnd = vbW - 10,
    plotW = xEnd - x0,
    y0 = 16,
    plotH = compact ? 124 : 154,
    baseY = y0 + plotH + 4;
  const values = xs.flatMap((row) => keys.map((k) => Number(row[k] ?? 0))),
    lo = Math.min(...values),
    hi = Math.max(...values);
  const y = (x) => y0 + (plotH * (hi - Number(x ?? 0))) / (hi - lo || 1),
    xPos = (j) => x0 + (plotW * j) / (xs.length - 1),
    fmt = (n) => Number(n).toLocaleString("zh-CN", { maximumFractionDigits: compact ? 0 : 2 }),
    palette = customPalette || ["#14b8a6", "#f59e0b", "#64748b"],
    leadColor = palette[0] || "#14b8a6";

  CHART_STORE.set(id, { xs, keys, keyLabels, palette, lo, hi, vbW, x0, plotW, y0, plotH });

  const firstPts = xs.map((r, j) => `${xPos(j).toFixed(1)},${y(r[keys[0]]).toFixed(1)}`).join(" ");
  const areaPts = `${xPos(0).toFixed(1)},${baseY} ${firstPts} ${xPos(xs.length - 1).toFixed(1)},${baseY}`;
  const midIdx = Math.floor(xs.length / 2);

  return (
    `<div class="chart-wrap" data-chart-id="${id}">` +
    `<div class="chart-tip" hidden></div>` +
    `<svg class="chart-svg" viewBox="0 0 ${vbW} ${vbH}" role="img" aria-label="按交易日绘制的历史走势">` +
    `<defs><linearGradient id="grad_${id}" x1="0" y1="0" x2="0" y2="1">` +
    `<stop offset="0%" stop-color="${leadColor}" stop-opacity="0.22"/>` +
    `<stop offset="100%" stop-color="${leadColor}" stop-opacity="0.0"/>` +
    `</linearGradient></defs>` +
    [hi, (hi + lo) / 2, lo]
      .map(
        (v) =>
          `<path stroke="var(--grid-stroke)" stroke-dasharray="3,3" d="M${x0} ${y(v).toFixed(1)}H${xEnd}"/>` +
          `<text x="2" y="${(y(v) + 4).toFixed(1)}" fill="var(--muted)" font-size="11">${fmt(v)}</text>`,
      )
      .join("") +
    `<polygon fill="url(#grad_${id})" points="${areaPts}"/>` +
    keys
      .map(
        (k, i) =>
          `<polyline fill="none" stroke="${palette[i] || "#64748b"}" stroke-width="${i === 0 ? 2.2 : 1.6}" points="${xs
            .map((r, j) => `${xPos(j).toFixed(1)},${y(r[k]).toFixed(1)}`)
            .join(" ")}"/>`,
      )
      .join("") +
    `<line class="ch-cross" x1="0" y1="${y0 - 4}" x2="0" y2="${baseY}" stroke="var(--sea)" stroke-width="1" stroke-dasharray="3,3" visibility="hidden"/>` +
    `<circle class="ch-dot" cx="0" cy="0" r="3.8" fill="var(--sea)" visibility="hidden"/>` +
    `<g font-size="11" fill="var(--muted)">` +
    `<text x="${x0}" y="${vbH - 5}">${esc(String(xs[0].date || "").slice(compact ? 5 : 0))}</text>` +
    `<text x="${xPos(midIdx).toFixed(1)}" text-anchor="middle" y="${vbH - 5}">${esc(String(xs[midIdx].date || "").slice(compact ? 5 : 0))}</text>` +
    `<text x="${xEnd}" text-anchor="end" y="${vbH - 5}">${esc(String(xs.at(-1).date || "").slice(compact ? 5 : 0))}</text>` +
    `</g></svg></div>`
  );
}

function bindInteractiveCharts(root = document) {
  root.querySelectorAll("[data-chart-id]").forEach((wrap) => {
    if (wrap.dataset.bound) return;
    wrap.dataset.bound = "1";
    const meta = CHART_STORE.get(wrap.dataset.chartId);
    if (!meta) return;
    const svg = wrap.querySelector("svg"),
      tip = wrap.querySelector(".chart-tip"),
      cross = wrap.querySelector(".ch-cross"),
      dot = wrap.querySelector(".ch-dot");
    svg.addEventListener("mousemove", (ev) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * meta.vbW;
      const ratio = Math.max(0, Math.min(1, (relX - meta.x0) / meta.plotW));
      const idx = Math.round(ratio * (meta.xs.length - 1));
      const row = meta.xs[idx];
      if (!row) return;
      const cx = meta.x0 + (meta.plotW * idx) / (meta.xs.length - 1);
      const cy = meta.y0 + (meta.plotH * (meta.hi - Number(row[meta.keys[0]] ?? 0))) / (meta.hi - meta.lo || 1);
      cross.setAttribute("x1", cx.toFixed(1));
      cross.setAttribute("x2", cx.toFixed(1));
      cross.setAttribute("visibility", "visible");
      dot.setAttribute("cx", cx.toFixed(1));
      dot.setAttribute("cy", cy.toFixed(1));
      dot.setAttribute("visibility", "visible");
      const parts = meta.keys.map((k, i) => {
        const lbl = meta.keyLabels[k] || k;
        const val = Number(row[k] ?? 0).toLocaleString("zh-CN", { maximumFractionDigits: 2 });
        return `<span style="color:${meta.palette[i] || "#888"}">● ${esc(lbl)} <b>${val}</b></span>`;
      });
      tip.innerHTML = `<b>${esc(row.date)}</b>${row.state ? ` [${esc(row.state)}]` : ""}　` + parts.join("　");
      tip.hidden = false;
    });
    svg.addEventListener("mouseleave", () => {
      cross.setAttribute("visibility", "hidden");
      dot.setAttribute("visibility", "hidden");
      tip.hidden = true;
    });
  });
}

/* ---------------- Visual Sentiment Thermometer & Master Council ---------------- */
function renderThermometerSvg(deg) {
  const val = Math.max(0, Math.min(100, Number(deg || 0)));
  const angle = Math.PI * (1 - val / 100);
  const r = 74,
    cx = 95,
    cy = 88;
  const ex = cx + r * Math.cos(angle),
    ey = cy - r * Math.sin(angle);
  const color = val <= 25 ? "#38bdf8" : val <= 45 ? "#f59e0b" : val <= 75 ? "#fb7185" : "#ef4444";
  return (
    `<svg viewBox="0 0 190 108" style="max-width:205px;margin:0 auto">` +
    `<path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}" fill="none" stroke="var(--rule)" stroke-width="13" stroke-linecap="round"/>` +
    `<path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${ex.toFixed(1)} ${ey.toFixed(1)}" fill="none" stroke="${color}" stroke-width="13" stroke-linecap="round"/>` +
    `<text x="${cx}" y="${cy - 16}" text-anchor="middle" font-size="27" font-weight="750" fill="${color}">${val}°</text>` +
    `<text x="${cx}" y="${cy + 3}" text-anchor="middle" font-size="11.5" fill="var(--muted)">养家情绪温度计</text>` +
    `</svg>`
  );
}

function renderMeterBar(label, value, color) {
  const v = Math.max(0, Math.min(100, Math.round(Number(value || 0))));
  return (
    `<div class="meter-row">` +
    `<span><b>${esc(label)}</b></span>` +
    `<div class="meter-track"><div class="meter-fill" style="width:${v}%;background:${color}"></div></div>` +
    `<span style="text-align:right"><b>${v}</b>/100</span>` +
    `</div>`
  );
}

function renderMasterCouncilBox(mc) {
  if (!mc || !Array.isArray(mc.cards)) return "";
  const nowHm = new Date().toTimeString().slice(0, 5);
  const activeIdx =
    nowHm >= "09:15" && nowHm < "09:30"
      ? 0
      : nowHm >= "09:30" && nowHm < "10:00"
        ? 1
        : nowHm >= "10:00" && nowHm < "14:30"
          ? 2
          : nowHm >= "14:30" && nowHm <= "15:05"
            ? 3
            : -1;
  const dualCls = String(mc.dual_cycle_note || "").includes("🚨")
    ? "banner alert"
    : String(mc.dual_cycle_note || "").includes("★")
      ? "banner"
      : "banner caution";

  return box(
    "顶级游资名家实时会诊 & 盘中四时段操盘钟（养家 · 赵老哥 · Asking · 92科比 · 欢乐海岸 · 章盟主）",
    `<div class="${dualCls}"><b>${esc(mc.dual_cycle_note)}</b></div>` +
      '<div class="grid-4">' +
      mc.cards
        .map(
          (c) =>
            `<div class="master-card">` +
            `<div class="line" style="justify-content:space-between"><b>${esc(c.master)}</b><span class="pill pill-sea">${esc(c.tag)}</span></div>` +
            `<div class="master-quote">“${esc(c.quote)}”</div>` +
            `<div style="font-size:12.2px;color:var(--ink-2)">${esc(c.verdict)}</div>` +
            `</div>`,
        )
        .join("") +
      "</div>" +
      '<div class="sop-strip">' +
      (mc.intraday_sop || [])
        .map(
          (s, i) =>
            `<div class="sop-step${i === activeIdx ? " active" : ""}">` +
            `<b>${i === activeIdx ? "⚡ " : "⏱ "}${esc(s.window)}</b>` +
            `<div class="muted" style="margin-top:3px">${esc(s.rule)}</div></div>`,
        )
        .join("") +
      "</div>",
    "masters",
  );
}

/* ---------------- StockLab Native Battle Anatomy (Intraday 4-Phase ECG, Kill Zones & 5-Day Reflow Waves) ---------------- */
function renderIntradayEcgStrip(ecg) {
  if (!ecg || ecg.anchor_open_pct == null) return "";
  const vig = Number(ecg.rebound_vigor_pct ?? 50);
  const vigColor = vig >= 55 ? "var(--up)" : vig <= 30 ? "var(--down)" : "var(--amber)";
  const livePts = (ecg.live_checkpoints || []).length
    ? `<div style="margin-top:7px"><small class="muted"><b>今日盘中情绪心电采样：</b>` +
      ecg.live_checkpoints
        .slice(-6)
        .map((p) => `${esc(p.time)} 涨停<b class="up">${p.zt}</b>/炸${p.zb}/跌<b class="down">${p.dt}</b>`)
        .join("　→　") +
      `</small></div>`
    : "";
  return (
    `<div class="ecg-wrap">` +
    `<div class="line" style="justify-content:space-between">` +
    `<b>💓 昨涨停接力群 · 日内四相承接心电向量</b>` +
    `${badgeify(ecg.pattern)}` +
    `</div>` +
    `<div class="ecg-strip">` +
    `<div class="ecg-node"><small>① 9:25 竞价锚中位</small><strong>${pct(ecg.anchor_open_pct)}</strong></div>` +
    `<div class="ecg-node"><small>② ▲ 日内多头冲高极值</small><strong>${pct(ecg.bull_peak_pct)}</strong></div>` +
    `<div class="ecg-node"><small>③ ▼ 日内空头核按钮极值</small><strong>${pct(ecg.bear_trough_pct)}</strong></div>` +
    `<div class="ecg-node"><small>④ 15:00 收盘定格 / 反核力</small><strong>${pct(ecg.final_close_pct)} <small style="color:${vigColor}">(修复 ${vig}%)</small></strong></div>` +
    `</div>` +
    `<small class="muted" style="display:block;margin-top:7px">${esc(ecg.implication)}</small>` +
    livePts +
    `</div>`
  );
}

function formatFallenStock(raw) {
  const m = String(raw || "").match(/^(\d{6})\s*([^(]*)\(([^)]+)\)$/);
  if (!m) return esc(raw);
  return `${stockLink(m[1], m[2].trim())}<small class="down">(${esc(m[3])})</small>`;
}

function renderKillZoneBox(ba, sec = "ladder") {
  const zones = ba?.tier_kill_zones || [];
  if (!zones.length) return "";
  const hasKill = String(ba.kill_zone_headline || "").includes("🗡");
  return box(
    "接力断魂身位解剖台（哪层吃肉 · 哪层挨核按钮）",
    `<div class="banner ${hasKill ? "alert" : ""}"><b>${esc(ba.kill_zone_headline)}</b></div>` +
      table(
        ["昨日身位队列", "晋级封死", "炸/核按钮", "平均收盘", "生杀定性", "断魂样本 (点击五关复盘)"],
        zones.map((z) => [
          `<b>${esc(z.tier)}</b><br><small class="muted">基数 ${z.prev_count} 家 · 红盘 ${z.red_survival_pct ?? "—"}%</small>`,
          `<b class="up mono">${z.sealed_count}</b> <small class="mono">(${z.promo_pct}%)</small>`,
          `${z.bombed_count}炸 / ${z.nuked_count > 0 ? `<b class="down mono">${z.nuked_count}核(${z.nuke_pct}%)</b>` : "0核"}`,
          pct(z.avg_close_pct),
          badgeify(z.zone_tag),
          (z.worst_fallen || []).length ? z.worst_fallen.map(formatFallenStock).join(" ") : '<small class="muted">全员晋级</small>',
        ]),
        [5],
      ),
    sec,
  );
}

function renderWaveSparkCell(w) {
  if (!w || !Array.isArray(w.counts)) return "—";
  const cnts = w.counts,
    dts = w.dates || [],
    mx = Math.max(1, ...cnts);
  const bars = cnts
    .map((c, idx) => {
      const h = Math.max(3, Math.round((Number(c || 0) / mx) * 18));
      const isLast = idx === cnts.length - 1;
      return (
        `<div class="wave-col" title="${esc(dts[idx] || "")}: ${c}家涨停">` +
        `<small class="${isLast && c > 0 ? "up" : "muted"}"><b>${c}</b></small>` +
        `<div class="wave-bar${isLast ? " today" : ""}" style="height:${h}px"></div>` +
        `<small class="muted">${esc(String(dts[idx] || "").slice(-2))}</small></div>`
      );
    })
    .join("");
  return `<div class="wave-cells">${bars}</div><br>${badgeify(w.phase)}`;
}

function renderUnifiedThemesBox(themes, ba, themeMode) {
  const waveMap = new Map((ba?.theme_waves || []).map((w) => [w.theme, w]));
  return box(
    `主流题材梯队 · 近5日资金回流脉冲 & 一日游共振矩阵（${themeMode}）`,
    table(
      ["题材方向", "涨停 / 空间", "近 5 日脉冲 (D-4→今) & 资金相位", "高潮 / 一日游 & 板块指数共振", "前排核心领涨 (点击体检)", "明日板块操作剧本"],
      (themes || []).slice(0, 10).map((t) => [
        `<b>${esc(t.name)}</b><br><small class="muted">持续 ${t.persistence ?? "—"} 日</small>`,
        `<b class="up mono">${t.count}家</b><br><small class="mono">最高 ${t.max_board}板</small>`,
        renderWaveSparkCell(waveMap.get(t.name)),
        t.verdict
          ? `${badgeify(t.verdict)}<br><small>一日游风险 <b class="mono">${t.oneday_risk ?? "—"}</b>/100${t.sector_index ? " " + badgeify(t.sector_index.tag) : ""}</small>`
          : "—",
        (t.leaders || []).map((l) => stockLink(l.code, `${l.name}(${l.board}板)`)).join("、"),
        esc((t.next_day_script ? t.next_day_script + "｜" : "") + (t.judge_basis || t.logic || "")),
      ]),
      [2, 3, 4, 5],
    ),
    "ladder",
  );
}

/* ---------------- Visual Consecutive-Board Ladder ---------------- */
function renderVisualLadder(ladder, diag, monitors, ipos, sec = "ladder") {
  if (!ladder || !ladder.length) return "";
  const promo = diag?.promotion_rates_pct || {};
  const promoKey = (b) => (b >= 5 ? promo.five_plus : b === 4 ? promo.four : b === 3 ? promo.three : b === 2 ? promo.two : null);
  const rowsHtml = [];
  let prevBoard = null;

  for (const t of ladder) {
    const bNum = t.stocks?.[0]?.board || parseInt(t.tier, 10) || 2;
    if (prevBoard !== null && prevBoard - bNum >= 2) {
      rowsHtml.push(
        `<div class="ladder-gap">⚡ 连板高度断层警示（${prevBoard - 1}板空缺断档 · 高位接力断层，留意高低切 1~2 板卡位先锋）</div>`,
      );
    }
    prevBoard = bNum;
    const pr = promoKey(bNum);
    const isTop = rowsHtml.length === 0;
    const cards = (t.stocks || [])
      .map(
        (s) =>
          `<div class="stock-chip" data-checkup="${esc(s.code)}" title="点击查看 ${esc(s.code)} 短线五关体检">` +
          `<span class="pill ${isTop ? "pill-up" : "pill-sea"}">${s.board}板</span>` +
          `<b>${esc(s.name || s.code)}</b><small>${esc(s.code)}</small>` +
          `</div>`,
      )
      .join("");
    rowsHtml.push(
      `<div class="ladder-tier${isTop ? " top-tier" : ""}">` +
        `<div><b>${esc(t.tier)}</b> · ${t.count}家` +
        (pr != null ? `<br><small class="muted">晋级率 <b>${pr}%</b></small>` : "") +
        `</div>` +
        `<div class="ladder-cards">${cards}</div>` +
        `</div>`,
    );
  }

  const diagBanner = diag?.headline
    ? `<div class="banner ${diag.has_gap_risk ? "caution" : ""}"><b>${esc(diag.headline)}</b>` +
      (diag.calendar_note ? `<br><small>${esc(diag.calendar_note)}</small>` : "") +
      `</div>`
    : "";

  const monHtml = (monitors || []).length
    ? `<div style="margin-top:10px"><small class="up"><b>🚨 交易所官方现行重点监控/严重异动小黑屋名单（游资接力禁区）：</b></small><div class="line" style="margin-top:5px;gap:6px">` +
      monitors
        .map(
          (m) =>
            `<span class="pill pill-danger" style="cursor:pointer" data-checkup="${esc(m.code)}">${esc(m.code)} ${esc(m.name)} [${esc(m.label)} ${esc(m.window || "")}]</span>`,
        )
        .join("") +
      `</div></div>`
    : "";

  const ipoHtml = (ipos || []).length
    ? `<p class="muted" style="margin-top:9px"><b>近期新股申购/上市流动性抽血参考：</b>` +
      ipos.map((p) => `${esc(p.code)} ${esc(p.name)}[${esc(p.market)}·${esc(p.stage)}]`).join("、") +
      `</p>`
    : "";

  return box("可视化连板晋级天梯金字塔 & 交易所小黑屋雷达", diagBanner + `<div class="ladder-board">${rowsHtml.join("")}</div>` + monHtml + ipoHtml, sec);
}

/* ---------------- Market, Research, Replay Tabs ---------------- */
function showMarket(x) {
  const group = (label, rows) =>
    box(
      label + " · " + rows.length,
      table(
        ["名称", "收盘", "涨跌幅"],
        rows.map((v) => [esc(v.name), esc(v.close), pct(v.change_pct)]),
      ),
    );
  const l = x.limits || {};
  const limits =
    l.limit_up_stock_count == null
      ? "<small>涨停统计暂不可用</small>"
      : `<div class="banner">涨停 <b>${esc(l.limit_up_stock_count)}</b> 家　·　炸板 <b>${esc(l.open_stock_count)}</b> 家　·　封板率 <b>${
          l.seal_rate == null ? "—" : (100 * l.seal_rate).toFixed(1) + "%"
        }</b></div>`;
  out.innerHTML =
    box(
      "主要指数 · " + x.date,
      x.indices.length
        ? stats(
            x.indices.map((v) => [
              v.name,
              esc(v.close) + "<br><small>" + pct(v.change_pct) + "</small>",
            ]),
          )
        : "指数数据暂缺",
    ) +
    limits +
    '<p class="muted">目录各取前 10 项，按收盘涨跌幅排序。</p><div class="grid">' +
    group("领涨行业样本", x.sectors) +
    group("领涨概念样本", x.concepts) +
    "</div>";
}

function showResearch(x) {
  const f = x.facts,
    latest = x.bars.at(-1),
    prices = x.bars.slice(-20).map((b) => b.close),
    c6 = x.symbol.slice(0, 6);
  const intro = stats([
    ["最新收盘（元）", esc(f.price)],
    ["日涨跌幅", pct(f.change)],
    ["近 20 日最高收", Math.max(...prices)],
    ["近 20 日最低收", Math.min(...prices)],
  ]);
  const details = x.holdings?.length
    ? table(
        ["重仓股", "权重", "报告期"],
        x.holdings.map((v) => [esc(v.name), esc(v.weight) + "%", esc(v.period)]),
      )
    : x.financials
      ? table(
          ["财务指标", "报告期 " + esc(x.financials.report)],
          Object.entries(x.financials.metrics_pct).map(([k, v]) => [esc(k), esc(v) + "%"]),
        )
      : esc(f.information);
  const articles = x.news
    .map(
      (v) =>
        `<div class="story"><small>${esc(v.date.slice(0, 10))} · ${esc(v.source)} · ${v.subject === c6 ? "标的" : "重仓关联"} ${esc(v.subject)}</small><a href="${esc(v.url || "#")}" target="_blank" rel="noopener noreferrer">${esc(v.title)}</a></div>`,
    )
    .join("");
  const actionBtn =
    /^(51|56|58|15)/.test(c6)
      ? ""
      : `<div class="line"><button type="button" class="accent-up" data-checkup="${esc(c6)}">⚡ 查看 ${esc(x.name)} 短线五关排雷与量价体检</button>` +
        `<button type="button" data-quick-hold="${esc(c6)}" data-price="${esc(f.price)}">➕ 带入现价加入 T+1 持仓</button></div>`;
  out.innerHTML =
    box(
      x.name + "　" + x.symbol,
      intro +
        `<p class="muted">${esc(x.source)} · ${esc(latest.date)}　${esc(f.technical)}</p>` +
        chart(x.bars, ["close"], { close: "收盘价" }) +
        "<p>" +
        esc(f.volume) +
        "</p>",
      "",
      actionBtn,
    ) +
    '<div class="grid">' +
    box(
      x.holdings ? "基金持仓 · " + (x.fund?.main_index_name || "跟踪指数") : "核心财务指标",
      details,
    ) +
    box(
      "日频量化策略信号 · 默认参数",
      table(
        ["策略", "当前条件"],
        Object.entries(f.signals).map(([k, v]) => [esc(k), esc(v)]),
      ) +
        '<p class="muted">信号不代表已成交，可在「策略回测」标签页带抢筹滑点验证。</p>' +
        esc(f.failed_strategies.join(" ")),
    ) +
    "</div>" +
    box("同花顺关联资讯", articles || "当前时效窗口内没有可用资讯。");
  bindInteractiveCharts(out);
  if (x.asof !== x.cutoff)
    $("status").textContent = "目标交易日无新日线，当前展示 " + x.asof + " 数据。";
}

function showReplay(x) {
  exported = x;
  $("export").disabled = false;
  out.innerHTML =
    box(
      [x.settings.code, ...x.settings.additional].join(" + ") + " · 策略回测对比",
      table(
        ["查看明细", "区间收益", "基准", "最大回撤", "平仓胜率", "成交笔数", "涨跌停未成交"],
        x.items.map((v, i) => [
          `<button data-index="${i}">${esc(v.name)}</button>`,
          pct(v.total_return),
          pct(v.benchmark),
          pct(v.max_drawdown),
          v.win_rate == null ? "—" : v.win_rate + "%",
          v.trades.length,
          v.blocked,
        ]),
      ),
    ) + '<div id="detail"></div>';
  function detail(i) {
    const v = x.items[i];
    $("detail").innerHTML =
      box(
        v.name + " · 账户权益曲线（悬停查看每日净值）",
        `<p><span class="tag">策略净值</span>　<span class="muted">橙/灰线为买入持有基准　·　期末持仓 ${
          v.positions
            ? Object.entries(v.positions)
                .map(([c, n]) => esc(c) + " " + n + "股")
                .join(" / ")
            : v.shares + " 股"
        }　·　数据 ${esc(v.snapshot)}</span></p>` +
          chart(v.curve, ["equity", "benchmark"], { equity: "策略净值", benchmark: "持有基准" }),
      ) +
      box(
        "历史模拟成交明细",
        table(
          ["代码", "信号日", "成交日", "方向", "模拟成交价", "股数", "税费（元）", "触发原因"],
          v.trades
            .slice()
            .reverse()
            .map((t) => [
              stockLink(t.code || x.settings.code),
              t.signal_date,
              t.date,
              t.side,
              t.price,
              t.quantity,
              t.fees,
              esc(t.reason || "—"),
            ]),
        ),
      );
    bindInteractiveCharts($("detail"));
  }
  out.querySelectorAll("[data-index]").forEach((btn) => (btn.onclick = () => detail(+btn.dataset.index)));
  detail(0);
  $("status").textContent = x.errors.join("；");
}

/* ---------------- Intraday Live Pulse ---------------- */
function renderLivePulseBox(lv) {
  if (!lv || !lv.stats) return "";
  const s = lv.stats,
    ph = lv.phase || {},
    cls = lv.mood?.includes("⚠") ? "banner alert" : lv.mood?.includes("🔥") ? "banner" : "banner caution";
  const head =
    `<div class="${cls}"><b>[${esc(ph.label)}] ${esc(lv.mood)}</b>　·　快照时间：${esc(lv.as_of)}</div>` +
    stats([
      ["实时涨停 / 昨收", `${s.zt} / ${s.prev_zt}`],
      ["实时炸板 / 封板率", `${s.zb} / ${s.seal_rate_pct == null ? "—" : s.seal_rate_pct + "%"}`],
      ["实时跌停 / 昨收", `${s.dt} / ${s.prev_dt}`],
      ["当前最高连板", `${s.max_board} 板`],
    ]);
  const sigTbl = (lv.watch_signals || []).length
    ? "<h3>选股池盘中参考信号灯（对比分时均线 VWAP & 水上驻留率防脉冲诱多）</h3>" +
      table(
        ["实时信号", "标的", "所属选股池", "现价 / 分时均价", "开盘%", "实时%", "水上驻留率", "成交(亿)", "盘中操作提示"],
        lv.watch_signals.map((w) => [
          badgeify(w.signal),
          stockLink(w.code, w.name),
          esc(w.pool),
          `${esc(w.last)} / ${esc(w.vwap)}`,
          pct(w.open_pct),
          pct(w.pct),
          w.vwap_hold_pct == null ? "首帧采样" : `<b>${w.vwap_hold_pct}%</b>${w.pulse_fakeout ? ' <span class="pill pill-amber">脉冲防诱多</span>' : ""}`,
          esc(w.amount_yi),
          esc(w.tip),
        ]),
        [8],
      )
    : "";
  const liveTh = (lv.live_themes || []).length
    ? table(
        ["实时题材", "涨停", "最高板", "高潮 / 一日游鉴定", "前排领涨"],
        lv.live_themes.map((t) => [
          `<b>${esc(t.name)}</b>`,
          t.count,
          t.max_board,
          `${badgeify(t.verdict)}<br><small>一日游风险 ${t.oneday_risk}/100</small>`,
          (t.leaders || []).map((l) => stockLink(l.code, `${l.name}(${l.board}板)`)).join("、"),
        ]),
        [4],
      )
    : '<p class="muted">当前无实时涨停聚合</p>';
  const skyTbl = (lv.hourly_skyrocket || []).length
    ? table(
        ["飙升排名", "标的", "较上小时", "实时涨幅", "均线位置"],
        lv.hourly_skyrocket.slice(0, 6).map((h) => [
          h.rank,
          stockLink(h.code, h.name),
          h.rank_change == null ? "—" : (h.rank_change > 0 ? "+" : "") + h.rank_change,
          pct(h.pct),
          h.above_vwap == null ? "—" : h.above_vwap ? '<span class="pill pill-up">均线上</span>' : '<span class="pill pill-down">均线下</span>',
        ]),
      )
    : '<p class="muted">暂无小时榜数据</p>';
  const topics = (lv.hot_topics || [])
    .slice(0, 4)
    .map(
      (t) =>
        `<div class="story"><small>热门专题 ${esc(t.updated)} ${t.label ? "· " + esc(t.label) : ""}</small><b>${esc(t.title)}</b>` +
        (t.chain ? `<br><small class="up">传导链：${esc(t.chain)}</small>` : "") +
        "</div>",
    )
    .join("");
  const flashes = (lv.flashes || [])
    .slice(0, 6)
    .map((f) => `<div class="story"><small>[${esc(f.tag)}快讯] ${esc(f.time)}</small>${esc(f.title)}</div>`)
    .join("");
  const vfHtml = (lv.vanguard_flashes || []).length
    ? `<div class="banner caution" style="margin-top:8px"><b>⚡ 3分钟盘口先锋异动雷达（主备双源实时捕捉）：</b><br>` +
      lv.vanguard_flashes
        .map((v) => `${badgeify(v.type)} ${stockLink(v.code, v.name)} ${pct(v.pct)} <small class="muted">${esc(v.detail)}</small>`)
        .join("　｜　") +
      `</div>`
    : "";
  return box(
    `盘中实时脉搏与异动快讯中心（日内参考） · ${lv.trade_date}`,
    head +
      vfHtml +
      sigTbl +
      '<div class="grid" style="margin-top:12px"><div><h3>实时涨停题材监控</h3>' +
      liveTh +
      '</div><div><h3>最近 1 小时人气急升榜</h3>' +
      skyTbl +
      "</div></div>" +
      '<div class="grid" style="margin-top:12px"><div><h3>实时异动与快讯流</h3>' +
      (flashes || '<p class="muted">暂无实时快讯</p>') +
      '</div><div><h3>热门专题与产业链传导</h3>' +
      (topics || '<p class="muted">暂无专题</p>') +
      "</div></div>",
    "intraday",
  );
}

async function refreshLiveBox(force = false) {
  const host = $("live-box");
  if (!host || tab !== "sentiment") return;
  try {
    const lv = await api("live" + (force ? "?refresh=true" : ""));
    lastLiveData = lv;
    liveTrading = !!lv.phase?.is_trading;
    host.innerHTML = renderLivePulseBox(lv);
    syncPlaybookLiveSlots();
    applySectionFilter();
    if ($("live-clock")) {
      const shortLbl = String(lv.phase?.label || "").slice(0, 6);
      $("live-clock").textContent = `${shortLbl} ${lv.as_of.slice(11, 19)}`;
    }
    if (force || liveTrading) refreshHoldingsBox();
  } catch (e) {
    if ($("live-clock")) $("live-clock").textContent = "实时脉搏暂不可用";
    if (force) $("status").textContent = e.message;
  }
}

function syncLiveTimer() {
  if (liveTimer) {
    clearInterval(liveTimer);
    liveTimer = null;
  }
  if (tab !== "sentiment") return;
  const sel = $("sent-live-interval")?.value || "auto";
  if (sel === "0") return;
  const sec = sel === "auto" ? 30 : Number(sel);
  liveTimer = setInterval(() => {
    if (document.hidden || tab !== "sentiment") return;
    if (sel === "auto" && !liveTrading) return;
    refreshLiveBox(true);
  }, sec * 1000);
}

/* ---------------- Market Meta & 7-Tactic Probe ---------------- */
function renderMarketMetaBox(mm) {
  if (!mm || !Array.isArray(mm.tactics) || !mm.tactics.length) return "";
  const cls = mm.fan_index >= 65 ? "banner alert" : mm.fan_index >= 45 ? "banner caution" : "banner";
  return box(
    `近 ${mm.window_days} 日大A流行战法动态探针 & 量化电风扇生态雷达`,
    `<div class="${cls}"><b>${esc(mm.ecosystem)}（电风扇轮动指数：${mm.fan_index}/100）</b><br>` +
      `<b>${esc(mm.headline)}</b><br><small>${esc(mm.advice)}</small></div>` +
      table(
        ["战法名称与核心逻辑", "赚钱热度", "当前温度", "10日样本", "次日净均", "胜率", "大面率", "量价与实战应对口诀"],
        mm.tactics.map((t) => {
          const hs = Number(t.hot_score || 0);
          const barColor = hs >= 60 ? "var(--up)" : hs >= 42 ? "var(--amber)" : "#38bdf8";
          return [
            `<b>${esc(t.name)}</b><br><small class="muted">${esc(t.desc)}</small>`,
            `<div style="min-width:86px"><b>${hs}</b>/100<div class="meter-track" style="margin-top:3px"><div class="meter-fill" style="width:${hs}%;background:${barColor}"></div></div></div>`,
            badgeify(t.temperature),
            t.samples_10d,
            pct(t.avg_next_ret_pct),
            t.win_rate_pct == null ? "—" : t.win_rate_pct + "%",
            t.big_loss_rate_pct == null ? "—" : t.big_loss_rate_pct + "%",
            esc(t.how_to),
          ];
        }),
        [0, 7],
      ),
    "masters",
  );
}

/* ---------------- 5-Pool Playbook with Interactive Sub-Tabs & Markdown Copy ---------------- */
function buildPlaybookMarkdown(pb, day) {
  if (!pb?.regime) return "";
  const rg = pb.regime;
  const lines = [
    `# 【StockLab 明日短线作战单】基准日：${day}`,
    `- 情绪周期：${rg.state}（总仓上限：${rg.total_pos_cap}）`,
    `- 主打战法：${rg.main_tactics}`,
    rg.futures_expectation ? `- 期指预期：${rg.futures_expectation}` : "",
    rg.ladder_note ? `- 梯队诊断：${rg.ladder_note}` : "",
    "",
    "## 一、打板 / 连板晋级首选",
    ...(pb.daban_pool || []).map(
      (x) => `- **${x.code} ${x.name}** [${x.theme}·评分${x.score}]：${x.pos_advice}｜竞价：${x.auction_must}｜买点：${x.hit_trigger}`,
    ),
    "",
    "## 二、主动断板反包 & 5日线抱团",
    ...(pb.rebound_wrap_pool || []).map(
      (x) => `- **${x.code} ${x.name}** (${x.tactic})：${x.pos_advice}｜${x.buy_trigger}`,
    ),
    "",
    "## 三、30日老龙头二波 / 欢乐海岸标准龙回头",
    ...(pb.second_wave_pool || []).map(
      (x) => `- **${x.code} ${x.name}** [${x.theme}]：${x.background}｜${x.buy_trigger}`,
    ),
    "",
    "## 四、恶庄席位与排雷黑名单（0%仓位回避）",
    ...(pb.blacklist || []).map((b) => `- 🚫 **${b.code} ${b.name}**：${b.reason}`),
  ];
  return lines.filter((x) => x !== null).join("\n");
}

function buildLiveExecBadgeHtml(code) {
  const c = String(code || "").slice(0, 6);
  const opnHit = (lastOpeningData?.items || []).find((i) => i.code === c);
  const aucHit = (lastAuctionData?.items || []).find((i) => i.code === c);
  const liveHit = (lastLiveData?.watch_signals || []).find((i) => i.code === c);
  const chips = [];
  if (aucHit && aucHit.verdict && aucHit.verdict !== "无数据") {
    chips.push(badgeify(`9:25 ${aucHit.verdict}`));
  }
  if (opnHit && opnHit.verdict && opnHit.verdict !== "无快照") {
    chips.push(badgeify(`09:45 ${opnHit.verdict}`));
  } else if (liveHit && liveHit.signal) {
    chips.push(badgeify(liveHit.signal));
  }
  return chips.length ? `<div style="margin-top:3px">${chips.join(" ")}</div>` : "";
}

function syncPlaybookLiveSlots() {
  document.querySelectorAll("[data-live-slot]").forEach((el) => {
    el.innerHTML = buildLiveExecBadgeHtml(el.dataset.liveSlot);
  });
}

function renderPlaybookBox(pb, day) {
  if (!pb || !pb.regime) return "";
  const rg = pb.regime,
    cls =
      rg.daban_mode === "ban"
        ? "banner alert"
        : rg.daban_mode === "trial" || rg.daban_mode === "selective"
          ? "banner caution"
          : "banner";
  const clRules = (rg.closed_loop_rules || []).length
    ? `<div style="margin-top:6px;padding-top:6px;border-top:1px dashed var(--rule)"><b>🔗 已激活全闭环量化调节项：</b><br>` +
      rg.closed_loop_rules.map((r) => `<small>• ${esc(r)}</small>`).join("<br>") +
      `</div>`
    : "";
  const header =
    `<div class="${cls}"><b>【${esc(rg.state)}】${esc(rg.headline)}</b>　·　明日总仓位上限：<span class="pill pill-up">${esc(rg.total_pos_cap)}</span>` +
    `<br><small><b>主打战法：</b>${esc(rg.main_tactics)}<br><b>绝对禁区：</b>${esc(rg.forbidden)}` +
    (rg.ladder_note ? `<br><b>连板梯队诊断：</b>${esc(rg.ladder_note)}` : "") +
    (rg.calendar_note ? `<br><b>日历时间效应：</b>${esc(rg.calendar_note)}` : "") +
    (rg.futures_expectation ? `<br><b>期指 IM 与商品预期：</b>${esc(rg.futures_expectation)}` : "") +
    (rg.adaptive_note ? `<br><b>滚动分布校准：</b>${esc(rg.adaptive_note)}` : "") +
    "</small>" +
    clRules +
    "</div>";

  const cbBanner = (pb.circuit_breakers || []).length
    ? `<div class="banner caution"><b>⚡ 近10日冰冷战法自动熔断保护已生效：</b>` +
      pb.circuit_breakers.map((c) => esc(c.reason)).join("；") +
      "</div>"
    : "";
  const ab = pb.account_brake || {};
  const abBanner =
    ab.mode && ab.mode !== "normal"
      ? `<div class="banner ${ab.mode === "halt" ? "alert" : "caution"}"><b>${esc(ab.headline)}</b><br><small>${esc(ab.advice)}</small></div>`
      : "";

  const quickHoldBtn = (code, refPx, patCode) =>
    ` <button type="button" style="padding:1px 6px;height:22px;font-size:11px" data-quick-hold="${esc(code)}"${
      refPx ? ` data-price="${esc(refPx)}"` : ""
    }${patCode ? ` data-pattern="${esc(patCode)}"` : ""} title="按对应战法止损规则一键加入T+1持仓跟踪">+持仓</button>`;
  const posWithLive = (code, posAdv) =>
    `${badgeify(posAdv)}<span data-live-slot="${esc(code)}">${buildLiveExecBadgeHtml(code)}</span>`;

  const dabanTbl = table(
    ["标的 (点击五关体检)", "题材 / 身位", "评分", "封板·量价·股性血统·龙虎榜鉴毒", "9:25 竞价门槛", "盘中扫板 / 锁仓与限高", "建议仓位 & 盘中核验"],
    (pb.daban_pool || []).map((x) => {
      const capNote =
        x.safe_max_price && x.safe_max_pct != null && x.safe_max_pct < 25
          ? `｜⚠控异动限高 ${x.safe_max_price}元(${x.safe_max_pct > 0 ? "+" : ""}${x.safe_max_pct}%)`
          : "";
      return [
        stockLink(x.code, x.name, quickHoldBtn(x.code, x.ref_price, x.pattern_code)),
        `<b>${esc(x.theme)}</b><br><small>${badgeify(x.role)}</small>`,
        scoreBadge(x.score),
        `${badgeify(x.seal_desc)}<br><small>${badgeify((x.seat_tag || "") + capNote)}${
          x.dev10_pct == null ? "" : ` <span class="muted">10日偏离 ${x.dev10_pct > 0 ? "+" : ""}${x.dev10_pct}%</span>`
        }</small>`,
        esc(x.auction_must),
        `${esc(x.hit_trigger)}${x.vp_next_rule ? `<br><small class="sea" style="color:var(--sea)"><b>量价：</b>${esc(x.vp_next_rule)}</small>` : ""}`,
        posWithLive(x.code, x.pos_advice),
      ];
    }),
    [1, 3, 4, 5, 6],
  );

  const wrapTbl = table(
    ["标的 (点击体检)", "战法定位", "断板缩量 / 股性·五日相位与量价背景", "明日放量反包 / 5日线抱团买点", "止损纪律", "建议仓位 & 核验"],
    (pb.rebound_wrap_pool || []).map((x) => [
      stockLink(x.code, x.name, quickHoldBtn(x.code, x.ref_price, x.pattern_code)),
      esc(x.tactic),
      badgeify(x.background),
      esc(x.buy_trigger),
      esc(x.stop_rule),
      posWithLive(x.code, x.pos_advice),
    ]),
    [1, 2, 3, 4, 5],
  );

  const elasticTbl = table(
    ["标的 (点击体检)", "20cm/30cm 定位", "题材·股性与量价逻辑", "锚定风向标 & 套利买点", "快进快出止损", "建议仓位 & 核验"],
    (pb.elastic_20cm_pool || []).map((x) => [
      stockLink(x.code, x.name, quickHoldBtn(x.code, x.ref_price, x.pattern_code)),
      esc(x.style),
      badgeify(x.logic),
      esc(x.buy_trigger),
      esc(x.stop_rule),
      posWithLive(x.code, x.pos_advice),
    ]),
    [1, 2, 3, 4, 5],
  );

  const lowTbl = table(
    ["标的 (点击体检)", "战法类型", "核心逻辑·股性与量价", "明日缩量低吸 / 放量半路区间", "止损线", "建议仓位 & 核验"],
    (pb.low_suck_pool || []).map((x) => [
      stockLink(x.code, x.name, quickHoldBtn(x.code, x.ref_price, x.pattern_code)),
      esc(x.style),
      badgeify(x.theme_or_why),
      esc(x.buy_zone),
      esc(x.stop_rule),
      posWithLive(x.code, x.pos_advice),
    ]),
    [1, 2, 3, 4, 5],
  );

  const secondWaveTbl = table(
    ["标的 (点击体检)", "主线题材基因", "欢乐海岸龙回头回调幅度·缩量比·股性相位", "由缩转放右侧启动买点", "止损红线", "建议仓位 & 核验"],
    (pb.second_wave_pool || []).map((x) => [
      stockLink(x.code, x.name, quickHoldBtn(x.code, x.ref_price, x.pattern_code)),
      `<span class="pill ${x.is_mainline ? "pill-up" : "pill-sea"}">${esc(x.theme)}</span>`,
      badgeify(x.background),
      esc(x.buy_trigger),
      esc(x.stop_rule),
      posWithLive(x.code, x.pos_advice),
    ]),
    [2, 3, 4, 5],
  );

  const blackTbl = table(
    ["黑名单标的 (点击查看鉴毒详情)", "原属模式", "一票否决原因（量化/三板组/假机构/对倒/资不抵债/异动限高）"],
    (pb.blacklist || []).map((b) => [stockLink(b.code, b.name), esc(b.pattern), badgeify(b.reason)]),
    [2],
  );

  const fb = pb.first_board_radar || {},
    dirs = (fb.directions || [])
      .map(
        (d) =>
          `• <b>${esc(d.theme)}</b>（${esc(d.heat)}）${d.verdict ? " " + badgeify(d.verdict) : ""}：${esc(d.hunting_tip)}`,
      )
      .join("<br>"),
    rules = (fb.five_rules || []).map((r, i) => `${i + 1}. ${esc(r)}`).join("　");

  const counts = {
    daban: (pb.daban_pool || []).length,
    wrap: (pb.rebound_wrap_pool || []).length,
    sw: (pb.second_wave_pool || []).length,
    low: (pb.low_suck_pool || []).length,
    el: (pb.elastic_20cm_pool || []).length,
    black: (pb.blacklist || []).length,
  };
  const firstNonEmpty = ["daban", "wrap", "sw", "low", "el", "black"].find((k) => counts[k] > 0) || "daban";
  const resolvedTab = activePoolTab === "focus" ? firstNonEmpty : activePoolTab;

  const pBtn = (key, label) =>
    `<button type="button" data-ptab="${key}" class="${resolvedTab === key ? "active" : ""}">${label} <span class="tab-cnt">${counts[key]}</span></button>`;

  const tabsBar =
    `<div class="pool-tabs" id="playbook-tabs">` +
    pBtn("daban", "A. 打板晋级") +
    pBtn("wrap", "B. 断板反包/抱团") +
    pBtn("sw", "C. 老龙二波/龙回头") +
    pBtn("low", "D. 中军低吸") +
    pBtn("el", "E. 20cm套利") +
    pBtn("black", "🚫 恶庄黑名单") +
    `<button type="button" data-ptab="all" class="${resolvedTab === "all" ? "active" : ""}" style="margin-left:auto">全部同屏展开</button>` +
    `</div>`;

  const showP = (k) => (resolvedTab === "all" || resolvedTab === k ? "" : " hidden");

  return box(
    `明日五大实战选股池 & 恶庄排雷黑名单 · 基准日 ${day}`,
    header +
      abBanner +
      cbBanner +
      tabsBar +
      `<div data-psec="daban"${showP("daban")}><h3>A. 打板 / 连板晋级作战池（无放量不首板 · 二板倍量定龙 · 三板缩量锁仓）</h3>${dabanTbl}</div>` +
      `<div data-psec="wrap"${showP("wrap")}><h3>B. 主动断板反包 / 涨停双响炮 & 5日线绕异动抱团池</h3>${wrapTbl}</div>` +
      `<div data-psec="sw"${showP("sw")}><h3>C. 欢乐海岸标准龙回头 · 30日空间老龙头缩量二波潜伏池</h3>${secondWaveTbl}</div>` +
      `<div data-psec="low"${showP("low")}><h3>D. 百亿容量趋势中军 & 缩量回踩均线低吸池</h3>${lowTbl}</div>` +
      `<div data-psec="el"${showP("el")}><h3>E. 10cm定锚 → 20cm / 30cm 创业科创高弹性套利池</h3>${elasticTbl}</div>` +
      `<div data-psec="black"${showP("black")}><h3 class="up">🚫 排雷与恶劣龙虎榜席位黑名单（0% 仓位坚决回避）</h3>${blackTbl}</div>` +
      (dirs
        ? `<div style="margin-top:11px;padding:9px 12px;border-radius:9px;background:var(--bg-soft);border:1px solid var(--rule-soft)"><h3>🌅 早盘 09:30–10:00 首板挖掘方向（赵老哥 10:00 分界铁律）</h3><p style="margin:4px 0">${dirs}</p><small class="muted"><b>首板五条铁律：</b>${rules}</small></div>`
        : ""),
    "playbook",
    `<button type="button" class="ghost" id="copy-playbook-btn">📋 一键复制明日作战单</button>`,
  );
}

/* ---------------- Opening 09:45, Auction 09:25, Radar, Ledger, Backtest, Holdings ---------------- */
function renderOpeningInner(o) {
  if (!o || !Array.isArray(o.items)) return "";
  return (
    `<p class="muted">口径：${esc(o.mode_label)}　·　站稳均线确认：<b class="up">${o.confirmed_count}</b> 只　·　高开跳水诱多证伪：<b class="down">${o.trap_count}</b> 只　·　复核时间：${esc(o.checked_at)}</p>` +
    table(
      ["标的", "模式", "9:25竞价结论", "开盘%", "现/收%", "较开盘%", "现价/分时均价", "承接判定", "处理建议"],
      o.items.map((r) => [
        stockLink(r.code, r.name),
        esc(r.pattern),
        badgeify(r.auction_verdict),
        pct(r.open_pct),
        pct(r.now_pct),
        pct(r.from_open_pct),
        r.last_price == null ? "—" : `${esc(r.last_price)} / ${esc(r.vwap)}`,
        badgeify(r.verdict),
        esc(r.action),
      ]),
      [8],
    )
  );
}

function renderRadarBox(rd, ba) {
  if (!rd) return "";
  const cores = rd.capacity_cores || [],
    sky = rd.skyrocket || [],
    hots = rd.hot_stocks || [],
    ladder = rd.limit_up_ladder || [],
    ladderDiag = rd.ladder_diagnosis || {},
    exMons = rd.exchange_monitors || [],
    ipos = rd.ipo_calendar || [],
    fut = rd.futures_macro || {},
    kws = rd.emerging_keywords || [];

  const kwLine = kws.length
    ? "<p><b>未封板大涨异动高频催化：</b>" +
      kws.map((k) => `<span class="pill pill-sea">${esc(k.keyword)}(${k.count})</span>`).join(" ") +
      "</p>"
    : "";

  const ladderInner = renderVisualLadder(ladder, ladderDiag, exMons, ipos, "");
  const killInner = renderKillZoneBox(ba, "");
  const topLadderRow =
    ladderInner && killInner
      ? `<div class="bento-asym bento-row" data-sec-box="ladder">${ladderInner}${killInner}</div>`
      : (ladderInner ? renderVisualLadder(ladder, ladderDiag, exMons, ipos, "ladder") : "") +
        (killInner ? renderKillZoneBox(ba, "ladder") : "");

  const hotHtml = hots.length
    ? box(
        "同花顺全网总热榜 Top12（Top5大跌防抄底 · 红盘看人气中军）",
        table(
          ["排名", "标的", "升降", "当日涨幅", "状态"],
          hots.slice(0, 12).map((h) => [
            h.rank <= 5 ? `<span class="pill pill-amber">Top ${h.rank}</span>` : `<span class="mono">${h.rank}</span>`,
            stockLink(h.code, h.name),
            h.rank_change == null ? "—" : `<span class="mono">${h.rank_change > 0 ? "+" : ""}${h.rank_change}</span>`,
            pct(h.ret_pct),
            h.is_zt ? '<span class="pill pill-up">涨停</span>' : "未封板",
          ]),
        ),
      )
    : "";

  const futIdx = fut.index_futures || [],
    futCom = fut.commodities || [];
  const futHtml =
    futIdx.length || futCom.length
      ? box(
          "日频股指期货(IM/IC/IF)机构席位空单压制 & 大宗商品产业链映射",
          (fut.headline
            ? `<div class="banner ${fut.headline.includes("⚠") ? "alert" : ""}"><b>${esc(fut.headline)}</b></div>`
            : "") +
            '<div class="grid"><div><h3>中金所期指升贴水与头部席位净空单增减</h3>' +
            table(
              ["期指品种", "日涨跌", "升贴水率", "头部净空增减", "中信IM净空增减"],
              futIdx.map((f) => [
                `<b>${esc(f.name)}</b>`,
                pct(f.change_pct),
                f.basis_rate_pct == null ? "—" : pct(f.basis_rate_pct),
                `<span class="mono ${f.head_net_short_chg >= 1000 ? "down" : ""}">${f.head_net_short_chg > 0 ? "+" : ""}${f.head_net_short_chg} 手</span>`,
                f.citic_net_short_chg == null
                  ? "—"
                  : `<b class="mono">${f.citic_net_short_chg > 0 ? "+" : ""}${f.citic_net_short_chg} 手</b>`,
              ]),
            ) +
            "</div><div><h3>大宗商品主力日频 → A股题材次日预期</h3>" +
            table(
              ["期货品种", "映射A股题材", "日涨跌", "净持仓变化", "次日映射预期"],
              futCom.map((c) => [
                `<b>${esc(c.name)}(${esc(c.code)})</b>`,
                esc(c.mapped_theme),
                pct(c.change_pct),
                `<span class="mono">${c.net_pos_chg > 0 ? "+" : ""}${c.net_pos_chg}</span>`,
                esc(c.expectation),
              ]),
              [4],
            ) +
            "</div></div>",
          "ladder",
        )
      : "";

  return (
    topLadderRow +
    futHtml +
    '<div class="grid bento-row" data-sec-box="ladder">' +
    box(
      "未涨停大容量趋势中军（抱团核心 · 站稳MA20）",
      table(
        ["标的", "涨幅", "成交(亿)", "10日偏离", "催化/说明"],
        cores.map((c) => [
          stockLink(c.code, c.name),
          pct(c.ret_pct),
          `<span class="mono">${esc(c.amount_yi)}</span>`,
          c.dev10_pct == null ? "—" : `<span class="mono">${c.dev10_pct}%</span>`,
          esc((c.keywords?.length ? "[" + c.keywords.join("+") + "] " : "") + (c.note || "")),
        ]),
        [4],
      ),
    ) +
    (hotHtml ||
      box(
        "新热点与人气飙升雷达",
        kwLine +
          table(
            ["标的", "飙升排名", "排名变化", "当日涨幅", "状态"],
            sky.map((s) => [
              stockLink(s.code, s.name),
              esc(s.rank),
              s.rank_change == null ? "—" : (s.rank_change > 0 ? "+" : "") + s.rank_change,
              pct(s.ret_pct),
              s.is_zt ? "涨停" : "未封板",
            ]),
          ),
      )) +
    "</div>"
  );
}

function renderOvernightBanner(ov) {
  if (!ov || !ov.headline) return "";
  const cls = ov.level === "alert" ? "banner alert" : ov.level === "caution" ? "banner caution" : "banner";
  const quotes = (ov.items || [])
    .map((i) => `${esc(i.name)} ${i.change_pct > 0 ? "+" : ""}${Number(i.change_pct).toFixed(2)}%`)
    .join("　·　");
  return (
    `<div class="${cls}"><b>${esc(ov.headline)}</b><br><small>${esc(ov.advice)}` +
    (quotes ? `<br>隔夜快照：${quotes}` : "") +
    "</small></div>"
  );
}

function renderNightVetoNote(nv) {
  if (!nv) return "";
  const hits = (nv.hits || [])
    .map((h) => `${esc(h.code)} ${esc(h.name || "")}「${esc(h.keyword)}」${esc(h.title)}`)
    .join("；");
  return `<p class="muted">00:00 交易所正式突发公告排雷（${esc(nv.window)}）：扫描 ${nv.scanned_codes} 只候选，命中硬否决 <b>${nv.vetoed_count}</b> 只${
    hits ? " —— " + hits : "（无突发减持/立案利空）"
  }。</p>`;
}

function renderAuctionInner(a) {
  if (!a || !Array.isArray(a.items)) return "";
  const discTbl = (a.market_discoveries || []).length
    ? '<h3 style="margin-top:10px">🌟 早盘 9:25 全市场突发竞价新发酵异动池（昨晚池外新机会）</h3>' +
      table(
        ["标的", "异动时间 & 类型", "竞价价", "竞价涨幅", "竞价额(万)", "占昨成交%", "关联板块", "盘中跟随条件"],
        a.market_discoveries.map((d) => [
          stockLink(d.code, d.name),
          `${esc(d.time)} · <b>${esc(d.warn_name)}</b>`,
          esc(d.bid_price),
          pct(d.bid_pct),
          esc(d.bid_amount_wan),
          d.yday_ratio_pct == null ? "—" : d.yday_ratio_pct + "%",
          esc(d.block),
          esc(d.tip),
        ]),
        [7],
      )
    : "";
  return (
    renderOvernightBanner(a.overnight) +
    renderNightVetoNote(a.night_veto_review) +
    `<p class="muted">口径：${esc(a.mode_label)}　·　昨涨停池竞价中位数：${pct(a.prev_zt_median_pct)}　·　核对时间：${esc(a.checked_at)}</p>` +
    table(
      ["标的", "模式", "竞价价", "竞价涨幅", "同题材中位", "占昨量%", "量比", "收盘%", "判定", "执行处理 & 未匹配量能"],
      a.items.map((r) => [
        stockLink(r.code, r.name),
        esc(r.pattern),
        esc(r.auction_price),
        pct(r.auction_pct),
        pct(r.peer_median_pct),
        r.yday_ratio_pct == null ? "—" : r.yday_ratio_pct + "%",
        esc(r.vol_ratio),
        pct(r.close_pct),
        badgeify(r.verdict),
        esc(r.action),
      ]),
      [9],
    ) +
    discTbl
  );
}

function refreshVerifyBox() {
  const host = $("verify-box");
  if (!host) return;
  const hasAuc = lastAuctionData && Array.isArray(lastAuctionData.items);
  const hasOpn = lastOpeningData && Array.isArray(lastOpeningData.items);
  if (!hasAuc && !hasOpn) {
    host.innerHTML = "";
    return;
  }
  const curTab =
    activeVerifyTab === "auto"
      ? hasOpn
        ? "opening"
        : "auction"
      : activeVerifyTab === "opening" && !hasOpn
        ? "auction"
        : activeVerifyTab === "auction" && !hasAuc
          ? "opening"
          : activeVerifyTab;

  const spanNote = hasOpn
    ? `${lastOpeningData.plan_date} → ${lastOpeningData.session_date}`
    : `${lastAuctionData.plan_date} → ${lastAuctionData.auction_date}`;

  const tabsHtml =
    hasAuc && hasOpn
      ? `<div class="pool-tabs" id="verify-tabs" style="margin-top:0">` +
        `<button type="button" data-vtab="auction" class="${curTab === "auction" ? "active" : ""}">🌅 09:25 集合竞价核对 <span class="tab-cnt">${lastAuctionData.items.length}</span></button>` +
        `<button type="button" data-vtab="opening" class="${curTab === "opening" ? "active" : ""}">⚖ 09:45 均线承接复核 <span class="tab-cnt">站稳${lastOpeningData.confirmed_count}/诱多${lastOpeningData.trap_count}</span></button>` +
        `<button type="button" data-vtab="both" class="${curTab === "both" ? "active" : ""}" style="margin-left:auto">双表同屏对比</button>` +
        `</div>`
      : "";

  host.innerHTML = box(
    `早盘双节点去伪存真核验台（09:25 集合竞价 & 09:45 分时均线 VWAP） · ${spanNote}`,
    tabsHtml +
      (hasAuc ? `<div data-vsec="auction"${curTab === "both" || curTab === "auction" ? "" : " hidden"}>${curTab === "both" ? "<h3>🌅 09:25 集合竞价核对</h3>" : ""}${renderAuctionInner(lastAuctionData)}</div>` : "") +
      (hasOpn
        ? `<div data-vsec="opening"${curTab === "both" ? ' style="margin-top:12px"' : ""}${curTab === "both" || curTab === "opening" ? "" : " hidden"}>${curTab === "both" ? "<h3>⚖ 09:45 分时均线(VWAP)承接复核</h3>" : ""}${renderOpeningInner(lastOpeningData)}</div>`
        : ""),
    "intraday",
  );
  const vTabs = $("verify-tabs");
  if (vTabs) {
    vTabs.querySelectorAll("[data-vtab]").forEach((btn) => {
      btn.onclick = () => {
        activeVerifyTab = btn.dataset.vtab;
        refreshVerifyBox();
        applySectionFilter();
      };
    });
  }
  applySectionFilter();
}

function renderLedgerTable(rows) {
  return table(
    ["分层组别", "信号 / 可成交", "成交率", "T+1日内净均", "持仓落袋净均", "中位数", "胜率", "大面率(≤-5%)"],
    (rows || []).map((r) => [
      `<b>${esc(r.group)}</b>`,
      `${r.signals} / ${r.filled}`,
      r.fill_rate_pct == null ? "—" : r.fill_rate_pct + "%",
      pct(r.t1_intraday_mean_pct),
      pct(r.net_mean_pct),
      pct(r.net_median_pct),
      r.win_rate_pct == null ? "—" : r.win_rate_pct + "%",
      r.big_loss_rate_pct == null
        ? "—"
        : `<span class="${r.big_loss_rate_pct >= 25 ? "up" : ""}">${r.big_loss_rate_pct}%</span>`,
    ]),
  );
}

async function refreshLedgerBox() {
  const host = $("ledger-box");
  if (!host) return;
  try {
    const lg = await api("ledger");
    if (!lg.completed_days) {
      host.innerHTML = box("精选漏斗跨日实战绩效账本", '<p class="muted">本地已完结存档不足 1 个交易日，待次日收盘后自动汇总。</p>', "backtest");
      return;
    }
    const bullets = (lg.takeaways || []).length
      ? '<div class="banner">' + lg.takeaways.map((t) => "• " + esc(t)).join("<br>") + "</div>"
      : "";
    const renderLg = () => {
      const showL = (k) => (activeLedgerTab === "all" || activeLedgerTab === k ? "" : " hidden");
      host.innerHTML = box(
        `精选漏斗跨日实战绩效账本 · 已验证 ${lg.completed_days} 交易日（${lg.span} · ${lg.total_signals} 笔真实摩擦审计）`,
        bullets +
          `<div class="pool-tabs" id="ledger-tabs">` +
          `<button type="button" data-ltab="g1" class="${activeLedgerTab === "g1" ? "active" : ""}">① 周期门控 & 排雷有效性</button>` +
          `<button type="button" data-ltab="g2" class="${activeLedgerTab === "g2" ? "active" : ""}">② 9:25竞价 + 09:45均线去伪</button>` +
          `<button type="button" data-ltab="g3" class="${activeLedgerTab === "g3" ? "active" : ""}">③ 龙虎榜合力 vs 恶庄拉萨</button>` +
          `<button type="button" data-ltab="all" class="${activeLedgerTab === "all" ? "active" : ""}" style="margin-left:auto">三表同屏</button>` +
          `</div>` +
          `<div data-lsec="g1"${showL("g1")}>${activeLedgerTab === "all" ? "<h3>① 情绪周期门控 & 硬排雷否决有效性</h3>" : ""}${renderLedgerTable(lg.gate_comparison)}</div>` +
          `<div data-lsec="g2"${activeLedgerTab === "all" ? ' style="margin-top:11px"' : ""}${showL("g2")}>${activeLedgerTab === "all" ? "<h3>② 9:25 竞价预期 + 09:45 站稳分时均线 vs 高开跳水诱多</h3>" : ""}${renderLedgerTable(lg.intraday_comparison)}</div>` +
          `<div data-lsec="g3"${activeLedgerTab === "all" ? ' style="margin-top:11px"' : ""}${showL("g3")}>${activeLedgerTab === "all" ? "<h3>③ 龙虎榜真机构/格局游资合力 vs 恶庄席位/拉萨</h3>" : ""}${renderLedgerTable(lg.seat_comparison)}</div>` +
          `<small class="muted" style="display:block;margin-top:7px">${esc(lg.note)}</small>`,
        "backtest",
      );
      host.querySelectorAll("[data-ltab]").forEach((btn) => {
        btn.onclick = () => {
          activeLedgerTab = btn.dataset.ltab;
          renderLg();
        };
      });
      applySectionFilter();
    };
    renderLg();
  } catch (e) {
    host.innerHTML = box("精选漏斗跨日实战绩效账本", `<p class="muted">${esc(e.message)}</p>`, "backtest");
  }
}

function initAccountBacktestBox() {
  const host = $("account-bt-box");
  if (!host) return;
  const controlsHtml =
    '<div class="tools">' +
    '<label>回测周期<select id="abt-days"><option value="120">近 120 交易日(半年)</option><option value="250" selected>近 250 交易日(一年)</option><option value="500">近 500 交易日(两年)</option></select></label>' +
    '<label>初始本金(元)<input id="abt-cap" type="number" value="100000" min="10000" step="10000" style="width:110px"/></label>' +
    '<label>最多同时持仓<select id="abt-pos"><option value="1">1 只</option><option value="2" selected>2 只</option><option value="3">3 只</option></select></label>' +
    '<button type="button" class="primary" id="abt-run">▶ 运行 10万本金全市场滚动复利回测</button>' +
    "</div>" +
    '<div id="abt-result"><p class="muted">全市场 5500 只股票按日滚动复利：情绪门控总仓 + 失效战法自动熔断 + 连亏2日半仓刹车 + 模拟09:45承接确认 + 一字排不到剔除 + 高开≥3%加15bp滑点 + 双边最低5元佣金。</p></div>';
  host.innerHTML = box("全市场短线选股系统 · 10万本金双曲线滚动复利回测", controlsHtml, "backtest");
  applySectionFilter();
  $("abt-run").onclick = async () => {
    const btn = $("abt-run"),
      resBox = $("abt-result"),
      days = Number($("abt-days").value || 250),
      cap = Number($("abt-cap").value || 100000),
      maxPos = Number($("abt-pos").value || 2);
    btn.disabled = true;
    resBox.innerHTML = '<p class="muted">正在按日滚动模拟全市场 5500 股复利净值曲线（约 2–4 秒）…</p>';
    try {
      const res = await api(`account-backtest?days=${days}&capital=${cap}&max_positions=${maxPos}`);
      const monthHtml = (res.monthly_matrix || []).length
        ? "<h3>月度超短复利战绩热力矩阵（红盈绿亏 · 冰点空仓月自动防守）</h3>" +
          `<div class="month-grid">` +
          res.monthly_matrix
            .map((m) => {
              const r = Number(m.return_pct || 0);
              const cls = r > 0.05 ? "pos" : r < -0.05 ? "neg" : "";
              return (
                `<div class="month-tile ${cls}">` +
                `<small>${esc(m.month)}</small>` +
                `<strong>${pct(r)}</strong>` +
                `<small class="muted">${m.trades}笔${m.win_rate_pct != null ? ` · 胜${m.win_rate_pct}%` : " · 空仓避险"}</small>` +
                `</div>`
              );
            })
            .join("") +
          `</div>`
        : "";
      const tacticHtml = (res.tactic_breakdown || []).length
        ? "<h3>各超短战法实盘复利净利贡献拆解（已闭环计入股性过滤·断魂规避·四相心电控仓）</h3>" +
          table(
            ["战法分仓模块", "成交笔数", "实盘胜率", "单笔平均净收益", "累计净盈亏贡献"],
            res.tactic_breakdown.map((tb) => [
              `<b>${esc(tb.tactic)}</b>`,
              `${tb.trades} 笔`,
              `${tb.win_rate_pct}%`,
              pct(tb.avg_ret_pct),
              `<b class="mono ${tb.net_pnl_yuan > 0 ? "up" : tb.net_pnl_yuan < 0 ? "down" : ""}">${tb.net_pnl_yuan > 0 ? "+" : ""}${Number(tb.net_pnl_yuan).toLocaleString("zh-CN")} 元</b>`,
            ]),
          )
        : "";
      resBox.innerHTML =
        stats([
          ["回测区间 & 闭环拦截", `${esc(res.span)}<br><small>滤渣男股 ${res.dna_filtered_count ?? 0}次 · 避断魂 ${res.kill_zone_blocked_days ?? 0}日</small>`],
          ["承接确认+刹车期末净值", `<b>${Number(res.final_equity).toLocaleString("zh-CN")} 元</b><br><small>对照09:30盲买 ${Number(res.blind_open_final_equity ?? res.final_equity).toLocaleString("zh-CN")} 元</small>`],
          ["总收益率 / 闭环风控增益", `${pct(res.total_return_pct)}<br><small>较盲买保护 ${pct(res.intraday_confirm_gain_pct)}</small>`],
          ["交易摩擦损耗审计", `-${res.friction_erosion_pct ?? 0}%<br><small>税佣滑点 ${Number(res.total_friction_yuan || 0).toLocaleString("zh-CN")}元 (零摩擦 ${pct(res.zero_friction_return_pct)})</small>`],
          ["同期沪深300 / 超额Alpha", `${pct(res.benchmark_return_pct)}<br><small>Alpha ${pct(res.alpha_pct)}</small>`],
          ["最大回撤 / 夏普", `${pct(res.max_drawdown_pct)}<br><small>Sharpe ${esc(res.sharpe)}</small>`],
          ["成交笔数 / 胜率", `${res.total_trades} 笔 / ${res.win_rate_pct ?? "—"}%`],
          ["盈亏比", esc(res.profit_factor ?? "—")],
        ]) +
        (res.note ? `<p class="hint">${esc(res.note)}</p>` : "") +
        (res.curve?.length > 1
          ? '<p class="muted"><span class="tag">青绿线：全闭环承接确认+刹车净值</span>　<span style="color:var(--amber)"><b>琥珀线：09:30开盘盲买净值</b></span>　灰线：同期沪深300基准（鼠标悬停看每日净值）</p>' +
            chart(res.curve, ["equity", "blind_open_equity", "benchmark"], {
              equity: "全闭环净值",
              blind_open_equity: "09:30盲买",
              benchmark: "沪深300",
            }) +
            '<p class="muted" style="margin-top:8px"><span class="pill pill-danger">水下回撤深度曲线 (Drawdown %)</span>　检验股性排雷、断魂规避、心电控仓与连亏刹车对回撤的控制力：</p>' +
            chart(res.curve, ["drawdown_pct"], { drawdown_pct: "水下回撤%" }, ["#fb7185"])
          : "") +
        tacticHtml +
        monthHtml +
        "<h3>最近 25 笔模拟成交明细</h3>" +
        table(
          ["信号日", "标的", "触发战法", "当时周期", "买入价", "卖出价", "股数", "单笔净盈亏", "净收益率", "出场原因"],
          (res.recent_trades || []).map((t) => [
            esc(t.signal_date),
            stockLink(t.code, t.name || ""),
            esc(t.tactic),
            esc(t.state),
            esc(t.buy_price),
            esc(t.sell_price),
            t.shares,
            `<span class="${t.net_pnl > 0 ? "up" : t.net_pnl < 0 ? "down" : ""}">${t.net_pnl > 0 ? "+" : ""}${t.net_pnl}元</span>`,
            pct(t.ret_pct),
            esc(t.reason),
          ]),
        );
      bindInteractiveCharts(resBox);
    } catch (e) {
      resBox.innerHTML = `<p class="up">${esc(e.message)}</p>`;
    } finally {
      btn.disabled = false;
    }
  };
}

/* ---------------- T+1 Holdings with Volume-Price Lock / Partial / Exit Signals ---------------- */
function getHoldings() {
  try {
    return JSON.parse(store.getItem("lab.holdings") || "[]");
  } catch {
    return [];
  }
}

async function refreshHoldingsBox() {
  const host = $("holdings-box");
  if (!host) return;
  const list = getHoldings();
  if ($("cnt-holdings")) $("cnt-holdings").textContent = String(list.length);
  const addHoldBtn = `<button type="button" class="ghost" data-open-pos-drawer="1">➕ 录入实盘持仓</button>`;
  if (!list.length) {
    host.innerHTML = box(
      "我的 T+1 实盘持仓 · 量价锁仓与保本防守线管理",
      '<p class="muted" style="margin:0">暂无登记持仓。点击右上角「➕ 录入实盘持仓」，或直接点击任意选股池/五关体检抽屉中的「+持仓」按钮一键带入跟踪。</p>',
      "holdings",
      addHoldBtn,
    );
    applySectionFilter();
    return;
  }
  try {
    const res = await api("holdings", { sentiment_state: sentState, positions: list });
    host.innerHTML = box(
      "我的 T+1 实盘持仓 · 量价锁仓 / 乖离止盈 / 最低5元佣金保本管理（环境：" + esc(sentState || "未知") + "）",
      table(
        [
          "标的 / 模式",
          "买入日 / 均价 / 股数",
          "最新参考价",
          "单笔 / 底仓总保本",
          "已落袋 / 总净盈亏",
          "量价锁仓 & 乖离指令",
          "纪律防守线",
          "T+1状态 & 结论",
          "盘中处置预案",
          "操作",
        ],
        res.items.map((p, idx) => {
          const hasRealized = Number(p.realized_pnl || 0) !== 0;
          const beCell = hasRealized
            ? `${esc(p.breakeven_price)}<br><small>底仓保本 <b>${esc(p.remaining_breakeven)}</b></small>`
            : esc(p.breakeven_price);
          const pnlCell = hasRealized
            ? `${pct(p.total_net_pnl_pct)}<br><small>落袋 ${p.realized_pnl > 0 ? "+" : ""}${p.realized_pnl}元｜总 ${p.total_net_pnl_yuan > 0 ? "+" : ""}${p.total_net_pnl_yuan}元</small>`
            : `${pct(p.net_pnl_pct)}<br><small>${p.total_net_pnl_yuan > 0 ? "+" : ""}${p.total_net_pnl_yuan}元</small>`;
          return [
            `${stockLink(p.code, p.name)}<br><small class="muted">${esc(p.pattern)}</small>`,
            `${esc(p.buy_date)} / ${esc(p.buy_price)}<br><small>${p.shares}股${p.initial_shares > p.shares ? " (初" + p.initial_shares + ")" : ""}</small>`,
            `${esc(p.ref_price)}<br><small>${esc(p.ref_source)} ${pct(p.day_change_pct)}</small>`,
            beCell,
            pnlCell,
            badgeify(p.vp_signal || "—"),
            `<b>${esc(p.active_stop)}</b><br><small>${esc(p.stop_type)}</small>`,
            `${esc(p.t1_status)}<br>${badgeify(p.verdict)}`,
            esc(p.action),
            `<button data-t-pos="${idx}" data-ref="${p.ref_price}">减仓/做T</button> <button data-del-pos="${idx}">删除</button>`,
          ];
        }),
        [5, 8],
      ) + '<div id="t-trade-panel"></div>',
      "holdings",
      addHoldBtn,
    );
    applySectionFilter();
    host.querySelectorAll("[data-del-pos]").forEach((btn) => {
      btn.onclick = () => {
        const cur = getHoldings();
        cur.splice(+btn.dataset.delPos, 1);
        store.setItem("lab.holdings", JSON.stringify(cur));
        refreshHoldingsBox();
      };
    });
    host.querySelectorAll("[data-t-pos]").forEach((btn) => {
      btn.onclick = () => {
        const idx = +btn.dataset.tPos,
          refPx = Number(btn.dataset.ref || 0),
          cur = getHoldings(),
          item = cur[idx];
        if (!item) return;
        const half = Math.max(100, Math.floor(item.shares / 200) * 100);
        const panel = $("t-trade-panel");
        panel.innerHTML =
          `<div class="tools" style="margin-top:12px;padding-top:12px;border-top:1px solid var(--rule)">` +
          `<b>${esc(item.code)} 分批减仓 / 记做T</b>` +
          `<label>类型<select id="tt-mode"><option value="reduce">分批减仓止盈/止损</option><option value="t">盘中做T(股数不变)</option></select></label>` +
          `<label>股数<input id="tt-qty" type="number" step="100" min="100" value="${half}" style="width:92px"/></label>` +
          `<label>卖出成交价<input id="tt-sell" type="number" step="0.001" value="${refPx || item.buy_price}" style="width:98px"/></label>` +
          `<label id="tt-buy-wrap" hidden>做T接回价<input id="tt-buyback" type="number" step="0.001" value="${item.buy_price}" style="width:98px"/></label>` +
          `<button type="button" class="primary" id="tt-save">确认记账并重算底仓保本价</button>` +
          `<button type="button" id="tt-cancel">取消</button></div>`;
        $("tt-mode").onchange = (ev) => {
          $("tt-buy-wrap").hidden = ev.target.value !== "t";
        };
        $("tt-cancel").onclick = () => {
          panel.innerHTML = "";
        };
        $("tt-save").onclick = () => {
          const mode = $("tt-mode").value,
            q = Math.round(Number($("tt-qty").value || 0)),
            sellPx = Number($("tt-sell").value || 0),
            buyBackPx = Number($("tt-buyback").value || 0),
            etf = /^(51|56|58|15)/.test(item.code);
          if (!(q >= 100) || !(sellPx > 0)) {
            $("status").textContent = "请输入至少 100 股的有效股数与卖出成交价";
            return;
          }
          const sellAmt = sellPx * q,
            sellFee = Math.max(5, sellAmt * 0.0003) + (etf ? 0 : sellAmt * 0.0005);
          if (mode === "t") {
            if (!(buyBackPx > 0)) {
              $("status").textContent = "请输入有效的做T接回成交价";
              return;
            }
            const buyAmt = buyBackPx * q,
              buyFee = Math.max(5, buyAmt * 0.0003),
              netDiff = +((sellPx - buyBackPx) * q - sellFee - buyFee).toFixed(2);
            item.realized_pnl = +((item.realized_pnl || 0) + netDiff).toFixed(2);
            store.setItem("lab.holdings", JSON.stringify(cur));
            $("status").textContent = `${item.code} 已记做T ${q}股，净落袋 ${netDiff > 0 ? "+" : ""}${netDiff} 元（已扣双边最低5元佣金与印花税）。`;
          } else if (q >= item.shares) {
            const initQty = Math.max(item.shares, item.initial_shares || item.shares),
              entryShareFee = Math.max(5, item.buy_price * initQty * 0.0003) * (item.shares / initQty),
              finalNet = +((sellPx - item.buy_price) * item.shares - sellFee - entryShareFee + (item.realized_pnl || 0)).toFixed(2),
              finalPct = +((finalNet / Math.max(1, item.buy_price * initQty)) * 100).toFixed(2);
            cur.splice(idx, 1);
            store.setItem("lab.holdings", JSON.stringify(cur));
            api("journal", { code: item.code, pnl_pct: finalPct, pnl_yuan: finalNet, note: "持仓清仓自动记账" })
              .then(() => refreshAlertsBrakeBox())
              .catch(() => {});
            $("status").textContent = `${item.code} 已清仓，累计净盈亏 ${finalNet > 0 ? "+" : ""}${finalNet} 元（已写入孤独牛背回撤刹车账本）。`;
          } else {
            const initQty = Math.max(item.shares, item.initial_shares || item.shares),
              entryLegFee = Math.max(5, item.buy_price * initQty * 0.0003) * (q / initQty),
              deltaNet = +((sellPx - item.buy_price) * q - sellFee - entryLegFee).toFixed(2);
            item.initial_shares = initQty;
            item.shares -= q;
            item.realized_pnl = +((item.realized_pnl || 0) + deltaNet).toFixed(2);
            store.setItem("lab.holdings", JSON.stringify(cur));
            $("status").textContent = `${item.code} 已减仓 ${q}股（落袋 ${deltaNet > 0 ? "+" : ""}${deltaNet} 元），剩余 ${item.shares}股底仓保本线已更新。`;
          }
          refreshHoldingsBox();
        };
      };
    });
  } catch (e) {
    host.innerHTML = box("我的 T+1 实盘持仓管理", `<p class="muted">${esc(e.message)}</p>`, "holdings");
  }
}

async function refreshAlertsBrakeBox() {
  const host = $("alerts-box");
  if (!host) return;
  try {
    const data = await api("alerts?limit=8");
    const ab = data.account_brake || {};
    const abCls = ab.mode === "halt" ? "banner alert" : ab.mode === "half" ? "banner caution" : "banner";
    const alertsHtml = (data.items || []).length
      ? "<p><b>🔔 最近主动风控与异动推送：</b><br>" +
        data.items
          .slice(0, 5)
          .map((a) => `<small>[${esc(a.time.slice(5, 16))} · ${esc(a.level)}] <b>${esc(a.title)}</b> — ${esc(a.body)}</small>`)
          .join("<br>") +
        "</p>"
      : '<p class="muted">暂无未读高危预警（00:00公告雷、09:26撤单诱多、09:45破均线与持仓破止损触发时自动推送 macOS 桌面通知及 Webhook）。</p>';
    const trList = (ab.recent_trades || []).length
      ? "<p class='muted'>最近实盘平仓归因：" +
        ab.recent_trades
          .map((t) => {
            const pTag = t.in_plan === true ? "🎯计划内" : t.in_plan === false ? "⚡手痒野单" : "";
            const envTag = t.state && t.state !== "未归档日" ? ` ${t.state}${t.thermo != null ? t.thermo + "°" : ""}` : "";
            return `<b>${esc(t.code)}</b> ${pct(t.pnl_pct)}<small>[${esc((pTag + envTag).trim() || t.date || "已记")}]</small>`;
          })
          .join("　·　") +
        "</p>"
      : "";
    const dm = ab.demon_diagnosis;
    const demonHtml = dm
      ? `<div style="margin:10px 0;padding:10px 12px;border-radius:10px;background:var(--bg-soft);border:1px solid var(--rule-soft)">` +
        `<b>🪞 游资超短三大心魔归因镜（共审计 ${dm.total_trades} 笔实盘 · 总胜率 ${dm.overall_win_rate_pct}%）</b>` +
        stats([
          [
            "🎯 模式内计划单",
            `${dm.in_plan_stats.count} 笔 · ${pct(dm.in_plan_stats.avg_pct)}<br><small>胜率 ${dm.in_plan_stats.win_rate_pct ?? "—"}%</small>`,
          ],
          [
            "⚡ 模式外手痒野单",
            `${dm.off_plan_stats.count} 笔 · ${pct(dm.off_plan_stats.avg_pct)}<br><small>胜率 ${dm.off_plan_stats.win_rate_pct ?? "—"}%</small>`,
          ],
          [
            "❄ 低温/退潮逆势出手",
            `${dm.cold_regime_stats.count} 笔 · ${pct(dm.cold_regime_stats.avg_pct)}<br><small>回暖主升期 ${pct(dm.warm_regime_stats.avg_pct)}</small>`,
          ],
          [
            "⚖ 止盈 vs 割肉盈亏比",
            `<span class="up">+${dm.avg_win_pct}%</span> / <span class="down">${dm.avg_loss_pct}%</span><br><small>防赚小钱跑亏大钱扛</small>`,
          ],
        ]) +
        (dm.demon_alerts || []).map((a) => `<div style="font-size:12.5px;margin-top:3px">${esc(a)}</div>`).join("") +
        `</div>`
      : "";
    const importFold =
      `<details class="toolbar-fold"><summary>📥 粘贴券商交割单 / 批量平仓记录（100%本地离线配对买卖扣税佣 + 自动对照当晚作战单揪心魔）▾</summary>` +
      `<div style="margin-top:8px"><textarea id="jn-import-txt" class="import-box" placeholder="支持直接粘贴券商导出交割单文本（自动按FIFO配对买卖并扣最低5元佣金+印花税）：&#10;2026-12-23  002439  证券买入  15.20  1000&#10;2026-12-24  002439  证券卖出  16.35  1000&#10;或简明单行战绩：2026-12-25 002104 -3.8 -380"></textarea>` +
      `<div class="line" style="margin-top:6px"><button type="button" class="primary" id="jn-import-btn">⚡ 本地解析导入并诊断超短心魔</button>` +
      `<small class="muted">数据仅存于本地 data/close_cache/trade_journal.json，绝不上传任何外部服务器</small></div></div></details>`;
    host.innerHTML = box(
      "孤独牛背风控 · 账户连亏刹车 · 超短心魔解剖台 & 预警中心",
      `<div class="${abCls}"><b>${esc(ab.headline || "账户状态健康")}</b>（仓位缩放系数：<b>${ab.pos_scale ?? 1}x</b>）<br><small>${esc(ab.advice || "")}</small></div>` +
        demonHtml +
        trList +
        '<div class="tools">' +
        '<label>平仓代码<input id="jn-code" maxlength="6" placeholder="002439" style="width:92px"/></label>' +
        '<label>单笔净盈亏(%)<input id="jn-pct" type="number" step="0.1" placeholder="-3.5" style="width:92px"/></label>' +
        '<label>交易性质<select id="jn-plan"><option value="auto">自动对照昨晚作战单</option><option value="yes">🎯 模式内计划单</option><option value="no">⚡ 盘中手痒野单</option></select></label>' +
        '<button type="button" id="jn-add">记入战绩更新刹车</button>' +
        (ab.recorded_trades ? '<button type="button" id="jn-reset">重置账本</button>' : "") +
        "</div>" +
        importFold +
        alertsHtml,
      "holdings",
    );
    applySectionFilter();
    if ($("jn-add")) {
      $("jn-add").onclick = async () => {
        const c = ($("jn-code").value || "").trim(),
          p = Number($("jn-pct").value),
          planSel = $("jn-plan")?.value || "auto";
        if (!/^\d{6}$/.test(c) || Number.isNaN(p)) {
          $("status").textContent = "请输入6位股票代码与有效盈亏百分比";
          return;
        }
        const payload = { code: c, pnl_pct: p };
        if (planSel === "yes") payload.in_plan = true;
        if (planSel === "no") payload.in_plan = false;
        await api("journal", payload);
        load("sentiment");
      };
    }
    if ($("jn-import-btn")) {
      $("jn-import-btn").onclick = async () => {
        const raw = ($("jn-import-txt")?.value || "").trim();
        if (!raw) {
          $("status").textContent = "请先粘贴交割单或平仓记录文本";
          return;
        }
        try {
          const res = await api("journal/import", { raw_text: raw });
          $("status").textContent = `已本地配对导入 ${res.imported_count} 笔实盘记录，连亏刹车与超短心魔诊断已更新！`;
          load("sentiment");
        } catch (err) {
          $("status").textContent = err.message;
        }
      };
    }
    if ($("jn-reset")) {
      $("jn-reset").onclick = async () => {
        await fetch("/api/v1/close-lab/journal", { method: "DELETE" });
        load("sentiment");
      };
    }
  } catch {
    host.innerHTML = "";
  }
}

/* ---------------- Section Filter & Sentiment Main Cockpit ---------------- */
function applySectionFilter() {
  if (tab !== "sentiment") return;
  document.querySelectorAll("#sent-subnav button").forEach((b) => {
    b.setAttribute("aria-pressed", b.dataset.sec === activeSection);
  });
  out.querySelectorAll("[data-zone-only]").forEach((el) => {
    el.hidden = activeSection !== "all";
  });
  out.querySelectorAll("[data-sec-box]").forEach((el) => {
    const sec = el.dataset.secBox;
    el.hidden = activeSection !== "all" && sec !== activeSection;
  });
}

function syncArchiveSelect(x) {
  sentState = x.state;
  sentDay = x.date;
  $("sent-day").value = x.date;
  if (Array.isArray(x.archived_dates) && x.archived_dates.length) {
    sentArchives = x.archived_dates;
    const sel = $("sent-archive");
    sel.replaceChildren(new Option("已存档日期（共 " + sentArchives.length + " 日）", ""));
    for (const d of sentArchives) sel.add(new Option(d, d, false, d === x.date));
  }
}

function showSentiment(x) {
  lastSentimentData = x;
  syncArchiveSelect(x);
  const m = x.metrics || {},
    pb = x.playbook || {},
    mc = pb.master_council || {},
    num = (v, d = 0) => (v == null ? "—" : Number(v).toFixed(d)),
    rate = (v) => (v == null ? "—" : (100 * v).toFixed(1) + "%"),
    names = { heat: "热度 H", feedback: "反馈 F", loss: "亏钱 L" };
  const tm = x.theme_meta || {};
  const themeMode =
    tm.mode === "ai" ? `AI 归并（${tm.model || "模型/Agent"}）` : tm.mode === "dict" ? "主线词典归并" : "规则拆词";

  const hVal = x.scores?.heat?.value ?? 50,
    fVal = x.scores?.feedback?.value ?? 50,
    lVal = x.scores?.loss?.value ?? 50,
    thermo = mc.thermometer ?? Math.round(0.35 * hVal + 0.4 * fVal + 0.25 * (100 - lVal));

  const series = (x.series || []).filter((r) => r.feedback != null && r.loss != null);
  const q = x.quadrant;
  const promo = [1, 2, 3, 4]
    .map((k) => `${k === 4 ? "4+" : k}板 ${m["p" + k + "h"] ?? "—"}/${m["p" + k + "n"] ?? "—"}`)
    .join("　");

  const zoneHead = (numStr, title, hint = "") =>
    `<div class="zone-head" data-zone-only="all"><b><span class="zone-num">${numStr}</span>${esc(title)}</b>${hint ? `<small class="muted">${esc(hint)}</small>` : ""}</div>`;

  const totalPositivePicks =
    (pb.daban_pool || []).length +
    (pb.rebound_wrap_pool || []).length +
    (pb.second_wave_pool || []).length +
    (pb.low_suck_pool || []).length +
    (pb.elastic_20cm_pool || []).length;
  if ($("cnt-playbook")) $("cnt-playbook").textContent = String(totalPositivePicks);
  if ($("cnt-ladder")) $("cnt-ladder").textContent = `${num(m.max_board)}板`;

  const nvChip = x.night_veto_review
    ? `<span class="pill ${x.night_veto_review.vetoed_count > 0 ? "pill-danger" : "pill-sea"}">00:00公告扫描 ${x.night_veto_review.scanned_codes}只 · 否决 ${x.night_veto_review.vetoed_count}只</span>`
    : "";

  const cockpitBox = box(
    `短线情绪周期总览驾驶舱 · ${x.date}`,
    `<div class="cockpit-grid">` +
      `<div class="gauge-card">` +
      renderThermometerSvg(thermo) +
      `<div style="margin-top:2px"><span class="pill pill-up" style="font-size:12.5px">${esc(x.state)}</span> ` +
      `<span class="pill pill-sea">总仓 ${esc(pb.regime?.total_pos_cap || "—")}</span></div>` +
      `<small class="muted" style="margin-top:5px;line-height:1.4">${esc(mc.thermometer_zone || x.reason)}</small>` +
      `</div>` +
      `<div>` +
      stats([
        ["涨停 / 炸板 / 跌停", `<span class="up">${num(m.zt)}</span> / ${num(m.zb)} / <span class="down">${num(m.dt)}</span>`],
        ["炸板率 / 最高板", `${rate(m.break_rate)} / <b>${num(m.max_board)}板</b>`],
        ["昨涨停溢价 / 收盘", `${pct(m.fb_open)} / ${pct(m.fb_close)}`],
        ["大面率 / 失败回撤", `${rate(m.fb_bigloss)} / ${pct(m.lb_fail)}`],
      ]) +
      `<div class="meters-2x2">` +
      renderMeterBar("热度 H", hVal, "#f59e0b") +
      renderMeterBar("赚钱反馈 F", fVal, "#ff4d4f") +
      renderMeterBar("亏钱效应 L", lVal, "#10b981") +
      renderMeterBar("电风扇轮动", x.market_meta?.fan_index ?? 50, "#a78bfa") +
      `</div>` +
      `<small class="muted" style="display:block"><b>判定：</b>${esc(x.reason)}　｜　<b>反证：</b>${esc(x.contra)}　｜　<b>晋级：</b><span class="mono">${esc(promo)}</span></small>` +
      (x.adaptive_calibration?.headline ? `<small class="muted" style="display:block;margin-top:2px">${esc(x.adaptive_calibration.headline)}${q ? `　·　${esc(q.index + "×" + q.short + "：" + q.text)}` : ""}</small>` : "") +
      `</div>` +
      (series.length > 1
        ? `<div class="cockpit-chart-card">` +
          `<div class="line" style="justify-content:space-between;margin-bottom:2px"><small><b>近 60 日情绪博弈剪刀差</b></small><small><span class="up">● 反馈 F</span>　<span class="down">● 亏钱 L</span></small></div>` +
          chart(series, ["feedback", "loss"], { feedback: "赚钱反馈 F", loss: "亏钱效应 L" }, ["#ff4d4f", "#10b981"], true) +
          `</div>`
        : "") +
      `</div>` +
      renderIntradayEcgStrip(x.battle_anatomy?.intraday_ecg),
    "all",
    nvChip,
  );

  const themesBox = renderUnifiedThemesBox(x.themes, x.battle_anatomy, themeMode);

  const scoreRows = Object.entries(x.scores).flatMap(([k, s]) =>
    Object.values(s.components).map((c) => [
      esc(names[k]),
      esc(c.label),
      esc(c.value == null ? "—" : +Number(c.value).toFixed(4)),
      num(c.pct) + (c.direction < 0 ? "（取 100−分位）" : ""),
    ]),
  );

  const frozenDetails = box(
    "更多底层审计明细（冻结候选池 P1-P6 · 转折节点 · 昨日回顾 · H/F/L子分与数据自检）",
    `<details class="toolbar-fold" style="border-top:0;margin-top:0;padding-top:0"><summary>展开查看底层 17 只冻结候选池、节点 N1-N8 与昨日计划归因明细 ▾</summary>` +
      `<div style="margin-top:12px"><h3>① 冻结候选池（排雷席位 · 量价阶梯 · 控异动限高价 · T+1 预案）</h3>` +
      table(
        ["标的", "模式", "入池理由", "门控/排雷", "量价阶梯 & 席位鉴毒 & 控异动", "开盘窗口 / 止损 / 上限", "T+1 去弱与锁仓预案"],
        x.candidates.map((c) => {
          const e = c.plan?.entry || {},
            t1 = c.plan?.t1_plan || {},
            vpTxt = c.vp_pattern ? `${c.vp_pattern}(BIAS5 ${c.bias5_pct ?? 0}%)｜` : "",
            cap = c.safe_max_price && c.safe_max_pct != null && c.safe_max_pct < 25 ? `｜限高 ${c.safe_max_price}元` : "",
            chip = c.chip_tag ? `｜${c.chip_tag}` : "";
          return [
            stockLink(c.code, c.name),
            esc(c.pattern + " " + c.pattern_name),
            esc(c.why),
            badgeify(c.status),
            badgeify(vpTxt + (c.seat_tag || "未上榜") + cap + chip),
            esc(e.window ? `${e.window}｜止损 -${e.stop_loss_pct}%｜上限 ${e.max_pos_pct}%` : c["符合"]),
            esc((c.lock_signal ? c.lock_signal + "；" : "") + (t1.weak ? `${t1.weak}` : c["不符合"])),
          ];
        }),
        [2, 3, 4, 5, 6],
      ) +
      `<div class="grid" style="margin-top:12px"><div><h3>② 昨日计划回顾（${esc(x.prev_date)}）</h3>` +
      table(
        ["标的", "模式", "当时门控", "今日结果", "定量自动归因"],
        x.review.map((r) => [stockLink(r.code, r.name), esc(r.pattern), r.allowed ? "允许" : "屏蔽", esc(r.result), badgeify(r.attribution)]),
        [4],
      ) +
      `</div><div><h3>③ 情绪转折节点 & 子分分位</h3>` +
      table(["编号", "节点", "对象", "证据"], x.nodes.map((n) => [n.id, n.name, n.subject, n.evidence].map(esc)), [3]) +
      `<div style="margin-top:8px">${table(["子分", "指标", "原值", "250日分位"], scoreRows)}</div>` +
      `</div></div></div></details>`,
    "backtest",
  );

  lastAuctionData = x.auction_review || null;
  lastOpeningData = x.opening_review || null;

  out.innerHTML =
    cockpitBox +
    zoneHead("02", "明日实战选股作战池", "按当前周期主推池默认聚焦 · 点击任意股票唤起五关体检") +
    renderPlaybookBox(x.playbook, x.date) +
    zoneHead("03", "连板天梯 · 断魂身位解剖与主线五日流转", "左看晋级金字塔 · 右避核按钮重灾层 · 下锁分歧回流二波") +
    renderRadarBox(x.radar, x.battle_anatomy) +
    themesBox +
    zoneHead("04", "顶级游资名家会诊与近期流行战法雷达", "四大游资心法实时把脉 + 近10日全市场赚钱效应探针") +
    renderMasterCouncilBox(mc) +
    renderMarketMetaBox(x.market_meta) +
    zoneHead("05", "盘中实时脉搏与早盘双节点去伪存真", "09:25 集合竞价 & 09:45 分时均线(VWAP)承接验证") +
    '<div id="live-box"></div>' +
    '<div id="verify-box"></div>' +
    zoneHead("06", "T+1 实盘持仓 · 心魔刹车与十万复利账本", "量价锁仓信号 · 交割单本地归因 · 全市场真实摩擦回测") +
    '<div id="holdings-box"></div>' +
    '<div id="alerts-box"></div>' +
    '<div id="ledger-box"></div>' +
    '<div id="account-bt-box"></div>' +
    frozenDetails;

  bindInteractiveCharts(out);
  bindPlaybookInteractions();
  refreshVerifyBox();
  applySectionFilter();
  refreshAlertsBrakeBox();
  refreshHoldingsBox();
  refreshLedgerBox();
  initAccountBacktestBox();
  if (!sentDay || sentDay === sentArchives[0]) refreshLiveBox(false);
  syncLiveTimer();
}

function bindPlaybookInteractions() {
  const tabs = $("playbook-tabs");
  if (tabs) {
    tabs.querySelectorAll("[data-ptab]").forEach((btn) => {
      btn.onclick = () => {
        activePoolTab = btn.dataset.ptab;
        tabs.querySelectorAll("[data-ptab]").forEach((b) => b.classList.toggle("active", b.dataset.ptab === activePoolTab));
        out.querySelectorAll("[data-psec]").forEach((sec) => {
          sec.hidden = activePoolTab !== "all" && sec.dataset.psec !== activePoolTab;
        });
      };
    });
  }
  const copyBtn = $("copy-playbook-btn");
  if (copyBtn && lastSentimentData?.playbook) {
    copyBtn.onclick = async () => {
      const md = buildPlaybookMarkdown(lastSentimentData.playbook, lastSentimentData.date);
      try {
        await navigator.clipboard.writeText(md);
        copyBtn.textContent = "✓ 已复制明日作战单";
        setTimeout(() => {
          copyBtn.textContent = "📋 一键复制明日作战单";
        }, 2000);
      } catch {
        $("status").textContent = "浏览器剪贴板受限，请手动选择复制";
      }
    };
  }
}

/* ---------------- 5-Gate Stock Forensic Checkup Drawer ---------------- */
function closeDrawer() {
  $("checkup-drawer").hidden = true;
  $("drawer-backdrop").hidden = true;
}
if ($("dr-close")) $("dr-close").onclick = closeDrawer;
if ($("drawer-backdrop")) $("drawer-backdrop").onclick = closeDrawer;
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("checkup-drawer").hidden) closeDrawer();
});

async function openCheckupDrawer(code) {
  const c = String(code || "").trim().slice(0, 6);
  if (!/^\d{6}$/.test(c)) return;
  $("drawer-backdrop").hidden = false;
  $("checkup-drawer").hidden = false;
  $("dr-title").textContent = `${c} · 正在运行短线五关体检…`;
  $("dr-sub").textContent = "正在核查量价阶梯、MACD/BIAS5、龙虎榜席位、控异动限高与财务公告雷…";
  $("dr-body").innerHTML = '<p class="muted">正在实时调取五关鉴毒引擎，请稍候…</p>';
  $("dr-foot").innerHTML = "";
  try {
    const qs = tab === "sentiment" && sentDay ? `?day=${encodeURIComponent(sentDay)}` : "";
    const d = await api(`checkup/${c}${qs}`);
    const vp = d.volume_price || {},
      abn = d.abnormal_chips || {},
      dna = d.stock_dna || {};
    $("dr-title").textContent = `${d.code} ${d.name}　${d.close}元 (${d.ret_pct > 0 ? "+" : ""}${d.ret_pct}%)`;
    $("dr-sub").textContent = `基准日 ${d.date} · 成交 ${d.amount_yi}亿${d.board_num ? ` · ${d.board_num}连板` : ""}${d.theme ? ` · [${d.theme}]` : ""}`;

    const bannerCls = d.hard_vetoes?.length ? "banner alert" : d.score >= 74 ? "banner" : "banner caution";
    const chipPct = Math.min(100, Math.round(Number(abn.overhead_chip_pct || 0)));
    const dnaHtml = dna.dna_badge
      ? `<div class="dna-card">` +
        `<div class="line" style="justify-content:space-between"><b>🧬 近一年涨停股性基因血统鉴定</b>${badgeify(dna.dna_badge)}</div>` +
        `<small style="display:block;margin-top:4px;color:var(--ink-2)">${esc(dna.dna_verdict)}</small>` +
        `</div>`
      : "";

    $("dr-body").innerHTML =
      `<div class="${bannerCls}">` +
      `<div class="line" style="justify-content:space-between"><b>${esc(d.verdict)}</b>${scoreBadge(d.score)}</div>` +
      `<small style="display:block;margin-top:4px">${esc(d.action)}</small></div>` +
      dnaHtml +
      stats([
        ["量价定性", `<small>${badgeify(vp.vp_pattern || "—")}</small>`],
        ["5日量比 / 较昨量", `${vp.vol_ratio_5d ?? "—"}x / ${vp.prev_vol_mult ?? "—"}x`],
        ["5日乖离 BIAS5", `${vp.bias5_pct != null ? (vp.bias5_pct > 0 ? "+" : "") + vp.bias5_pct + "%" : "—"}`],
        ["MACD / RSI6", `<small>${esc(vp.macd_state || "—")}<br>RSI6=${vp.rsi6 ?? "—"}</small>`],
      ]) +
      `<div style="margin:8px 0 14px">` +
      `<small class="muted">60日上方左峰套牢盘阻力占比：<b>${chipPct}%</b>（&lt;10%为筹码真空突破，≥32%为重压区）</small>` +
      `<div class="meter-track" style="margin-top:4px"><div class="meter-fill" style="width:${chipPct}%;background:${chipPct >= 32 ? "var(--up)" : "#14b8a6"}"></div></div>` +
      `</div>` +
      (d.gates || [])
        .map((g) => {
          const icon = g.status === "pass" ? "✓" : g.status === "warn" ? "⚠" : "✗";
          return (
            `<div class="gate-card ${esc(g.status)}">` +
            `<div class="line" style="justify-content:space-between"><b>${icon} ${esc(g.gate)}</b>` +
            `<span class="pill ${g.status === "pass" ? "pill-sea" : g.status === "warn" ? "pill-amber" : "pill-danger"}">${
              g.status === "pass" ? "通过" : g.status === "warn" ? "留意" : "拦截"
            }</span></div>` +
            `<div style="margin-top:4px;font-weight:550">${esc(g.summary)}</div>` +
            `<small class="muted">${esc(g.detail)}</small>` +
            `</div>`
          );
        })
        .join("");

    $("dr-foot").innerHTML =
      `<button type="button" class="primary" id="dr-go-research">📈 日线与财务研究</button>` +
      `<button type="button" id="dr-add-hold">➕ 按 ${esc(d.close)}元 加入 T+1 持仓</button>` +
      `<button type="button" id="dr-go-replay">🔁 回测该股策略</button>`;

    $("dr-go-research").onclick = () => {
      closeDrawer();
      $("code").value = d.code;
      changeCode();
      load("research");
    };
    $("dr-add-hold").onclick = () => {
      quickAddHolding(d.code, d.close);
      closeDrawer();
    };
    $("dr-go-replay").onclick = () => {
      closeDrawer();
      $("code").value = d.code;
      changeCode();
      load("replay");
    };
  } catch (e) {
    $("dr-title").textContent = `${c} · 五关体检加载失败`;
    $("dr-sub").textContent = "请检查网络或收盘数据同步状态后重试";
    $("dr-body").innerHTML = `<div class="banner alert">${esc(e.message)}</div>`;
    $("dr-foot").innerHTML = `<button type="button" class="primary" id="dr-retry">🔄 重新运行五关体检</button>`;
    $("dr-retry").onclick = () => openCheckupDrawer(c);
  }
}

function quickAddHolding(code, refPrice, patternCode = "P1") {
  const c = String(code || "").slice(0, 6);
  if (!/^\d{6}$/.test(c)) return;
  const d = $("pos-date").value || sentDay || new Date().toISOString().slice(0, 10);
  const px = Number(refPrice || 0);
  const pat = ["P1", "P2", "P3", "P4", "P5", "P6"].includes(patternCode) ? patternCode : "P1";
  if (px > 0) {
    const cur = getHoldings().filter((x) => !(x.code === c && x.buy_date === d));
    cur.unshift({ code: c, buy_date: d, buy_price: px, shares: 1000, pattern: pat });
    store.setItem("lab.holdings", JSON.stringify(cur.slice(0, 20)));
    $("status").textContent = `已将 ${c}（买入价 ${px} 元，默认 1000 股，战法 ${pat}）加入「我的 T+1 实盘持仓跟踪」！`;
    if (tab !== "sentiment") {
      load("sentiment");
    } else {
      activeSection = "holdings";
      applySectionFilter();
      refreshHoldingsBox();
    }
  } else {
    const drawer = $("pos-entry-drawer");
    if (drawer) {
      drawer.hidden = false;
      drawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    $("pos-code").value = c;
    if ($("pos-pattern")) $("pos-pattern").value = pat;
    $("pos-price").focus();
  }
}

if ($("pos-drawer-close")) {
  $("pos-drawer-close").onclick = () => {
    $("pos-entry-drawer").hidden = true;
  };
}

// Global click delegation for stock links & quick-add holding buttons
document.addEventListener("click", (e) => {
  const openPos = e.target.closest("[data-open-pos-drawer]");
  if (openPos) {
    e.preventDefault();
    const drawer = $("pos-entry-drawer");
    if (drawer) {
      drawer.hidden = !drawer.hidden;
      if (!drawer.hidden) {
        drawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
        $("pos-code")?.focus();
      }
    }
    return;
  }
  const chk = e.target.closest("[data-checkup]");
  if (chk) {
    e.preventDefault();
    openCheckupDrawer(chk.dataset.checkup);
    return;
  }
  const qh = e.target.closest("[data-quick-hold]");
  if (qh) {
    e.preventDefault();
    quickAddHolding(qh.dataset.quickHold, qh.dataset.price, qh.dataset.pattern);
  }
});

/* ---------------- Fuzzy Search Autocomplete ---------------- */
let searchTimer = null,
  suggestItems = [],
  suggestIndex = -1;

async function resolveInputCode() {
  const raw = ($("code").value || "").trim();
  if (/^\d{6}$/.test(raw)) return raw;
  const m = raw.match(/\b(\d{6})\b/);
  if (m) {
    $("code").value = m[1];
    return m[1];
  }
  if (!raw) throw Error("请输入股票代码或中文简称");
  if (suggestItems.length && suggestIndex >= 0 && suggestItems[suggestIndex]) {
    const picked = suggestItems[suggestIndex].code;
    $("code").value = picked;
    changeCode();
    return picked;
  }
  const res = await api("search?q=" + encodeURIComponent(raw) + "&limit=5");
  if (res.items?.length) {
    $("code").value = res.items[0].code;
    changeCode();
    return res.items[0].code;
  }
  throw Error(`未找到匹配「${raw}」的 A 股或场内 ETF`);
}

function initFuzzySearch() {
  const input = $("code"),
    boxEl = $("search-suggest");
  if (!input || !boxEl) return;

  function highlightSuggest(idx) {
    const btns = [...boxEl.querySelectorAll(".suggest-item")];
    if (!btns.length) return;
    suggestIndex = ((idx % btns.length) + btns.length) % btns.length;
    btns.forEach((b, i) => b.classList.toggle("active", i === suggestIndex));
    btns[suggestIndex]?.scrollIntoView({ block: "nearest" });
  }

  input.addEventListener("keydown", (e) => {
    if (boxEl.hidden || !suggestItems.length) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      highlightSuggest(suggestIndex + 1);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      highlightSuggest(suggestIndex - 1);
    } else if (e.key === "Enter" && suggestIndex >= 0 && suggestItems[suggestIndex]) {
      e.preventDefault();
      const chosen = suggestItems[suggestIndex];
      input.value = chosen.code;
      boxEl.hidden = true;
      changeCode();
      if (tab === "sentiment") openCheckupDrawer(chosen.code);
      else load("research");
    } else if (e.key === "Escape") {
      boxEl.hidden = true;
    }
  });

  input.addEventListener("input", () => {
    ticket++;
    $("export").disabled = true;
    changeCode();
    $("status").textContent = "";
    clearTimeout(searchTimer);
    const q = input.value.trim();
    if (!q) {
      suggestItems = [];
      suggestIndex = -1;
      boxEl.hidden = true;
      return;
    }
    searchTimer = setTimeout(async () => {
      try {
        const res = await api("search?q=" + encodeURIComponent(q) + "&limit=10");
        const items = res.items || [];
        suggestItems = items;
        suggestIndex = items.length ? 0 : -1;
        if (!items.length || (items.length === 1 && items[0].code === q)) {
          boxEl.hidden = true;
          return;
        }
        boxEl.replaceChildren();
        items.forEach((it, idx) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "suggest-item" + (idx === 0 ? " active" : "");
          const hotBadge = it.active_today ? '<span class="pill pill-up">今日活跃</span> ' : "";
          btn.innerHTML = `<span><b>${esc(it.code)}</b> ${esc(it.name)}</span><span>${hotBadge}<span class="pill pill-sea">${esc(it.board_tag || "")}</span></span>`;
          btn.onclick = () => {
            input.value = it.code;
            boxEl.hidden = true;
            changeCode();
            if (tab === "sentiment") openCheckupDrawer(it.code);
            else load("research");
          };
          boxEl.append(btn);
        });
        boxEl.hidden = false;
      } catch {
        boxEl.hidden = true;
      }
    }, 120);
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".search-wrap")) boxEl.hidden = true;
  });
}
initFuzzySearch();

/* ---------------- Core API & Routing ---------------- */
async function api(path, body) {
  const r = await fetch(
    "/api/v1/close-lab/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  let data = null;
  try {
    data = JSON.parse(await r.text());
  } catch {
    data = null;
  }
  if (r.status === 401) throw Error("登录已失效，请先在分析工作台登录后刷新本页");
  if (!r.ok || data === null)
    throw Error(
      typeof data?.detail === "string"
        ? data.detail
        : data?.message || `服务暂不可用（HTTP ${r.status}），请稍后重试`,
    );
  return data;
}

function params() {
  const s = entries.find((x) => x.key === $("strategy").value);
  const pref = JSON.parse(store.getItem("lab.params." + s?.key) || "{}");
  $("params").replaceChildren();
  const labels = {
    fast: "短周期",
    slow: "长周期",
    signal: "信号周期",
    entry: "突破周期",
    exit: "退出周期",
    days: "观察天数",
    volume_pct: "放量阈值（%）",
  };
  for (const [key, v] of Object.entries(s?.params || {})) {
    const label = document.createElement("label"),
      field = document.createElement("input");
    label.textContent = labels[key] || key;
    field.type = "number";
    field.dataset.key = key;
    field.value = pref[key] ?? v;
    field.min = 1;
    field.max = 250;
    label.append(field);
    $("params").append(label);
  }
}

function pins() {
  const codes = JSON.parse(store.getItem("lab.favorites") || "[]");
  $("pins").replaceChildren();
  const curCode = ($("code").value || "").trim().slice(0, 6);
  $("save").textContent = codes.includes(curCode) ? "★" : "☆";
  $("save").title = codes.includes(curCode) ? "取消收藏当前标的" : "收藏当前标的";
  for (const code of codes) {
    const b = document.createElement("button");
    b.textContent = "★ " + code;
    b.onclick = () => {
      $("code").value = code;
      changeCode();
      if (tab === "sentiment") openCheckupDrawer(code);
      else load("research");
    };
    $("pins").append(b);
  }
}

function changeCode() {
  const code = ($("code").value || "").trim();
  if (/^\d{6}$/.test(code)) {
    $("limit_pct").value = /^(4|8|92)/.test(code) ? 30 : /^(30|68|588)/.test(code) ? 20 : 10;
  }
  pins();
}

async function load(next, run = false) {
  let code = ($("code").value || "").trim();
  if (!["market", "sentiment"].includes(next)) {
    try {
      code = await resolveInputCode();
    } catch (err) {
      $("status").textContent = err.message;
      return;
    }
  }
  const id = ++ticket;
  tab = next;
  store.setItem("lab.last_tab", tab);
  out.replaceChildren();
  $("status").textContent = "正在读取收盘与量化数据…";
  $("controls").hidden = tab !== "replay";
  $("sentiment-bar").hidden = tab !== "sentiment";
  if ($("sent-subnav-wrap")) $("sent-subnav-wrap").hidden = tab !== "sentiment";
  if (tab !== "sentiment" && $("pos-entry-drawer")) $("pos-entry-drawer").hidden = true;
  syncLiveTimer();
  $("export").disabled = true;
  exported = null;
  document.querySelectorAll("[data-tab]").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === tab));
  try {
    if (tab === "replay") {
      if (!run) {
        $("status").textContent = "调整回测参数后点击「运行回测」。";
        return;
      }
      const body = {
        code,
        additional: $("additional")
          .value.split(/[,，\s]+/)
          .filter(Boolean),
        strategy: $("strategy").value,
        start: $("start").value || null,
        end: $("end").value || null,
        params: {},
      };
      for (const k of ["capital", "fee_bp", "slip_bp", "rush_slip_bp", "tax_bp", "limit_pct"])
        body[k] = Number($(k).value);
      for (const k of ["stop_loss_pct", "trail_pct", "weak_open_pct"])
        body[k] = $(k).value === "" ? null : Number($(k).value);
      for (const el of $("params").querySelectorAll("input")) body.params[el.dataset.key] = Number(el.value);
      if (body.additional.length) body.limit_pct = null;
      const data = await api("replay", body);
      if (id !== ticket) return;
      store.setItem("lab.params." + body.strategy, JSON.stringify(body.params));
      store.setItem("lab.strategy", body.strategy);
      showReplay(data);
    } else {
      let endpoint = tab === "research" ? "research/" + code : tab;
      if (tab === "sentiment") {
        const qs = new URLSearchParams();
        if (sentDay) qs.set("day", sentDay);
        if (run === "ai") {
          qs.set("ai", "true");
          qs.set("refresh", "true");
        }
        if ([...qs].length) endpoint += "?" + qs.toString();
      }
      const data = await api(endpoint);
      if (id !== ticket) return;
      $("status").textContent = "";
      if (tab === "market") showMarket(data);
      else if (tab === "sentiment") showSentiment(data);
      else showResearch(data);
    }
  } catch (e) {
    if (id === ticket) $("status").textContent = e.message;
  }
}

/* ---------------- Event Listeners ---------------- */
document.querySelectorAll("#sent-subnav button").forEach((btn) => {
  btn.onclick = () => {
    activeSection = btn.dataset.sec;
    applySectionFilter();
  };
});

$("controls").addEventListener("input", () => {
  ticket++;
  out.replaceChildren();
  $("export").disabled = true;
  $("limit_pct").disabled = !!$("additional").value.trim();
  $("status").textContent = "参数已变更，请点击「运行回测」。";
});

$("strategy").onchange = () => {
  params();
  load("replay");
};
$("run").onclick = () => load("replay", true);

$("search").onsubmit = async (e) => {
  e.preventDefault();
  $("search-suggest").hidden = true;
  load("research");
};

$("quick-checkup").onclick = async () => {
  $("search-suggest").hidden = true;
  try {
    const c = await resolveInputCode();
    openCheckupDrawer(c);
  } catch (err) {
    $("status").textContent = err.message;
  }
};

$("save").onclick = async () => {
  try {
    const c = await resolveInputCode();
    const a = JSON.parse(store.getItem("lab.favorites") || "[]");
    store.setItem("lab.favorites", JSON.stringify(a.includes(c) ? a.filter((v) => v !== c) : [c, ...a]));
    pins();
  } catch (err) {
    $("status").textContent = err.message;
  }
};

$("export").onclick = () => {
  if (!exported) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(exported, null, 2)], { type: "application/json" }));
  a.download = "stocklab-" + exported.settings.code + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

document.querySelectorAll("[data-tab]").forEach((b) => (b.onclick = () => load(b.dataset.tab)));

api("strategies")
  .then((x) => {
    entries = x.items;
    for (const s of entries) $("strategy").add(new Option(s.name, s.key));
    const last = store.getItem("lab.strategy");
    if (entries.some((s) => s.key === last)) $("strategy").value = last;
    $("end").max = x.cutoff;
    $("sent-day").max = x.cutoff;
    $("pos-date").value = x.cutoff;
    $("pos-date").max = x.cutoff;
    $("asof").textContent = `截止 ${x.cutoff}`;
    params();
  })
  .catch((e) => ($("status").textContent = e.message));

changeCode();

$("sent-archive").onchange = (e) => {
  sentDay = e.target.value;
  load("sentiment");
};
$("sent-day").onchange = (e) => {
  sentDay = e.target.value;
  load("sentiment");
};
$("sent-latest").onclick = () => {
  sentDay = "";
  load("sentiment");
};
$("sent-prev").onclick = () => {
  const idx = sentArchives.indexOf(sentDay);
  if (idx >= 0 && idx + 1 < sentArchives.length) {
    sentDay = sentArchives[idx + 1];
    load("sentiment");
  }
};
$("sent-next").onclick = () => {
  const idx = sentArchives.indexOf(sentDay);
  if (idx > 0) {
    sentDay = sentArchives[idx - 1];
    load("sentiment");
  }
};
$("sent-ai").onclick = () => load("sentiment", "ai");

$("sent-night-veto").onclick = async () => {
  $("status").textContent = "正在扫描 15:00 至午夜交易所正式突发公告（减持/立案/监管函/解禁）…";
  try {
    const qs = new URLSearchParams({ refresh: "true" });
    if (sentDay) qs.set("day", sentDay);
    const res = await api("night-veto?" + qs.toString(), {});
    await load("sentiment");
    $("status").textContent = `已完成 ${res.plan_date} 晚间正式公告排雷：扫描 ${res.scanned_codes} 只候选，命中否决 ${res.vetoed_count} 只。`;
  } catch (e) {
    $("status").textContent = e.message;
  }
};

$("sent-auction").onclick = async () => {
  $("status").textContent = "正在核对次日 9:25 集合竞价、未匹配量与 9:19 撤单诱多…";
  try {
    const qs = new URLSearchParams({ refresh: "true" });
    if (sentDay) qs.set("day", sentDay);
    const res = await api("auction?" + qs.toString());
    lastAuctionData = res;
    activeVerifyTab = "auction";
    refreshVerifyBox();
    syncPlaybookLiveSlots();
    activeSection = "intraday";
    applySectionFilter();
    $("status").textContent = `已完成 ${res.plan_date} → ${res.auction_date} 竞价核对（${res.mode_label}）。`;
  } catch (e) {
    $("status").textContent = e.message;
  }
};

$("sent-opening").onclick = async () => {
  $("status").textContent = "正在复核次日 09:45 分时均线(VWAP)承接去伪存真…";
  try {
    const qs = new URLSearchParams({ refresh: "true" });
    if (sentDay) qs.set("day", sentDay);
    const res = await api("opening?" + qs.toString());
    lastOpeningData = res;
    activeVerifyTab = "opening";
    refreshVerifyBox();
    syncPlaybookLiveSlots();
    activeSection = "intraday";
    applySectionFilter();
    $("status").textContent = `已完成 ${res.plan_date} → ${res.session_date} 09:45 均线复核（站稳 ${res.confirmed_count} / 诱多跳水 ${res.trap_count}）。`;
  } catch (e) {
    $("status").textContent = e.message;
  }
};

$("sent-live-btn").onclick = async () => {
  $("status").textContent = "正在拉取盘中实时涨跌停、小时飙升榜、异动快讯与选股池分时均线信号…";
  activeSection = "intraday";
  applySectionFilter();
  await refreshLiveBox(true);
  $("status").textContent = "已更新最新实时盘面脉搏与持仓现价参考。";
};

$("sent-live-interval").onchange = () => syncLiveTimer();

$("pos-add").onclick = () => {
  const c = $("pos-code").value.trim(),
    d = $("pos-date").value,
    p = Number($("pos-price").value),
    s = Number($("pos-shares").value || 1000),
    pat = $("pos-pattern").value;
  if (!/^[0-9]{6}$/.test(c) || !d || !(p > 0)) {
    $("status").textContent = "请输入有效的六位持仓代码、买入日期与买入价格";
    return;
  }
  const cur = getHoldings().filter((x) => !(x.code === c && x.buy_date === d));
  cur.unshift({ code: c, buy_date: d, buy_price: p, shares: s, pattern: pat });
  store.setItem("lab.holdings", JSON.stringify(cur.slice(0, 20)));
  $("pos-code").value = "";
  $("pos-price").value = "";
  if ($("pos-entry-drawer")) $("pos-entry-drawer").hidden = true;
  activeSection = "holdings";
  applySectionFilter();
  refreshAlertsBrakeBox();
  refreshHoldingsBox();
};

$("pos-check").onclick = () => {
  activeSection = "holdings";
  applySectionFilter();
  refreshHoldingsBox();
};

const initHash = location.hash.replace("#", "");
const startTab = ["sentiment", "research", "market", "replay"].includes(initHash)
  ? initHash
  : store.getItem("lab.last_tab") || "sentiment";
load(startTab);
