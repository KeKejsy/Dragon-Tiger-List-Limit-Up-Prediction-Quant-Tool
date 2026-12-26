/* 龙虎榜量化主控终端 前端交互控制器 (v2.1)
 * 特性：SSE 实时流、四层 Bullet Chart 熔断标尺、交互式双层净值/水下回撤图、
 *       V1 可排序观察榜、日志检索与 CSV 导出、3:2 双视图切换、完整键盘无障碍与焦点管理
 */
(() => {
  const state = {
    data: null,
    logFilter: "ALL",
    logQuery: "",
    v1Query: "",
    v1SortKey: "rank",
    v1SortAsc: true,
    chartRange: "all",
    chartPoints: [],
    chartHoverIdx: -1,
    soundEnabled: true,
    next0925Sec: 0,
    next1830Sec: 0,
    pendingAction: null,
    lastFocusEl: null,
    settingsTab: "notifications",
    draftEndpoints: [],
    revealedEndpointIds: new Set(),
  };

  const $ = (id) => document.getElementById(id);

  // --- 安全转义 ---
  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // --- 图标片段（统一 1.8px 线性 SVG，禁用 Emoji） ---
  const ICONS = {
    ok: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none"><path d="M20 6L9 17L4 12" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
    warn: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none"><path d="M12 9V13M12 17H12.01" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><path d="M10.29 3.86L1.82 18A2 2 0 0 0 3.53 21H20.47A2 2 0 0 0 22.18 18L13.71 3.86A2 2 0 0 0 10.29 3.86Z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/></svg>`,
    halt: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="9" stroke="currentColor" stroke-width="1.9"/><path d="M5.6 5.6L18.4 18.4" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/></svg>`,
    info: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="9" stroke="currentColor" stroke-width="1.9"/><path d="M12 10V16M12 7H12.01" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>`,
    copy: `<svg width="12" height="12" viewBox="0 0 24 24" fill="none"><rect x="9" y="9" width="13" height="13" rx="2" stroke="currentColor" stroke-width="1.8"/><path d="M5 15H4A2 2 0 0 1 2 13V4A2 2 0 0 1 4 2H13A2 2 0 0 1 15 4V5" stroke="currentColor" stroke-width="1.8"/></svg>`,
    check: `<svg width="12" height="12" viewBox="0 0 24 24" fill="none"><path d="M20 6L9 17L4 12" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
    eye: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none"><path d="M1 12S5 5 12 5S23 12 23 12S19 19 12 19S1 12 1 12Z" stroke="currentColor" stroke-width="1.8"/><circle cx="12" cy="12" r="3" stroke="currentColor" stroke-width="1.8"/></svg>`,
    trash: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none"><path d="M3 6H21M8 6V4A2 2 0 0 1 10 2H14A2 2 0 0 1 16 4V6M19 6L18 20A2 2 0 0 1 16 22H8A2 2 0 0 1 6 20L5 6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  };

  // --- 主题与 3:2 双视图偏好 ---
  function initPreferences() {
    const savedTheme = localStorage.getItem("quant_theme") || "dark";
    applyTheme(savedTheme, false);
    const savedLayout = localStorage.getItem("quant_layout") || "full";
    applyLayout(savedLayout, false);
  }

  function applyTheme(theme, persist = true) {
    document.documentElement.setAttribute("data-theme", theme);
    $("icon-sun").classList.toggle("hidden", theme === "light");
    $("icon-moon").classList.toggle("hidden", theme === "dark");
    if (persist) localStorage.setItem("quant_theme", theme);
  }

  function applyLayout(mode, persist = true) {
    document.documentElement.setAttribute("data-layout", mode);
    const isFull = mode === "full";
    $("btn-layout-full").classList.toggle("active", isFull);
    $("btn-layout-full").setAttribute("aria-pressed", String(isFull));
    $("btn-layout-compact").classList.toggle("active", !isFull);
    $("btn-layout-compact").setAttribute("aria-pressed", String(!isFull));
    if (persist) localStorage.setItem("quant_layout", mode);
  }

  // --- 轻量 Web Audio 提示音与桌面通知 ---
  function playChime(isAlert = false) {
    if (!state.soundEnabled) return;
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const notes = isAlert ? [523.25, 440.0, 523.25] : [659.25, 880.0];
      notes.forEach((freq, i) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.value = freq;
        const t0 = ctx.currentTime + i * 0.13;
        gain.gain.setValueAtTime(0.001, t0);
        gain.gain.exponentialRampToValueAtTime(0.13, t0 + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.32);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(t0);
        osc.stop(t0 + 0.34);
      });
    } catch (_) {}
  }

  function notifyDesktop(title, body) {
    if (!("Notification" in window)) return;
    if (Notification.permission === "granted") {
      new Notification(title, { body });
    } else if (Notification.permission !== "denied") {
      Notification.requestPermission().then((perm) => {
        if (perm === "granted") new Notification(title, { body });
      });
    }
  }

  function showToast(msg) {
    const box = $("toast-container");
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transform = "translateY(6px)";
      el.style.transition = "opacity 180ms ease, transform 180ms ease";
      setTimeout(() => el.remove(), 200);
    }, 3000);
  }

  // --- 数字与方向格式化（严守颜色+符号双语义） ---
  function fmtPct(v, digits = 2, showSign = true) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
    const n = Number(v);
    const sign = showSign && n > 0 ? "+" : "";
    return `${sign}${n.toFixed(digits)}%`;
  }

  function fmtSignedArrow(v, digits = 2) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
    const n = Number(v);
    if (n > 0) return `▲ +${n.toFixed(digits)}%`;
    if (n < 0) return `▼ ${n.toFixed(digits)}%`;
    return `0.${"0".repeat(digits)}%`;
  }

  function clsSign(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "";
    if (Number(v) > 0) return "val-up";
    if (Number(v) < 0) return "val-down";
    return "";
  }

  function fmtCountdown(sec) {
    const s = Math.max(0, Math.floor(sec));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    const pad = (x) => String(x).padStart(2, "0");
    return `${pad(h)}:${pad(m)}:${pad(r)}`;
  }

  function levelToClass(lvl) {
    if (lvl === "停用") return "status-halt";
    if (lvl === "警戒") return "status-warn";
    return "status-ok";
  }

  function levelToIcon(lvl) {
    if (lvl === "停用") return ICONS.halt;
    if (lvl === "警戒") return ICONS.warn;
    return ICONS.ok;
  }

  // --- Bullet Chart 渲染器（用于四层健康熔断标尺） ---
  function renderBulletSvg({ min, max, value, secondaryValue = null, zones, markerColor }) {
    const W = 200;
    const H = 16;
    const barY = 4;
    const barH = 8;
    const clampX = (v) => {
      const ratio = (v - min) / Math.max(max - min, 1e-6);
      return Math.max(0, Math.min(1, ratio)) * W;
    };

    const rects = zones.map((z) => {
      const x1 = clampX(z.from);
      const x2 = clampX(z.to);
      const x = Math.min(x1, x2);
      const w = Math.max(0.5, Math.abs(x2 - x1));
      return `<rect x="${x.toFixed(1)}" y="${barY}" width="${w.toFixed(1)}" height="${barH}" rx="2" fill="${z.fill}"/>`;
    }).join("");

    let secMark = "";
    if (Number.isFinite(secondaryValue)) {
      const sx = clampX(secondaryValue);
      secMark = `<line x1="${sx.toFixed(1)}" y1="2" x2="${sx.toFixed(1)}" y2="${H - 2}" stroke="var(--text-muted)" stroke-width="1.5" stroke-dasharray="2 1.5"/>`;
    }

    let valMark = "";
    if (Number.isFinite(value)) {
      const vx = clampX(value);
      valMark = `
        <line x1="${vx.toFixed(1)}" y1="1.5" x2="${vx.toFixed(1)}" y2="${H - 1.5}" stroke="${markerColor}" stroke-width="2.6" stroke-linecap="round"/>
        <circle cx="${vx.toFixed(1)}" cy="${H / 2}" r="3.2" fill="${markerColor}" stroke="var(--surface-1)" stroke-width="1.2"/>
      `;
    }

    return `<svg class="bullet-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${rects}${secMark}${valMark}</svg>`;
  }

  // --- 完整状态渲染 ---
  function renderState(data) {
    state.data = data;
    const mkt = data.market || {};
    const health = data.health || {};
    const sched = data.scheduler || {};
    const v2 = (data.strategies || [])[0] || {};
    const v1 = (data.strategies || [])[1] || {};

    // 1. 顶部遥测与倒计时同步
    const phaseEl = $("market-phase-pill");
    $("market-phase-text").textContent = `${mkt.phase || "--"} (周${mkt.weekday || ""})`;
    phaseEl.className = "tele-chip " + (
      mkt.phase_tone === "alert" ? "tele-alert" :
      mkt.phase_tone === "info" ? "tele-info" :
      mkt.phase_tone === "active" ? "tele-live" : ""
    );

    state.next0925Sec = mkt.next_0925_sec || 0;
    state.next1830Sec = mkt.next_1830_sec || 0;
    $("next-0925").textContent = (mkt.next_0925 || "--").slice(5, 16);
    $("next-1830").textContent = (mkt.next_1830 || "--").slice(5, 16);
    updateCountdownTexts();

    // 2. 全局状态横幅
    renderGlobalBanner(health, mkt, sched, v2);

    // 3. 四层防失效健康看板 + 左侧风控总闸 + 紧凑 HUD
    renderHealth(health, v2);

    // 4. 自动化开关与执行锁
    $("toggle-0925").checked = !!sched.auto_0925_enabled;
    $("toggle-1830").checked = !!sched.auto_1830_enabled;
    $("cfg-auto-0925").checked = !!sched.auto_0925_enabled;
    $("cfg-auto-1830").checked = !!sched.auto_1830_enabled;
    state.soundEnabled = !!sched.sound_enabled;
    $("cfg-sound-enabled").checked = state.soundEnabled;
    $("btn-sound").setAttribute("aria-pressed", String(state.soundEnabled));
    $("icon-sound-on").classList.toggle("hidden", !state.soundEnabled);
    $("icon-sound-off").classList.toggle("hidden", state.soundEnabled);

    // 4b. 顶部设置图标 Bark 就绪小绿点同步
    const ncfg = data.notifications || {};
    const activeBarkCount = (ncfg.bark_endpoints || []).filter((x) => x.enabled !== false && x.url).length;
    const barkArmed = !!ncfg.bark_enabled && activeBarkCount > 0;
    $("settings-bark-dot").classList.toggle("hidden", !barkArmed);
    $("nav-bark-count").textContent = String(activeBarkCount);

    const running = !!sched.running_job;
    document.querySelectorAll("[data-job]").forEach((btn) => {
      btn.disabled = running;
    });

    // 5. V2 主策略与交互式净值图
    renderV2(v2, health);

    // 6. V1 观察榜
    renderV1(v1);

    // 7. 审计日志
    renderLogs(data.logs || []);
  }

  function updateCountdownTexts() {
    const t0925 = fmtCountdown(state.next0925Sec);
    const t1830 = fmtCountdown(state.next1830Sec);
    $("top-cd-0925").textContent = t0925;
    $("cd-0925").textContent = t0925;
    $("compact-cd-0925").textContent = t0925;
    $("cd-1830").textContent = t1830;
  }

  function renderGlobalBanner(health, mkt, sched, v2) {
    const banner = $("global-banner");
    const iconEl = $("banner-icon");
    const title = $("banner-title");
    const desc = $("banner-desc");
    const right = $("banner-right");
    banner.className = "banner";

    if (sched.running_job) {
      banner.classList.add("tone-info");
      iconEl.innerHTML = ICONS.info;
      title.textContent = `后台任务执行中：${sched.running_job.name}（${sched.running_job.trigger}）`;
      desc.textContent = `当前步骤：${sched.running_job.step || "执行中..."}（启动于 ${sched.running_job.started_at}）`;
      right.innerHTML = `<span class="tag tag-blue">运行中</span>`;
      return;
    }

    if (health.level === "停用") {
      banner.classList.add("tone-halt");
      iconEl.innerHTML = ICONS.halt;
      title.textContent = "模型失效硬熔断已激活：已锁定禁止按策略买入（size_mult = 0.0）";
      desc.textContent = (health.reasons || []).join("；") || "请复核模型质量与数据完整性后再重训解锁。";
      right.innerHTML = `<span class="tag tag-red">强制空仓</span>`;
      return;
    }

    if (mkt.phase_tone === "alert") {
      banner.classList.add("tone-warn");
      iconEl.innerHTML = ICONS.warn;
      title.textContent = "09:25–09:30 黄金执行窗：请在 09:29 前完成限价挂单";
      desc.textContent = "历史统计深低开标的在 09:30–09:35 平均快速反抽 +1.13%，严禁拖延至 09:35 追高。";
      right.innerHTML = `<span class="tag tag-amber">立即执行</span>`;
      return;
    }

    if (health.level === "警戒") {
      banner.classList.add("tone-warn");
      iconEl.innerHTML = ICONS.warn;
      title.textContent = "模型处于警戒状态：单票建议仓位已自动减半至 12.5%";
      desc.textContent = (health.reasons || []).join("；");
      right.innerHTML = `<span class="tag tag-amber">半仓风控</span>`;
      return;
    }

    if (v2.warnings && v2.warnings.length) {
      banner.classList.add("tone-warn");
      iconEl.innerHTML = ICONS.warn;
      title.textContent = "最近一次竞价扫描存在提示信息";
      desc.textContent = v2.warnings.join("；");
      right.innerHTML = `<span class="tag tag-amber">需核查</span>`;
      return;
    }

    banner.classList.add("hidden");
  }

  function renderHealth(health, v2) {
    const lvl = health.level || "正常";
    const lvlCls = levelToClass(lvl);
    const lvlLabel = lvl === "停用" ? "停用熔断" : (lvl === "警戒" ? "警戒减半仓" : "运行健康");

    // 左侧总闸 + 紧凑 HUD 同步
    const badge = $("health-level-badge");
    badge.className = `status-pill ${lvlCls}`;
    $("health-level-icon").innerHTML = levelToIcon(lvl);
    $("health-level-label").textContent = lvlLabel;

    const compactBadge = $("health-badge-compact");
    compactBadge.className = `status-pill ${lvlCls}`;
    compactBadge.textContent = lvlLabel;

    $("compact-health-dot").className = "status-dot " + (lvl === "停用" ? "halt" : lvl === "警戒" ? "warn" : "ok");
    $("compact-health-text").textContent = lvlLabel;

    const sizing = v2.sizing || { max_slots: 2, effective_slot_pct: 25, max_total_pct: 50 };
    const slotPct = Number(sizing.effective_slot_pct ?? 25);
    const totalPct = Number(sizing.max_total_pct ?? 50);
    const cashPct = Math.max(0, 100 - totalPct);

    $("health-size-pill").textContent = `${totalPct}% (${sizing.max_slots}×${slotPct}%)`;
    $("compact-slot-text").textContent = `${sizing.max_slots}槽×${slotPct}%`;
    $("top-model-chip").textContent = `${(v2.model_version || "v2.0").toUpperCase()} / ${sizing.max_slots}槽×${slotPct}%`;

    const slotBar = $("slot-allocation-bar");
    slotBar.className = "slot-bar " + (lvl === "停用" ? "is-halt" : lvl === "警戒" ? "is-warn" : "");
    $("slot-seg-1").style.width = `${slotPct}%`;
    $("slot-seg-2").style.width = `${slotPct}%`;
    $("slot-seg-cash").style.width = `${cashPct}%`;
    $("leg-s1-pct").textContent = `${slotPct}%`;
    $("leg-s2-pct").textContent = `${slotPct}%`;
    $("leg-cash-pct").textContent = `${cashPct}%`;

    $("health-verdict-title").textContent =
      lvl === "停用" ? "硬熔断已锁定禁买：需人工复核并重训模型" :
      lvl === "警戒" ? "已触发警戒阈值：自动执行 0.5x 减半仓约束" :
      "四层模型防失效检查全部通过，允许按预设规则执行";
    $("health-verdict-sub").textContent = `巡检 ${v2.generated_at || "--"}`;

    const L = health.layers || {};
    const mq = L.model_quality || {};
    const tp = L.trade_pnl || {};
    const dd = L.drawdown || {};
    const fd = L.freshness_drift || {};

    $("meta-model-ver").textContent = v2.model_version || "v2.0_2slot25";
    $("meta-cutoff").textContent = v2.model_cutoff || "--";
    $("meta-data-day").textContent = (v2.tracking && v2.tracking.latest_scored_date) || v2.data_day || "--";
    $("meta-age").textContent = fd.model_age_days != null ? `${fd.model_age_days} / 125 天` : "--";

    const applyTile = (cardId, chipId, mainId, metaId, bulletId, st, mainTxt, metaTxt, bulletSvg) => {
      const card = $(cardId);
      card.classList.remove("is-warn", "is-halt");
      if (st === "警戒") card.classList.add("is-warn");
      if (st === "停用") card.classList.add("is-halt");
      const chip = $(chipId);
      chip.textContent = st || "正常";
      chip.className = `layer-chip ${levelToClass(st)}`;
      $(mainId).textContent = mainTxt;
      $(metaId).textContent = metaTxt;
      $(bulletId).innerHTML = bulletSvg;
    };

    const markerColor = (st) => st === "停用" ? "var(--halt-solid)" : st === "警戒" ? "var(--warn-solid)" : "var(--ok-solid)";

    // L1: AUC (越高越好: 0.45..0.65; <0.50 halt, 0.50..0.52 warn, >0.52 ok)
    const aucVal = Number(mq.auc);
    const aucStr = Number.isFinite(aucVal) ? `AUC ${aucVal.toFixed(4)}` : "样本不足";
    const icStr = Number.isFinite(Number(mq.stock_ic))
      ? `选股IC ${Number(mq.stock_ic) >= 0 ? "+" : ""}${Number(mq.stock_ic).toFixed(4)} / ${mq.n_rows || "--"}样本`
      : "近60日全池";
    applyTile("layer-1", "l1-status", "l1-main", "l1-meta", "l1-bullet", mq.level, aucStr, icStr,
      renderBulletSvg({
        min: 0.46, max: 0.64, value: aucVal,
        markerColor: markerColor(mq.level),
        zones: [
          { from: 0.46, to: 0.50, fill: "var(--zone-halt)" },
          { from: 0.50, to: 0.52, fill: "var(--zone-warn)" },
          { from: 0.52, to: 0.64, fill: "var(--zone-ok)" },
        ],
      })
    );

    // L2: 30笔胜率 (越高越好: 25%..70%; <37% halt, 37..43% warn, >43% ok)
    const wrPct = Number.isFinite(Number(tp.win_rate)) ? Number(tp.win_rate) * 100 : NaN;
    const wrStr = Number.isFinite(wrPct) ? `胜率 ${wrPct.toFixed(1)}%` : "--";
    const tpMeta = `均 ${fmtPct(tp.mean_ret)} / 连亏 ${tp.streak ?? 0} 笔 / 共 ${tp.n_all ?? "--"} 笔`;
    applyTile("layer-2", "l2-status", "l2-main", "l2-meta", "l2-bullet", tp.level, wrStr, tpMeta,
      renderBulletSvg({
        min: 25, max: 70, value: wrPct,
        markerColor: markerColor(tp.level),
        zones: [
          { from: 25, to: 37, fill: "var(--zone-halt)" },
          { from: 37, to: 43, fill: "var(--zone-warn)" },
          { from: 43, to: 70, fill: "var(--zone-ok)" },
        ],
      })
    );

    // L3: 回撤深度 (越接近 0 越好: 0..26% 深度; 0..15 ok, 15..22 warn, 22..26 halt)
    const curDdAbs = Math.abs(Number(dd.current_dd_pct ?? 0));
    const maxDdAbs = Math.abs(Number(dd.max_dd_pct ?? 0));
    applyTile("layer-3", "l3-status", "l3-main", "l3-meta", "l3-bullet", dd.level,
      `当前 ${fmtPct(dd.current_dd_pct, 2, false)}`,
      `4年最大回撤 ${fmtPct(dd.max_dd_pct, 1, false)}（虚线）`,
      renderBulletSvg({
        min: 0, max: 26, value: curDdAbs, secondaryValue: maxDdAbs,
        markerColor: markerColor(dd.level),
        zones: [
          { from: 0, to: 15, fill: "var(--zone-ok)" },
          { from: 15, to: 22, fill: "var(--zone-warn)" },
          { from: 22, to: 26, fill: "var(--zone-halt)" },
        ],
      })
    );

    // L4: 模型服役天数 (0..145天; 0..95 ok, 95..125 warn, 125..145 halt)
    const ageDays = Number(fd.model_age_days);
    const trigStr = Number.isFinite(Number(fd.recent_trigger_rate))
      ? `20日触发率 ${(Number(fd.recent_trigger_rate) * 100).toFixed(1)}% / 缺失 ${((fd.missing_feat_rate || 0) * 100).toFixed(1)}%`
      : "漂移检测正常";
    applyTile("layer-4", "l4-status", "l4-main", "l4-meta", "l4-bullet", fd.level,
      Number.isFinite(ageDays) ? `已服役 ${ageDays} 天` : "--",
      trigStr,
      renderBulletSvg({
        min: 0, max: 145, value: ageDays,
        markerColor: markerColor(fd.level),
        zones: [
          { from: 0, to: 95, fill: "var(--zone-ok)" },
          { from: 95, to: 125, fill: "var(--zone-warn)" },
          { from: 125, to: 145, fill: "var(--zone-halt)" },
        ],
      })
    );

    const reasonsBox = $("health-reasons-box");
    if (health.reasons && health.reasons.length) {
      reasonsBox.classList.remove("hidden");
      reasonsBox.innerHTML = health.reasons.map((r) => `<div>• ${esc(r)}</div>`).join("");
    } else {
      reasonsBox.classList.add("hidden");
    }
  }

  // --- V2 主策略与交互式净值/回撤图 ---
  function renderV2(v2, health) {
    const modePill = $("v2-mode-pill");
    modePill.textContent = v2.mode_label || (v2.is_live ? "09:25 实时盘口" : "历史回放");
    modePill.className = "tag " + (v2.is_live ? "tag-green" : "tag-blue");

    $("v2-target-day").textContent = v2.target_day || "--";
    $("v2-gen-time").textContent = `更新 ${v2.generated_at ? v2.generated_at.slice(5) : "--"}`;

    const m = v2.metrics || {};
    const picks = v2.picks || [];
    const hasPicks = picks.length > 0;

    // KPI Ribbon
    const expEl = $("v2-kpi-exp");
    expEl.textContent = hasPicks ? fmtSignedArrow(v2.today_expected_ret_pct) : "空仓 0.00%";
    expEl.className = "kpi-val mono " + (hasPicks ? clsSign(v2.today_expected_ret_pct) : "");
    $("v2-kpi-exp-sub").textContent = hasPicks
      ? `命中 ${picks.length}/${v2.n_candidates_scored ?? "--"} 只`
      : `扫描 ${v2.n_candidates_scored ?? "--"} 只观望`;

    $("v2-kpi-win").textContent = m.win_rate != null ? `${m.win_rate.toFixed(1)}%` : "--";
    $("v2-kpi-trades").textContent = m.n_trades != null ? `累计 ${m.n_trades} 笔样本` : "--";

    const meanEl = $("v2-kpi-mean");
    meanEl.textContent = fmtSignedArrow(m.mean_ret);
    meanEl.className = "kpi-val mono " + clsSign(m.mean_ret);
    $("v2-kpi-med").textContent = m.median_ret != null ? `中位数 ${fmtPct(m.median_ret)}` : "--";

    const cagrEl = $("v2-kpi-cagr");
    cagrEl.textContent = m.cagr != null ? fmtSignedArrow(m.cagr, 1) : "--";
    cagrEl.className = "kpi-val mono " + clsSign(m.cagr);
    $("v2-kpi-mdd").innerHTML = `最大回撤 <span class="val-down">${fmtPct(m.mdd, 1, false)}</span>`;

    $("v2-kpi-sharpe").textContent = m.sharpe != null ? Number(m.sharpe).toFixed(2) : "--";
    $("v2-kpi-eq").textContent = m.calmar != null ? `Calmar ${Number(m.calmar).toFixed(2)}` : "--";

    // 当日选股执行单
    $("v2-picks-count").textContent = `${picks.length} 标的`;
    const copyAllBtn = $("btn-copy-all");
    copyAllBtn.classList.toggle("hidden", !hasPicks);

    const box = $("v2-picks-container");
    if (!hasPicks) {
      box.innerHTML = `<div class="empty-state">当日无同时满足「180日滚动分位 ≥ 95% 且 09:25 开盘跳空 ≤ -2.0%」的标的，系统建议空仓观望。</div>`;
    } else {
      box.innerHTML = picks.map((p) => {
        const pxStr = p.limit_buy_price != null ? Number(p.limit_buy_price).toFixed(2) : "--";
        const opStr = p.open_price != null ? Number(p.open_price).toFixed(2) : "--";
        const gapNum = Number(p.t1_gap_pct ?? 0);
        const gapFillPct = Math.min(100, Math.max(4, Math.abs(Math.min(0, gapNum)) * 10));
        const actTag = p.blocked_by_health
          ? `<span class="tag tag-red">${ICONS.halt} 熔断禁买</span>`
          : `<span class="tag tag-blue">${esc(p.action)}</span>`;
        const copyPayload = `${p.code} ${p.name} 限价${pxStr} 仓位${p.slot_alloc_pct}%`;

        const outcomeCell = p.actual_ret_pct != null
          ? `<div class="sm-cell"><span class="sm-k">事后实测(回放)</span><span class="sm-v mono ${clsSign(p.actual_ret_pct)}">${fmtSignedArrow(p.actual_ret_pct)}</span></div>`
          : `<div class="sm-cell"><span class="sm-k">当日预期收益</span><span class="sm-v mono ${clsSign(p.expected_ret_pct)}">${fmtSignedArrow(p.expected_ret_pct)}</span></div>`;

        return `
          <div class="pick-ticket ${p.blocked_by_health ? "is-blocked" : ""}">
            <div class="ticket-top">
              <div class="ticket-identity">
                <span class="rank-badge mono">#${esc(p.rank)}</span>
                <span class="stock-code mono">${esc(p.code)}</span>
                <span class="stock-name">${esc(p.name)}</span>
                ${actTag}
              </div>
              <button type="button" class="copy-btn" data-copy="${esc(copyPayload)}" aria-label="复制 ${esc(p.code)} 委托信息">
                ${ICONS.copy}<span>复制委托</span>
              </button>
            </div>

            <div class="ticket-body">
              <div class="price-col">
                <span class="price-kicker">建议限价单 (09:26–09:29 挂单)</span>
                <span class="limit-price-hero mono">¥${pxStr}</span>
                <span class="open-price-sub mono">开盘 ¥${opStr} / T日 ${fmtPct(p.t_pct_chg, 1)}</span>
              </div>

              <div class="gap-col">
                <div class="gap-header">
                  <span class="meta-label">09:25 低开深度</span>
                  <span class="gap-big mono ${clsSign(gapNum)}">${fmtSignedArrow(gapNum)}</span>
                </div>
                <div class="gap-meter" aria-hidden="true">
                  <div class="gap-fill" style="width: ${gapFillPct.toFixed(1)}%"></div>
                  <div class="gap-thresh" title="门槛 -2.0%"></div>
                </div>
                <div class="gap-scale mono">
                  <span>0%</span><span>门槛 -2%</span><span>-10%</span>
                </div>
              </div>

              <div class="sig-metrics">
                <div class="sm-cell">
                  <span class="sm-k">单票建议仓位</span>
                  <span class="sm-v mono">${esc(p.slot_alloc_pct)}%</span>
                </div>
                <div class="sm-cell">
                  <span class="sm-k">180日滚动分位</span>
                  <span class="sm-v mono">${Number(p.q180_pct).toFixed(1)}%</span>
                </div>
                <div class="sm-cell">
                  <span class="sm-k">校准盈利概率</span>
                  <span class="sm-v mono">${Number(p.p_win1_pct).toFixed(1)}%</span>
                </div>
                ${outcomeCell}
              </div>
            </div>

            <div class="ticket-foot">
              <span>出场协议：${esc(p.exit_rule)}</span>
              <span class="mono">排序分 ${Number(p.rank_score).toFixed(3)}</span>
            </div>
          </div>
        `;
      }).join("");
    }

    // 净值与水下回撤双层交互图表
    renderEquityChart(m.sparkline || []);

    // 未入围高分观察表
    const near = v2.near_miss || [];
    $("nearmiss-count").textContent = `${near.length} 只`;
    const nmWrap = $("v2-nearmiss-table");
    if (!near.length) {
      nmWrap.innerHTML = `<div class="muted-xs">暂无未入围高分标的</div>`;
    } else {
      nmWrap.innerHTML = `
        <table class="data-table">
          <thead>
            <tr>
              <th>代码 / 名称</th>
              <th class="num">09:25跳空</th>
              <th class="num">180日分位</th>
              <th class="num">排序分</th>
              <th>过滤原因</th>
            </tr>
          </thead>
          <tbody>
            ${near.map((x) => `
              <tr>
                <td><span class="mono" style="font-weight:600">${esc(x.code)}</span> <span style="color:var(--text-secondary)">${esc(x.name)}</span></td>
                <td class="num mono ${clsSign(x.t1_gap_pct)}">${fmtPct(x.t1_gap_pct)}</td>
                <td class="num mono">${Number(x.q180_pct).toFixed(1)}%</td>
                <td class="num mono">${x.rank_score != null ? Number(x.rank_score).toFixed(3) : "--"}</td>
                <td><span class="tag tag-neutral">${esc(x.filter_reason)}</span></td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      `;
    }
  }

  // --- 交互式双层净值与水下回撤图 ---
  function filterSparkline(raw, range) {
    if (!raw || raw.length < 2) return [];
    const lastDate = new Date(raw[raw.length - 1].date);
    let sliced = raw;
    if (range === "ytd") {
      const y = lastDate.getFullYear();
      sliced = raw.filter((p) => p.date >= `${y}-01-01`);
    } else if (range === "1y") {
      const cut = new Date(lastDate);
      cut.setFullYear(cut.getFullYear() - 1);
      const cutStr = cut.toISOString().slice(0, 10);
      sliced = raw.filter((p) => p.date >= cutStr);
    } else if (range === "2y") {
      const cut = new Date(lastDate);
      cut.setFullYear(cut.getFullYear() - 2);
      const cutStr = cut.toISOString().slice(0, 10);
      sliced = raw.filter((p) => p.date >= cutStr);
    }
    if (sliced.length < 2) sliced = raw;

    let peak = -Infinity;
    const baseEq = sliced[0].eq || 1.0;
    return sliced.map((p) => {
      peak = Math.max(peak, p.eq);
      const ddPct = peak > 0 ? (p.eq / peak - 1.0) * 100.0 : 0.0;
      const periodRet = (p.eq / baseEq - 1.0) * 100.0;
      return { date: p.date, eq: p.eq, peak, ddPct, periodRet };
    });
  }

  function renderYearlyChips(raw) {
    const el = $("chart-yearly-chips");
    if (!raw || raw.length < 2) {
      el.innerHTML = "";
      return;
    }
    const byYear = {};
    raw.forEach((p) => {
      const yr = p.date.slice(0, 4);
      if (!byYear[yr]) byYear[yr] = { start: p.eq, end: p.eq };
      byYear[yr].end = p.eq;
    });
    const years = Object.keys(byYear).sort();
    let prevEnd = raw[0].eq;
    el.innerHTML = years.map((yr) => {
      const base = prevEnd || byYear[yr].start;
      const ret = ((byYear[yr].end / base) - 1.0) * 100.0;
      prevEnd = byYear[yr].end;
      return `<span class="yr-chip">${yr} <b class="${clsSign(ret)}">${fmtSignedArrow(ret, 1)}</b></span>`;
    }).join("");
  }

  function renderEquityChart(rawPoints) {
    renderYearlyChips(rawPoints);
    const pts = filterSparkline(rawPoints, state.chartRange);
    state.chartPoints = pts;
    const svg = $("v2-equity-svg");
    if (pts.length < 2) {
      svg.innerHTML = `<text x="360" y="99" text-anchor="middle" fill="var(--text-muted)" font-size="12">暂无样本外净值数据</text>`;
      return;
    }

    const W = 720, H = 204;
    const padL = 44, padR = 12;
    const eqTop = 10, eqBot = 122;
    const ddTop = 146, ddBot = 186;
    const plotW = W - padL - padR;

    const eqVals = pts.map((p) => p.eq);
    const eqMin = Math.min(...eqVals) * 0.97;
    const eqMax = Math.max(...eqVals) * 1.025;
    const eqSpan = Math.max(eqMax - eqMin, 0.05);

    const ddMin = Math.min(-16, Math.min(...pts.map((p) => p.ddPct)) * 1.15);

    const xOf = (i) => padL + (i / (pts.length - 1)) * plotW;
    const yEq = (v) => eqBot - ((v - eqMin) / eqSpan) * (eqBot - eqTop);
    const yDd = (d) => ddTop + (Math.min(0, d) / ddMin) * (ddBot - ddTop);

    // 水平网格与 Y 轴刻度
    const eqTicks = [eqMin, (eqMin + eqMax) / 2, eqMax];
    const gridSvg = eqTicks.map((tv) => {
      const y = yEq(tv).toFixed(1);
      return `
        <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--chart-grid)" stroke-width="1"/>
        <text x="${padL - 6}" y="${(Number(y) + 3.5).toFixed(1)}" text-anchor="end" fill="var(--chart-axis)" font-size="10" font-family="var(--font-mono)">${tv.toFixed(2)}x</text>
      `;
    }).join("");

    // 净值折线、面积与高水位虚线
    const eqCoords = pts.map((p, i) => [xOf(i), yEq(p.eq)]);
    const eqLine = eqCoords.map((c, i) => `${i === 0 ? "M" : "L"}${c[0].toFixed(1)},${c[1].toFixed(1)}`).join(" ");
    const eqArea = `${eqLine} L${xOf(pts.length - 1).toFixed(1)},${eqBot} L${padL},${eqBot} Z`;
    const peakLine = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yEq(p.peak).toFixed(1)}`).join(" ");

    // 水下回撤区域与 -15% 警戒线
    const ddLine = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yDd(p.ddPct).toFixed(1)}`).join(" ");
    const ddArea = `${ddLine} L${xOf(pts.length - 1).toFixed(1)},${ddTop} L${padL},${ddTop} Z`;
    const yWarn15 = yDd(-15).toFixed(1);

    // X 轴 4 个均匀时间刻度
    const tickIdx = [0, Math.floor(pts.length / 3), Math.floor((pts.length * 2) / 3), pts.length - 1];
    const xTicksSvg = tickIdx.map((idx, n) => {
      const anchor = n === 0 ? "start" : n === tickIdx.length - 1 ? "end" : "middle";
      return `<text x="${xOf(idx).toFixed(1)}" y="${H - 2}" text-anchor="${anchor}" fill="var(--chart-axis)" font-size="10" font-family="var(--font-mono)">${pts[idx].date.slice(0, 7)}</text>`;
    }).join("");

    const lastPt = pts[pts.length - 1];
    $("chart-hover-readout").innerHTML = `区间最新 <b class="mono">${lastPt.date}</b> / 净值 <b class="mono">${lastPt.eq.toFixed(3)}x</b> (<span class="${clsSign(lastPt.periodRet)}">${fmtSignedArrow(lastPt.periodRet, 1)}</span>) / 回撤 <span class="val-down">${lastPt.ddPct.toFixed(2)}%</span>`;

    svg.innerHTML = `
      <defs>
        <linearGradient id="eqGradV2" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="var(--up-solid)" stop-opacity="0.22"/>
          <stop offset="100%" stop-color="var(--up-solid)" stop-opacity="0.01"/>
        </linearGradient>
        <linearGradient id="ddGradV2" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="var(--down-solid)" stop-opacity="0.06"/>
          <stop offset="100%" stop-color="var(--down-solid)" stop-opacity="0.28"/>
        </linearGradient>
      </defs>
      ${gridSvg}
      <path d="${peakLine}" fill="none" stroke="var(--border-strong)" stroke-width="1" stroke-dasharray="3 3" opacity="0.6"/>
      <path d="${eqArea}" fill="url(#eqGradV2)"/>
      <path d="${eqLine}" fill="none" stroke="var(--up-solid)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>

      <line x1="${padL}" y1="${ddTop}" x2="${W - padR}" y2="${ddTop}" stroke="var(--border-default)" stroke-width="1"/>
      <text x="${padL - 6}" y="${ddTop + 3.5}" text-anchor="end" fill="var(--chart-axis)" font-size="9.5" font-family="var(--font-mono)">0%</text>
      <line x1="${padL}" y1="${yWarn15}" x2="${W - padR}" y2="${yWarn15}" stroke="var(--warn-solid)" stroke-width="1" stroke-dasharray="3 3" opacity="0.55"/>
      <text x="${padL - 6}" y="${(Number(yWarn15) + 3).toFixed(1)}" text-anchor="end" fill="var(--warn-color)" font-size="9.5" font-family="var(--font-mono)">-15%</text>
      <path d="${ddArea}" fill="url(#ddGradV2)"/>
      <path d="${ddLine}" fill="none" stroke="var(--down-solid)" stroke-width="1.35" stroke-linejoin="round"/>
      ${xTicksSvg}

      <g id="chart-crosshair" class="hidden">
        <line id="ch-line" x1="0" y1="${eqTop}" x2="0" y2="${ddBot}" stroke="var(--accent-text)" stroke-width="1" stroke-dasharray="3 2"/>
        <circle id="ch-eq-dot" cx="0" cy="0" r="4" fill="var(--up-solid)" stroke="var(--surface-1)" stroke-width="1.8"/>
        <circle id="ch-dd-dot" cx="0" cy="0" r="3.2" fill="var(--down-solid)" stroke="var(--surface-1)" stroke-width="1.5"/>
      </g>
    `;

    svg._geom = { W, padL, padR, plotW, eqTop, eqBot, ddTop, ddBot, eqMin, eqSpan, ddMin };
    hideChartHover();
  }

  function showChartHover(idx) {
    const svg = $("v2-equity-svg");
    const pts = state.chartPoints;
    const g = svg._geom;
    if (!g || !pts.length) return;
    const i = Math.max(0, Math.min(pts.length - 1, idx));
    state.chartHoverIdx = i;
    const p = pts[i];
    const x = g.padL + (i / (pts.length - 1)) * g.plotW;
    const ye = g.eqBot - ((p.eq - g.eqMin) / g.eqSpan) * (g.eqBot - g.eqTop);
    const yd = g.ddTop + (Math.min(0, p.ddPct) / g.ddMin) * (g.ddBot - g.ddTop);

    const ch = $("chart-crosshair");
    if (ch) {
      ch.classList.remove("hidden");
      $("ch-line").setAttribute("x1", x.toFixed(1));
      $("ch-line").setAttribute("x2", x.toFixed(1));
      $("ch-eq-dot").setAttribute("cx", x.toFixed(1));
      $("ch-eq-dot").setAttribute("cy", ye.toFixed(1));
      $("ch-dd-dot").setAttribute("cx", x.toFixed(1));
      $("ch-dd-dot").setAttribute("cy", yd.toFixed(1));
    }

    const tt = $("chart-tooltip");
    tt.classList.remove("hidden");
    tt.innerHTML = `
      <div class="tt-date mono">${esc(p.date)}</div>
      <div class="tt-row"><span>复利净值</span><b class="mono">${p.eq.toFixed(3)}x</b></div>
      <div class="tt-row"><span>区间收益</span><b class="mono ${clsSign(p.periodRet)}">${fmtSignedArrow(p.periodRet, 1)}</b></div>
      <div class="tt-row"><span>水下回撤</span><b class="mono val-down">${p.ddPct.toFixed(2)}%</b></div>
    `;
    const ratio = i / Math.max(pts.length - 1, 1);
    if (ratio > 0.65) {
      tt.style.left = "auto";
      tt.style.right = `${Math.max(12, (1 - ratio) * 100 + 3)}%`;
    } else {
      tt.style.right = "auto";
      tt.style.left = `${Math.min(72, Math.max(8, ratio * 100 + 3))}%`;
    }

    $("chart-hover-readout").innerHTML = `时点 <b class="mono">${p.date}</b> / 净值 <b class="mono">${p.eq.toFixed(3)}x</b> (<span class="${clsSign(p.periodRet)}">${fmtSignedArrow(p.periodRet, 1)}</span>) / 回撤 <span class="val-down">${p.ddPct.toFixed(2)}%</span>`;
  }

  function hideChartHover() {
    state.chartHoverIdx = -1;
    const ch = $("chart-crosshair");
    if (ch) ch.classList.add("hidden");
    $("chart-tooltip").classList.add("hidden");
  }

  // --- V1 观察榜（支持排序与关键词筛选） ---
  function renderV1(v1) {
    $("v1-data-day").textContent = v1.data_day || "--";
    const m = v1.metrics || {};
    $("v1-kpi-t1").textContent = `${m.top1_limit_pct ?? 59.9}%`;
    $("v1-kpi-t3").textContent = `${m.top3_limit_pct ?? 51.1}%`;
    $("v1-kpi-auc").textContent = Number(m.auc_limit ?? 0.7722).toFixed(4);
    $("v1-extreme-note").classList.toggle("hidden", !v1.extreme);

    const tbody = $("v1-tbody");
    const raw = (v1.picks || []).slice();
    const q = state.v1Query.trim().toLowerCase();
    const filtered = q
      ? raw.filter((p) => String(p.code).toLowerCase().includes(q) || String(p.name).toLowerCase().includes(q))
      : raw;

    const key = state.v1SortKey;
    const dir = state.v1SortAsc ? 1 : -1;
    filtered.sort((a, b) => {
      const av = a[key] ?? -9999;
      const bv = b[key] ?? -9999;
      return (av - bv) * dir;
    });

    const isCompact = document.documentElement.getAttribute("data-layout") === "compact";
    const rows = isCompact ? filtered.slice(0, 5) : filtered;

    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">${q ? "无匹配筛选条件的观察标的" : "暂无 V1 历史预测存档"}</td></tr>`;
      return;
    }

    tbody.innerHTML = rows.map((p) => {
      const prob = Number(p.p_limit_pct || 0);
      const barW = Math.min(100, Math.max(6, prob));
      return `
        <tr>
          <td class="mono">${esc(p.rank)}</td>
          <td>
            <div class="stock-cell">
              <span class="stock-cell-code mono">${esc(p.code)}</span>
              <span class="stock-cell-name">${esc(p.name)}</span>
            </div>
          </td>
          <td class="num mono">
            <span class="prob-cell">
              <span class="prob-bar full-only" aria-hidden="true"><span class="prob-fill" style="width:${barW.toFixed(0)}%"></span></span>
              <span style="font-weight:700">${prob.toFixed(0)}%</span>
            </span>
          </td>
          <td class="num mono ${clsSign(p.pred_gap_pct)}">${fmtPct(p.pred_gap_pct, 1)}</td>
          <td class="num mono full-only ${clsSign(p.t_pct_chg)}">${fmtPct(p.t_pct_chg, 1)}</td>
          <td class="full-only"><span class="tag ${p.tag === "T日封板" ? "tag-blue" : "tag-neutral"}">${esc(p.tag)}</span></td>
        </tr>
      `;
    }).join("");
  }

  // --- 运行与审计日志（支持分类过滤、关键词检索与 CSV 导出） ---
  function getFilteredLogs(logs) {
    const filt = state.logFilter;
    const q = state.logQuery.trim().toLowerCase();
    return (logs || []).filter((l) => {
      if (filt === "ERROR") {
        if (!(l.level === "ERROR" || l.level === "ALERT" || l.level === "WARN")) return false;
      } else if (filt !== "ALL" && l.category !== filt) {
        return false;
      }
      if (q) {
        const hay = `${l.ts || ""} ${l.category || ""} ${l.title || ""} ${l.detail || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function renderLogs(logs) {
    const list = $("log-list");
    const filtered = getFilteredLogs(logs);
    $("log-count-pill").textContent = `${filtered.length} 条`;

    if (!filtered.length) {
      list.innerHTML = `<div class="empty-state">当前筛选条件下暂无运行记录</div>`;
      return;
    }

    const isCompact = document.documentElement.getAttribute("data-layout") === "compact";
    const showList = isCompact ? filtered.slice(0, 8) : filtered.slice(0, 120);
    const badgeMap = {
      SUCCESS: { cls: "tag-green", icon: ICONS.ok },
      INFO: { cls: "tag-blue", icon: ICONS.info },
      WARN: { cls: "tag-amber", icon: ICONS.warn },
      ERROR: { cls: "tag-red", icon: ICONS.halt },
      ALERT: { cls: "tag-red", icon: ICONS.halt },
    };

    list.innerHTML = showList.map((l) => {
      const b = badgeMap[l.level] || { cls: "tag-neutral", icon: ICONS.info };
      return `
        <div class="log-row lvl-${esc(l.level)}">
          <span class="log-ts mono">${esc(isCompact ? (l.ts || "").slice(11) : (l.ts || ""))}</span>
          <span><span class="tag ${b.cls}">${b.icon}${esc(l.category)}</span></span>
          <div class="log-body">
            <span class="log-title">${esc(l.title)}</span>
            ${l.detail ? `<span class="log-detail">${esc(l.detail)}</span>` : ""}
          </div>
        </div>
      `;
    }).join("");
  }

  function exportFilteredLogsCsv() {
    if (!state.data) return;
    const rows = getFilteredLogs(state.data.logs || []);
    if (!rows.length) {
      showToast("当前筛选下没有可导出的日志");
      return;
    }
    const csvCell = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const header = ["时间", "级别", "分类", "事件", "明细"].map(csvCell).join(",");
    const body = rows.map((r) => [r.ts, r.level, r.category, r.title, r.detail].map(csvCell).join(",")).join("\n");
    const blob = new Blob(["\uFEFF" + header + "\n" + body], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `quant_audit_logs_${new Date().toISOString().slice(0, 10).replace(/-/g, "")}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast(`已导出 ${rows.length} 条审计日志 (CSV)`);
  }

  // --- API 交互 ---
  async function fetchState(withSpin = false) {
    const btn = $("btn-refresh");
    if (withSpin && btn) btn.classList.add("spinning");
    try {
      const r = await fetch("/api/state", { cache: "no-store" });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.json();
      renderState(data);
    } catch (e) {
      showToast(`刷新状态失败: ${e.message}`);
    } finally {
      if (btn) setTimeout(() => btn.classList.remove("spinning"), 250);
    }
  }

  async function patchConfig(payload) {
    const r = await fetch("/api/scheduler/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (r.ok) {
      showToast("调度设置已保存并写入审计日志");
      fetchState();
    }
  }

  async function triggerJob(jobName) {
    const r = await fetch(`/api/jobs/${jobName}`, { method: "POST" });
    const js = await r.json().catch(() => ({}));
    if (!r.ok) {
      showToast(js.detail || "触发失败");
      return;
    }
    showToast(`任务已启动：${jobName}`);
    fetchState();
  }

  // --- 系统设置弹窗（二级菜单：通知 / 自动化 / 系统与扩展） ---
  function maskUrlClient(raw) {
    try {
      const u = new URL(raw);
      const segs = u.pathname.split("/").filter(Boolean);
      if (!segs.length) return `${u.origin}/***`;
      const k = segs[segs.length - 1];
      segs[segs.length - 1] = k.length > 10 ? `${k.slice(0, 4)}...${k.slice(-4)}` : "***";
      return `${u.origin}/${segs.join("/")}`;
    } catch (_) {
      return "***";
    }
  }

  function validateBarkUrlClient(raw) {
    const s = (raw || "").trim();
    if (!s) return "请输入 Bark 推送地址";
    if (!/^https?:\/\//i.test(s)) return "地址必须以 http:// 或 https:// 开头";
    try {
      const u = new URL(s);
      const path = u.pathname.replace(/\/+$/, "");
      if (!u.hostname || !path || path === "/") {
        return "地址缺少设备 Key（例如 https://api.day.app/你的Key）";
      }
      return "";
    } catch (_) {
      return "地址格式无效，请检查后重试";
    }
  }

  function switchSettingsTab(tab) {
    state.settingsTab = tab;
    document.querySelectorAll("[data-settings-tab]").forEach((btn) => {
      const active = btn.dataset.settingsTab === tab;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    ["notifications", "automation", "system"].forEach((name) => {
      const pane = $(`pane-${name}`);
      if (pane) pane.classList.toggle("hidden", name !== tab);
    });
  }

  function renderBarkDeviceList() {
    const box = $("bark-device-list");
    const eps = state.draftEndpoints;
    const activeCnt = eps.filter((e) => e.enabled).length;
    $("nav-bark-count").textContent = String(activeCnt);

    if (!eps.length) {
      box.innerHTML = `<div class="empty-state">尚未添加任何 Bark 推送设备。填入上方链接并点击「添加设备」即可绑定多台 Apple 设备。</div>`;
      return;
    }

    box.innerHTML = eps.map((ep) => {
      const shownUrl = state.revealedEndpointIds.has(ep.id) ? ep.url : maskUrlClient(ep.url);
      return `
        <div class="bark-item" data-ep-id="${esc(ep.id)}">
          <div class="bark-item-info">
            <div class="bark-item-name">${esc(ep.name)}</div>
            <div class="bark-item-url mono">${esc(shownUrl)}</div>
          </div>
          <div class="bark-item-ops">
            <button type="button" class="icon-btn" data-ep-reveal="${esc(ep.id)}" aria-label="显示或隐藏完整 Key" title="显示 / 隐藏完整地址">${ICONS.eye}</button>
            <button type="button" class="btn-ghost" data-ep-test="${esc(ep.id)}" title="向该设备发送测试推送">测试</button>
            <label class="switch" title="启用或停用该设备">
              <input type="checkbox" data-ep-toggle="${esc(ep.id)}" ${ep.enabled ? "checked" : ""} aria-label="开关设备 ${esc(ep.name)}" />
              <span class="switch-track"></span>
            </label>
            <button type="button" class="icon-btn" data-ep-del="${esc(ep.id)}" aria-label="删除设备 ${esc(ep.name)}" title="删除设备">${ICONS.trash}</button>
          </div>
        </div>
      `;
    }).join("");
  }

  function openSettings(tab = "notifications") {
    state.lastFocusEl = document.activeElement;
    const ncfg = (state.data && state.data.notifications) || {};
    $("cfg-bark-enabled").checked = ncfg.bark_enabled !== false;
    $("cfg-bark-only-picks").checked = ncfg.bark_only_on_picks !== false;
    $("cfg-bark-on-halt").checked = ncfg.bark_on_halt !== false;
    $("cfg-bark-level").value = ncfg.bark_level || "timeSensitive";
    $("cfg-bark-group").value = ncfg.bark_group || "量化主控";
    state.draftEndpoints = (ncfg.bark_endpoints || []).map((x, idx) => ({
      id: x.id || `bark_${idx + 1}`,
      name: x.name || `设备 ${idx + 1}`,
      url: x.url || "",
      enabled: x.enabled !== false,
    }));
    state.revealedEndpointIds = new Set();
    $("new-bark-name").value = "";
    $("new-bark-url").value = "";
    $("bark-add-error").classList.add("hidden");
    renderBarkDeviceList();
    switchSettingsTab(tab);
    $("settings-backdrop").classList.remove("hidden");
    $("settings-close-x").focus();
  }

  function closeSettings() {
    $("settings-backdrop").classList.add("hidden");
    if (state.lastFocusEl && typeof state.lastFocusEl.focus === "function") {
      state.lastFocusEl.focus();
    }
  }

  async function saveNotificationsConfig() {
    const btn = $("btn-save-notifications");
    btn.disabled = true;
    try {
      const payload = {
        bark_enabled: $("cfg-bark-enabled").checked,
        bark_only_on_picks: $("cfg-bark-only-picks").checked,
        bark_on_halt: $("cfg-bark-on-halt").checked,
        bark_level: $("cfg-bark-level").value,
        bark_group: $("cfg-bark-group").value.trim() || "量化主控",
        bark_sound: "minuet",
        bark_endpoints: state.draftEndpoints,
      };
      const r = await fetch("/api/settings/notifications", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const js = await r.json().catch(() => ({}));
      if (!r.ok) {
        showToast(js.detail || "保存通知设置失败");
        return;
      }
      showToast("Bark 通知设置已保存至本地");
      closeSettings();
      fetchState();
    } finally {
      btn.disabled = false;
    }
  }

  async function testBarkEndpoint(singleEp = null, triggerBtn = null) {
    if (triggerBtn) triggerBtn.disabled = true;
    try {
      const body = {
        level: $("cfg-bark-level").value,
        group: $("cfg-bark-group").value.trim() || "量化主控",
      };
      if (singleEp) {
        body.url = singleEp.url;
        body.name = singleEp.name;
      } else {
        // 测试全部时先确认草稿列表中有启用设备，逐台按当前草稿并发或走后端已保存列表
        const activeDrafts = state.draftEndpoints.filter((x) => x.enabled);
        if (!activeDrafts.length) {
          showToast("请先添加并启用至少一台 Bark 设备");
          return;
        }
        // 自动先同步保存再测试，避免用户刚添加未点保存导致测试旧列表
        const saveResp = await fetch("/api/settings/notifications", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            bark_enabled: $("cfg-bark-enabled").checked,
            bark_only_on_picks: $("cfg-bark-only-picks").checked,
            bark_on_halt: $("cfg-bark-on-halt").checked,
            bark_level: $("cfg-bark-level").value,
            bark_group: $("cfg-bark-group").value.trim() || "量化主控",
            bark_sound: "minuet",
            bark_endpoints: state.draftEndpoints,
          }),
        });
        if (!saveResp.ok) {
          const errJs = await saveResp.json().catch(() => ({}));
          showToast(errJs.detail || "地址校验未通过");
          return;
        }
      }
      const r = await fetch("/api/settings/notifications/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const js = await r.json().catch(() => ({}));
      if (!r.ok) {
        showToast(js.detail || "测试推送失败");
        return;
      }
      if (js.ok) {
        showToast(`测试通知已送达（成功 ${js.sent} 台设备）`);
      } else {
        const firstErr = (js.results || []).find((x) => !x.ok);
        showToast(`推送失败：${firstErr ? firstErr.message : "请检查网络与 Key"}`);
      }
      fetchState();
    } finally {
      if (triggerBtn) triggerBtn.disabled = false;
    }
  }

  // --- 确认弹窗与完整键盘焦点陷阱 (WAI-ARIA APG) ---
  function openConfirm({ title, body, risk, danger = false, onConfirm }) {
    state.lastFocusEl = document.activeElement;
    $("modal-title").textContent = title;
    $("modal-body").textContent = body;
    $("modal-risk-note").textContent = risk;
    $("modal-icon").classList.toggle("danger", danger);
    const btnC = $("modal-confirm");
    btnC.className = danger ? "btn btn-danger-outline" : "btn btn-primary";
    state.pendingAction = onConfirm;
    $("modal-backdrop").classList.remove("hidden");
    $("modal-cancel").focus();
  }

  function closeConfirm() {
    $("modal-backdrop").classList.add("hidden");
    state.pendingAction = null;
    if (state.lastFocusEl && typeof state.lastFocusEl.focus === "function") {
      state.lastFocusEl.focus();
    }
  }

  // --- SSE 实时事件流 ---
  function connectSSE() {
    const pill = $("sse-pill");
    const txt = $("sse-text");
    const es = new EventSource("/api/events");

    es.addEventListener("connected", () => {
      pill.classList.remove("offline");
      txt.textContent = "实时在线";
    });

    es.addEventListener("state_update", () => fetchState());
    es.addEventListener("job_status", () => fetchState());

    es.addEventListener("log_entry", (ev) => {
      try {
        const entry = JSON.parse(ev.data);
        if (state.data) {
          state.data.logs = [entry, ...(state.data.logs || [])].slice(0, 150);
          renderLogs(state.data.logs);
        }
      } catch (_) {}
    });

    es.addEventListener("signal_alert", (ev) => {
      try {
        const info = JSON.parse(ev.data);
        const isHalt = info.health_level === "停用";
        playChime(isHalt);
        const picksTxt = (info.picks || []).map((p) => `${p.code} ${p.name} 限价${p.limit_buy_price}`).join("，") || "空仓观望";
        notifyDesktop(
          isHalt ? "【熔断禁买】09:25 选股结果" : `09:25 竞价选股推送（命中 ${info.n_picks} 只）`,
          picksTxt
        );
        showToast(isHalt ? "健康熔断已拦截下单" : `新选股信号已推送：${picksTxt}`);
        fetchState();
      } catch (_) {}
    });

    es.onerror = () => {
      pill.classList.add("offline");
      txt.textContent = "重连中...";
    };
  }

  // --- 事件绑定 ---
  function bindEvents() {
    $("btn-theme").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      applyTheme(cur === "dark" ? "light" : "dark");
    });

    $("btn-refresh").addEventListener("click", () => fetchState(true));
    $("btn-settings").addEventListener("click", () => openSettings("notifications"));
    $("settings-close-x").addEventListener("click", closeSettings);
    $("settings-cancel").addEventListener("click", closeSettings);
    $("settings-backdrop").addEventListener("click", (e) => {
      if (e.target === $("settings-backdrop")) closeSettings();
    });

    document.querySelectorAll("[data-settings-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchSettingsTab(btn.dataset.settingsTab));
    });

    $("new-bark-url").addEventListener("input", () => {
      $("bark-add-error").classList.add("hidden");
    });
    $("new-bark-url").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.isComposing) {
        e.preventDefault();
        $("btn-add-bark").click();
      }
    });

    $("btn-add-bark").addEventListener("click", () => {
      const rawUrl = $("new-bark-url").value.trim();
      const err = validateBarkUrlClient(rawUrl);
      const errEl = $("bark-add-error");
      if (err) {
        errEl.textContent = err;
        errEl.classList.remove("hidden");
        $("new-bark-url").focus();
        return;
      }
      const norm = rawUrl.replace(/\/+$/, "");
      if (state.draftEndpoints.some((x) => x.url.replace(/\/+$/, "") === norm)) {
        errEl.textContent = "该 Bark 推送地址已在列表中";
        errEl.classList.remove("hidden");
        return;
      }
      const label = $("new-bark-name").value.trim() || `Apple 设备 ${state.draftEndpoints.length + 1}`;
      state.draftEndpoints.push({
        id: `bark_${Date.now()}`,
        name: label,
        url: norm,
        enabled: true,
      });
      $("new-bark-name").value = "";
      $("new-bark-url").value = "";
      errEl.classList.add("hidden");
      renderBarkDeviceList();
      showToast(`已添加设备：${label}（请点击「保存设置」生效）`);
    });

    $("bark-device-list").addEventListener("click", (e) => {
      const rev = e.target.closest("[data-ep-reveal]");
      if (rev) {
        const id = rev.dataset.epReveal;
        if (state.revealedEndpointIds.has(id)) state.revealedEndpointIds.delete(id);
        else state.revealedEndpointIds.add(id);
        renderBarkDeviceList();
        return;
      }
      const tst = e.target.closest("[data-ep-test]");
      if (tst) {
        const ep = state.draftEndpoints.find((x) => x.id === tst.dataset.epTest);
        if (ep) testBarkEndpoint(ep, tst);
        return;
      }
      const del = e.target.closest("[data-ep-del]");
      if (del) {
        state.draftEndpoints = state.draftEndpoints.filter((x) => x.id !== del.dataset.epDel);
        renderBarkDeviceList();
      }
    });

    $("bark-device-list").addEventListener("change", (e) => {
      const tgl = e.target.closest("[data-ep-toggle]");
      if (!tgl) return;
      const ep = state.draftEndpoints.find((x) => x.id === tgl.dataset.epToggle);
      if (ep) {
        ep.enabled = tgl.checked;
        renderBarkDeviceList();
      }
    });

    $("btn-save-notifications").addEventListener("click", saveNotificationsConfig);
    $("btn-test-bark-all").addEventListener("click", (e) => testBarkEndpoint(null, e.currentTarget));

    // 设置弹窗内「自动化」页签开关与主栏实时联动
    $("cfg-auto-0925").addEventListener("change", (e) => {
      patchConfig({ auto_0925_enabled: e.target.checked });
    });
    $("cfg-auto-1830").addEventListener("change", (e) => {
      patchConfig({ auto_1830_enabled: e.target.checked });
    });
    $("cfg-sound-enabled").addEventListener("change", (e) => {
      patchConfig({ sound_enabled: e.target.checked });
    });

    document.querySelectorAll("[data-layout-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        applyLayout(btn.dataset.layoutMode);
        if (state.data) {
          renderV1((state.data.strategies || [])[1] || {});
          renderLogs(state.data.logs || []);
        }
      });
    });

    $("btn-sound").addEventListener("click", () => {
      const next = !state.soundEnabled;
      patchConfig({ sound_enabled: next });
      if (next) {
        playChime(false);
        if ("Notification" in window && Notification.permission === "default") {
          Notification.requestPermission();
        }
      }
    });

    $("toggle-0925").addEventListener("change", (e) => {
      const want = e.target.checked;
      if (!want) {
        e.target.checked = true;
        openConfirm({
          title: "确认关闭 09:25:05 自动开盘选股？",
          body: "关闭后，交易日早上 09:25:05 将不再自动拉取竞价并推送选股结果。",
          risk: "高风险提示：深低开标的在 09:30 首拍前 5 分钟反抽极快，关闭自动触发可能导致错过 09:26–09:29 黄金挂单窗。",
          danger: true,
          onConfirm: () => patchConfig({ auto_0925_enabled: false }),
        });
      } else {
        patchConfig({ auto_0925_enabled: true });
      }
    });

    $("toggle-1830").addEventListener("change", (e) => {
      patchConfig({ auto_1830_enabled: e.target.checked });
    });

    const jobDialogs = {
      rescore_live: {
        title: "手动触发 09:25 实时竞价选股",
        body: "立即拉取全主板 3,250 只股票实时开盘价并用冻结 V2 模型重打分，同时执行四层健康熔断检查。",
        risk: "风险说明：若当前不在交易日 09:25 之后，接口可能返回未开盘数据或已过 09:30 最佳首拍买点，请确认仅在需要核查实时盘口时执行。",
        danger: false,
      },
      rescore_replay: {
        title: "运行最近交易日策略回放",
        body: "基于本地已结算样本外数据刷新最近信号日的 V2 选股清单与四层健康看板，不访问实盘行情接口。",
        risk: "安全操作：仅用于休市/盘后校验模型健康度与界面展示，回放标的仅供复盘，不可作为明日实盘买单。",
        danger: false,
      },
      post_close_update: {
        title: "手动触发盘后全链路更新与对账",
        body: "依次增量拉取最新龙虎榜、日线、5 分钟线，重建席位/板块/情绪特征并刷新 V1 预测与实盘对账。",
        risk: "耗时提示：全链路预计耗时 2–4 分钟，期间会锁定数据写任务，建议在交易日 18:00 龙虎榜公布后执行。",
        danger: false,
      },
      retrain_v2: {
        title: "确认执行 V2 季度模型重训？",
        body: "将使用最新纯净非 ST 主板样本（含 10 日 embargo 与 1.5 年衰减权重）重新训练并覆盖本地冻结模型包。",
        risk: "高风险提示：重训耗时约 1 分钟，会更新冻结模型的训练截止日与参数权重，请仅在每季度末或触发 L4 过期锁时执行。",
        danger: true,
      },
    };

    document.querySelectorAll("[data-job]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const j = btn.dataset.job;
        const meta = jobDialogs[j];
        openConfirm({ ...meta, onConfirm: () => triggerJob(j) });
      });
    });

    // 弹窗关闭、Esc 与 Tab 焦点陷阱
    $("modal-cancel").addEventListener("click", closeConfirm);
    $("modal-backdrop").addEventListener("click", (e) => {
      if (e.target === $("modal-backdrop")) closeConfirm();
    });
    $("modal-confirm").addEventListener("click", () => {
      const fn = state.pendingAction;
      closeConfirm();
      if (fn) fn();
    });

    document.addEventListener("keydown", (e) => {
      const settingsOpen = !$("settings-backdrop").classList.contains("hidden");
      if (settingsOpen) {
        if (e.key === "Escape") {
          e.preventDefault();
          closeSettings();
        }
        return;
      }

      const modalOpen = !$("modal-backdrop").classList.contains("hidden");
      if (modalOpen) {
        if (e.key === "Escape") {
          e.preventDefault();
          closeConfirm();
          return;
        }
        if (e.key === "Tab") {
          const focusables = [$("modal-cancel"), $("modal-confirm")];
          const first = focusables[0], last = focusables[focusables.length - 1];
          if (e.shiftKey && document.activeElement === first) {
            e.preventDefault();
            last.focus();
          } else if (!e.shiftKey && document.activeElement === last) {
            e.preventDefault();
            first.focus();
          }
        }
        return;
      }

      // 快捷键 R 刷新（输入时不拦截）
      const tag = (document.activeElement?.tagName || "").toLowerCase();
      if (e.key.toLowerCase() === "r" && !e.ctrlKey && !e.metaKey && !e.altKey && tag !== "input" && tag !== "textarea") {
        e.preventDefault();
        fetchState(true);
      }
    });

    // 净值曲线时间范围切换
    $("chart-range-tabs").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-range]");
      if (!btn) return;
      state.chartRange = btn.dataset.range;
      document.querySelectorAll("[data-range]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      const v2 = (state.data?.strategies || [])[0] || {};
      renderEquityChart(v2.metrics?.sparkline || []);
    });

    // 净值曲线鼠标与键盘交互
    const chartStage = $("equity-chart-stage");
    chartStage.addEventListener("mousemove", (e) => {
      const svg = $("v2-equity-svg");
      const g = svg._geom;
      if (!g || state.chartPoints.length < 2) return;
      const rect = svg.getBoundingClientRect();
      const svgX = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * g.W;
      const ratio = (svgX - g.padL) / Math.max(g.plotW, 1);
      const idx = Math.round(ratio * (state.chartPoints.length - 1));
      showChartHover(idx);
    });
    chartStage.addEventListener("mouseleave", hideChartHover);
    chartStage.addEventListener("keydown", (e) => {
      if (!state.chartPoints.length) return;
      if (e.key === "ArrowRight") {
        e.preventDefault();
        const next = state.chartHoverIdx < 0 ? 0 : state.chartHoverIdx + 1;
        showChartHover(next);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        const prev = state.chartHoverIdx < 0 ? state.chartPoints.length - 1 : state.chartHoverIdx - 1;
        showChartHover(prev);
      } else if (e.key === "Escape") {
        hideChartHover();
      }
    });

    // V1 搜索与表头排序
    $("v1-search").addEventListener("input", (e) => {
      state.v1Query = e.target.value || "";
      if (state.data) renderV1((state.data.strategies || [])[1] || {});
    });

    document.querySelectorAll("[data-v1-sort]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.v1Sort;
        if (state.v1SortKey === k) {
          state.v1SortAsc = !state.v1SortAsc;
        } else {
          state.v1SortKey = k;
          state.v1SortAsc = k === "rank";
        }
        document.querySelectorAll("[data-v1-sort]").forEach((b) => {
          const active = b.dataset.v1Sort === state.v1SortKey;
          b.classList.toggle("active", active);
          const th = b.closest("th");
          if (th) th.setAttribute("aria-sort", active ? (state.v1SortAsc ? "ascending" : "descending") : "none");
          const ind = b.querySelector(".sort-ind");
          if (ind) ind.textContent = active ? (state.v1SortAsc ? "↑" : "↓") : "";
        });
        if (state.data) renderV1((state.data.strategies || [])[1] || {});
      });
    });

    // 日志过滤、关键词检索与 CSV 导出
    $("log-filters").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-log-filter]");
      if (!btn) return;
      state.logFilter = btn.dataset.logFilter;
      document.querySelectorAll("[data-log-filter]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      if (state.data) renderLogs(state.data.logs || []);
    });

    $("log-search").addEventListener("input", (e) => {
      state.logQuery = e.target.value || "";
      if (state.data) renderLogs(state.data.logs || []);
    });

    $("btn-export-logs").addEventListener("click", exportFilteredLogsCsv);

    // 复制单条委托与复制全部
    document.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-copy]");
      if (!btn) return;
      const text = btn.dataset.copy;
      navigator.clipboard?.writeText(text).then(() => {
        btn.classList.add("copied");
        btn.innerHTML = `${ICONS.check}<span>已复制</span>`;
        showToast(`已复制：${text}`);
        setTimeout(() => {
          btn.classList.remove("copied");
          btn.innerHTML = `${ICONS.copy}<span>复制委托</span>`;
        }, 1600);
      });
    });

    $("btn-copy-all").addEventListener("click", () => {
      const v2 = (state.data?.strategies || [])[0] || {};
      const picks = v2.picks || [];
      if (!picks.length) return;
      const lines = picks.map((p) => `#${p.rank} ${p.code} ${p.name} 建议限价¥${Number(p.limit_buy_price).toFixed(2)} 仓位${p.slot_alloc_pct}%`);
      navigator.clipboard?.writeText(lines.join("\n")).then(() => {
        showToast(`已复制全部 ${picks.length} 条建议委托`);
      });
    });

    // 本地 1 秒时钟与倒计时心跳（首帧立即渲染，消除 --:--:-- 闪烁）
    const tickClock = (stepCountdown = false) => {
      const now = new Date();
      const pad = (x) => String(x).padStart(2, "0");
      $("live-clock").textContent = `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;
      if (stepCountdown) {
        if (state.next0925Sec > 0) state.next0925Sec -= 1;
        if (state.next1830Sec > 0) state.next1830Sec -= 1;
        updateCountdownTexts();
      }
    };
    tickClock(false);
    setInterval(() => tickClock(true), 1000);

    // 兜底每 60 秒静默同步
    setInterval(() => fetchState(false), 60000);
  }

  initPreferences();
  bindEvents();
  fetchState();
  connectSSE();
})();
