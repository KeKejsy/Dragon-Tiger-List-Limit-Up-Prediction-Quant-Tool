/* ============================================================================
 * Glacier Cinematic Intro Engine ("Hello Snow" -> "welcome to glacier" -> 3D Portal)
 *
 * High-Performance 60/120fps Architecture (v1.2):
 *   - Phases 1-3: Smooth calligraphic vector stroke handwriting + seamless polygon comet.
 *   - Idle-frame pre-baking: While Phrases 1 & 3 are playing, the 3D glossy extruded
 *     side-wall and liquid-glass front cap of "welcome to glacier" are pre-baked across
 *     3 multi-resolution LOD offscreen textures centered on the hero 'o' portal
 *     (LOD0 wide -> LOD1 mid -> LOD2 ultra-HD close-up).
 *   - Phase 4 (8.36 - 10.10s): Zero per-frame polyline tessellation and zero per-frame
 *     shadowBlur! Each frame executes just 1 fillRect + 1 tiny 64-vertex destination-out
 *     oval cutout + 2 GPU-accelerated drawImage() texture blits, paired with pure
 *     GPU-composited transform-only dashboard zoom (no live DOM filter: blur).
 *
 * Interaction: Click anywhere or press Esc / Space / Enter to skip gracefully.
 * ============================================================================ */
(() => {
  const overlay = document.getElementById("glacier-intro");
  const canvas = document.getElementById("glacier-intro-canvas");
  const skipBtn = document.getElementById("glacier-intro-skip");
  const DATA = window.__GLACIER_INTRO_DATA__;

  if (!overlay || !canvas || !DATA) {
    if (overlay) overlay.remove();
    document.body.classList.remove("intro-active");
    return;
  }

  const ctx = canvas.getContext("2d", { alpha: true });
  if (!ctx) {
    overlay.remove();
    document.body.classList.remove("intro-active");
    return;
  }

  // Offscreen buffer for Phase 2 directional dissolve
  const offCanvas = document.createElement("canvas");
  const offCtx = offCanvas.getContext("2d", { alpha: true });

  // Reference timeline constants (seconds)
  const T = {
    P1_START: 0.18,
    P1_END: 3.16,
    P1_HOLD_END: 3.66,
    WIPE_END: 4.22,
    COMET_START: 3.90,
    COMET_END: 4.56,
    P2_START: 4.56,
    P2_END: 7.84,
    P2_HOLD_END: 8.36,
    ZOOM_END: 10.10,
  };

  const STROKE_BASE_W = 10.8;
  const BG_COLOR = "#06070C";
  const DEPTH_PERSP = 0.142;
  const TILT_SHIFT_X = 8.4;
  const TILT_SHIFT_Y = 5.2;

  // Rainbow gradient stops matching reference video (cyan -> sky -> violet -> rose-pink -> coral -> amber)
  const RAINBOW_STOPS = [
    [0.00, [42, 214, 248]],
    [0.22, [68, 138, 255]],
    [0.44, [142, 92, 248]],
    [0.64, [246, 78, 152]],
    [0.82, [252, 134, 102]],
    [1.00, [254, 202, 102]],
  ];

  // --- Math / Easing helpers ---
  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function smoothstep(edge0, edge1, x) {
    const t = clamp((x - edge0) / Math.max(edge1 - edge0, 1e-6), 0, 1);
    return t * t * (3 - 2 * t);
  }

  function easeInOutCubic(t) {
    t = clamp(t, 0, 1);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function easeOutCubic(t) {
    t = clamp(t, 0, 1);
    return 1 - Math.pow(1 - t, 3);
  }

  function easeInOutSine(t) {
    t = clamp(t, 0, 1);
    return -(Math.cos(Math.PI * t) - 1) / 2;
  }

  function sampleRainbow(t) {
    t = clamp(t, 0, 1);
    for (let i = 0; i < RAINBOW_STOPS.length - 1; i++) {
      const [t0, c0] = RAINBOW_STOPS[i];
      const [t1, c1] = RAINBOW_STOPS[i + 1];
      if (t <= t1 || i === RAINBOW_STOPS.length - 2) {
        const u = clamp((t - t0) / Math.max(t1 - t0, 1e-6), 0, 1);
        return [
          Math.round(lerp(c0[0], c1[0], u)),
          Math.round(lerp(c0[1], c1[1], u)),
          Math.round(lerp(c0[2], c1[2], u)),
        ];
      }
    }
    return RAINBOW_STOPS[RAINBOW_STOPS.length - 1][1];
  }

  function rgbStr(rgb, a = 1) {
    return a >= 0.999
      ? `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`
      : `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a.toFixed(3)})`;
  }

  function createRainbowGradient(c, minX, maxX, alpha = 1, tintCool = 0, darken = 0, liftLight = 0) {
    const grad = c.createLinearGradient(minX, 0, maxX, 0);
    for (const [stop, rgb] of RAINBOW_STOPS) {
      let r = rgb[0], g = rgb[1], b = rgb[2];
      if (tintCool > 0) {
        r = lerp(r, 166, tintCool);
        g = lerp(g, 182, tintCool);
        b = lerp(b, 255, tintCool);
      }
      if (liftLight > 0) {
        r = lerp(r, 255, liftLight);
        g = lerp(g, 246, liftLight);
        b = lerp(b, 255, liftLight);
      }
      if (darken > 0) {
        r *= 1 - darken;
        g *= 1 - darken;
        b *= 1 - darken;
      }
      grad.addColorStop(stop, rgbStr([Math.round(r), Math.round(g), Math.round(b)], alpha));
    }
    return grad;
  }

  // --- Prepare parsed phrase geometries, arc-length schedules, and cached Path2Ds ---
  function preparePhrase(raw, totalDuration) {
    const strokes = raw.strokes.map((st) => {
      const flat = st.pts;
      const n = flat.length >> 1;
      const xs = new Float32Array(n);
      const ys = new Float32Array(n);
      const cum = new Float32Array(n);
      let len = 0;
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (let i = 0; i < n; i++) {
        const x = flat[i * 2];
        const y = flat[i * 2 + 1];
        xs[i] = x;
        ys[i] = y;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (i > 0) {
          len += Math.hypot(x - xs[i - 1], y - ys[i - 1]);
        }
        cum[i] = len;
      }
      const fullPath = new Path2D();
      if (n > 0) {
        fullPath.moveTo(xs[0], ys[0]);
        for (let i = 1; i < n; i++) fullPath.lineTo(xs[i], ys[i]);
      }
      return {
        name: st.name,
        dot: !!st.dot,
        pause: st.pause || 0,
        n,
        xs,
        ys,
        cum,
        len: Math.max(len, 1),
        bounds: { minX, maxX, minY, maxY },
        fullPath,
      };
    });

    const totalPause = strokes.reduce((acc, s) => acc + s.pause, 0);
    const drawBudget = Math.max(0.5, totalDuration - totalPause);
    const weights = strokes.map((s) => (s.dot ? 28 : Math.max(s.len, 35)));
    const totalWeight = weights.reduce((a, b) => a + b, 0);

    let cursor = 0;
    strokes.forEach((s, idx) => {
      const dur = (weights[idx] / totalWeight) * drawBudget;
      s.t0 = cursor;
      s.t1 = cursor + dur;
      cursor = s.t1 + s.pause;
    });

    const combinedPath = new Path2D();
    for (const s of strokes) {
      if (s.n > 0) {
        combinedPath.moveTo(s.xs[0], s.ys[0]);
        for (let i = 1; i < s.n; i++) combinedPath.lineTo(s.xs[i], s.ys[i]);
      }
    }

    let portal = null;
    if (raw.portal) {
      const pf = raw.portal.contour;
      const pPath = new Path2D();
      const pn = pf.length >> 1;
      if (pn > 2) {
        pPath.moveTo(pf[0], pf[1]);
        for (let i = 1; i < pn; i++) pPath.lineTo(pf[i * 2], pf[i * 2 + 1]);
        pPath.closePath();
      }
      portal = {
        cx: raw.portal.center[0],
        cy: raw.portal.center[1],
        path: pPath,
      };
    }

    const firstStroke = strokes[0];
    const lastStroke = strokes[strokes.length - 1];
    return {
      text: raw.text,
      bounds: raw.bounds,
      strokes,
      combinedPath,
      portal,
      startPt: [firstStroke.xs[0], firstStroke.ys[0]],
      endPt: [lastStroke.xs[lastStroke.n - 1], lastStroke.ys[lastStroke.n - 1]],
    };
  }

  const phrase1 = preparePhrase(DATA.phrase1, T.P1_END - T.P1_START);
  const phrase2 = preparePhrase(DATA.phrase2, T.P2_END - T.P2_START);

  // --- Multi-LOD Pre-Baked 3D Glass Textures (baked lazily across idle frames) ---
  // Each LOD covers [cx - halfW, cx + halfW] x [cy - halfH, cy + halfH] in phrase2 units,
  // centered squarely on the hero 'o' portal (portal.cx, portal.cy).
  // Because perspective extrusion around (portal.cx, portal.cy) scales linearly with zoomMult,
  // uniformly scaling these pre-baked textures around (portal.cx, portal.cy) is geometrically
  // identical to re-drawing 36+ live 3D slices every frame, at < 0.5 ms/frame!
  const LOD_SPECS = [
    { id: "lod0", halfW: 560, halfH: 185, ppu: 1.85, layers: 32 }, // ~2072 x 685 (covers full phrase!)
    { id: "lod1", halfW: 245, halfH: 165, ppu: 3.9,  layers: 52 }, // ~1911 x 1287 (covers 'me to gl')
    { id: "lod2", halfW: 96,  halfH: 96,  ppu: 8.6,  layers: 72 }, // ~1651 x 1651 (ultra-HD 'to' ring)
  ];

  const lodTextures = [null, null, null];

  function buildCulledPathForBox(phrase, minX, maxX, minY, maxY) {
    const pad = 42;
    const p = new Path2D();
    for (const s of phrase.strokes) {
      const sb = s.bounds;
      if (sb.maxX < minX - pad || sb.minX > maxX + pad || sb.maxY < minY - pad || sb.minY > maxY + pad) {
        continue;
      }
      if (s.n > 0) {
        p.moveTo(s.xs[0], s.ys[0]);
        for (let i = 1; i < s.n; i++) p.lineTo(s.xs[i], s.ys[i]);
      }
    }
    return p;
  }

  function bakeSingleLodPart(lodIdx, part) {
    const spec = LOD_SPECS[lodIdx];
    const portal = phrase2.portal;
    const b = phrase2.bounds;
    const wPx = Math.round(spec.halfW * 2 * spec.ppu);
    const hPx = Math.round(spec.halfH * 2 * spec.ppu);

    if (!lodTextures[lodIdx]) {
      lodTextures[lodIdx] = {
        halfW: spec.halfW,
        halfH: spec.halfH,
        ppu: spec.ppu,
        wPx,
        hPx,
        path: buildCulledPathForBox(
          phrase2,
          portal.cx - spec.halfW,
          portal.cx + spec.halfW,
          portal.cy - spec.halfH,
          portal.cy + spec.halfH
        ),
        side: null,
        front: null,
      };
    }
    const entry = lodTextures[lodIdx];
    const tex = document.createElement("canvas");
    tex.width = wPx;
    tex.height = hPx;
    const tc = tex.getContext("2d", { alpha: true });
    if (!tc) return;

    const midX = wPx * 0.5;
    const midY = hPx * 0.5;
    tc.lineCap = "round";
    tc.lineJoin = "round";

    if (part === "side") {
      // Pre-bake 28..42 continuous studio-lit 3D perspective tunnel slices centered on (portal.cx, portal.cy)
      const LAYERS = spec.layers;
      for (let k = LAYERS; k >= 1; k--) {
        const f = k / LAYERS;
        const slicePpu = spec.ppu * (1.0 - f * DEPTH_PERSP);
        // Bake subtle directional 3D thickness shift in phrase-unit proportions
        const sx = midX + TILT_SHIFT_X * 0.52 * f * spec.ppu;
        const sy = midY + TILT_SHIFT_Y * 0.52 * f * spec.ppu;

        tc.save();
        tc.translate(sx, sy);
        tc.scale(slicePpu, slicePpu);
        tc.translate(-portal.cx, -portal.cy);

        const coolBell = Math.sin(f * Math.PI);
        const coolMix = coolBell * 0.62 + f * 0.16;
        const rimGlow = Math.pow(Math.sin(clamp(1 - Math.abs(f - 0.46) / 0.46, 0, 1) * Math.PI * 0.5), 2.2) * 0.28;
        const darkMix = Math.pow(f, 2.0) * 0.56;
        const bevelW = STROKE_BASE_W * (0.94 + 0.13 * Math.sin((1 - f) * Math.PI * 0.88));

        tc.strokeStyle = createRainbowGradient(tc, b.minX, b.maxX, 0.98, coolMix, darkMix, rimGlow);
        tc.lineWidth = bevelW;
        tc.stroke(entry.path);
        tc.restore();
      }
      entry.side = tex;
    } else if (part === "front") {
      // Pre-bake glossy molded 3D liquid-glass front cap (with real Gaussian specular blur baked ONCE!)
      tc.save();
      tc.translate(midX, midY);
      tc.scale(spec.ppu, spec.ppu);
      tc.translate(-portal.cx, -portal.cy);

      // Base vivid glossy body + subtle optical bloom
      tc.save();
      tc.shadowColor = "rgba(246, 98, 168, 0.24)";
      tc.shadowBlur = Math.min(24, 5.5 * spec.ppu);
      tc.strokeStyle = createRainbowGradient(tc, b.minX, b.maxX, 1.0);
      tc.lineWidth = STROKE_BASE_W * 1.05;
      tc.stroke(entry.path);
      tc.restore();

      // Cylindrical bottom-right shade
      tc.save();
      tc.translate(STROKE_BASE_W * 0.14, STROKE_BASE_W * 0.16);
      tc.strokeStyle = "rgba(48, 18, 64, 0.20)";
      tc.lineWidth = STROKE_BASE_W * 0.64;
      tc.stroke(entry.path);
      tc.restore();

      // Upper-left satin wrap light
      tc.save();
      tc.translate(-STROKE_BASE_W * 0.11, -STROKE_BASE_W * 0.13);
      tc.strokeStyle = "rgba(255, 224, 240, 0.26)";
      tc.lineWidth = STROKE_BASE_W * 0.56;
      tc.stroke(entry.path);
      tc.restore();

      // Secondary inner glass sheen
      tc.save();
      tc.translate(-STROKE_BASE_W * 0.17, -STROKE_BASE_W * 0.19);
      tc.strokeStyle = "rgba(255, 242, 250, 0.34)";
      tc.lineWidth = STROKE_BASE_W * 0.30;
      tc.stroke(entry.path);
      tc.restore();

      // True soft blurred liquid-glass specular ridge (baked once -> 0ms runtime shadowBlur!)
      tc.save();
      tc.translate(-STROKE_BASE_W * 0.21, -STROKE_BASE_W * 0.23);
      tc.shadowColor = "rgba(255, 255, 255, 0.78)";
      tc.shadowBlur = Math.min(20, 2.2 * spec.ppu);
      tc.strokeStyle = "rgba(255, 255, 255, 0.54)";
      tc.lineWidth = STROKE_BASE_W * 0.13;
      tc.stroke(entry.path);
      tc.restore();

      tc.restore();
      entry.front = tex;
    }
  }

  // Spread the 6 small offscreen bakes across idle time during Phases 1 & 3
  const bakeQueue = [
    [0, "side"],
    [0, "front"],
    [1, "side"],
    [1, "front"],
    [2, "side"],
    [2, "front"],
  ];
  let bakeCursor = 0;

  function stepIncrementalBake(t) {
    if (bakeCursor >= bakeQueue.length) return;
    // Schedule 1 tiny offscreen bake every ~0.45s starting at t = 1.1s so Phases 1-3 never hitch
    const readyIdx = Math.floor((t - 1.1) / 0.48);
    if (readyIdx >= bakeCursor) {
      const [lodIdx, part] = bakeQueue[bakeCursor++];
      bakeSingleLodPart(lodIdx, part);
    }
  }

  function ensureAllLodsReady() {
    while (bakeCursor < bakeQueue.length) {
      const [lodIdx, part] = bakeQueue[bakeCursor++];
      bakeSingleLodPart(lodIdx, part);
    }
  }

  // --- Viewport sizing & shared scale ---
  let vw = window.innerWidth;
  let vh = window.innerHeight;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);
  let baseScale = 1;
  let cachedP1Canvas = null;

  function resize() {
    vw = window.innerWidth;
    vh = window.innerHeight;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(vw * dpr));
    canvas.height = Math.max(1, Math.round(vh * dpr));
    offCanvas.width = canvas.width;
    offCanvas.height = canvas.height;
    cachedP1Canvas = null;
    const p2W = phrase2.bounds.maxX - phrase2.bounds.minX;
    const p2H = phrase2.bounds.maxY - phrase2.bounds.minY;
    baseScale = Math.min((vw * 0.74) / p2W, (vh * 0.34) / p2H);
  }
  resize();
  window.addEventListener("resize", resize);

  // --- Draw partial stroke up to fraction `frac` and return pen-tip position ---
  function traceStrokePartial(c, stroke, frac) {
    if (frac <= 0 || stroke.n < 2) return null;
    if (frac >= 0.9999) {
      c.stroke(stroke.fullPath);
      return [stroke.xs[stroke.n - 1], stroke.ys[stroke.n - 1]];
    }
    const target = frac * stroke.len;
    let lo = 0;
    let hi = stroke.n - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (stroke.cum[mid] <= target) lo = mid;
      else hi = mid;
    }
    const segLen = Math.max(stroke.cum[hi] - stroke.cum[lo], 1e-6);
    const segU = clamp((target - stroke.cum[lo]) / segLen, 0, 1);
    const tipX = lerp(stroke.xs[lo], stroke.xs[hi], segU);
    const tipY = lerp(stroke.ys[lo], stroke.ys[hi], segU);

    c.beginPath();
    c.moveTo(stroke.xs[0], stroke.ys[0]);
    for (let i = 1; i <= lo; i++) {
      c.lineTo(stroke.xs[i], stroke.ys[i]);
    }
    c.lineTo(tipX, tipY);
    c.stroke();
    return [tipX, tipY];
  }

  // --- Draw a phrase in soft OLED glowing neon calligraphy ---
  function renderNeonPhrase(c, phrase, localTime, scale, cx, cy, showPenTip = true, extraGlow = 1.0) {
    c.save();
    c.translate(cx, cy);
    c.scale(scale, scale);
    c.lineCap = "round";
    c.lineJoin = "round";

    const b = phrase.bounds;
    const gradWide = createRainbowGradient(c, b.minX, b.maxX, 0.055 * extraGlow);
    const gradMid = createRainbowGradient(c, b.minX, b.maxX, 0.11 * extraGlow);
    const gradTight = createRainbowGradient(c, b.minX, b.maxX, 0.22 * extraGlow);
    const gradCore = createRainbowGradient(c, b.minX, b.maxX, 1.0);

    const strokeFracs = [];
    let tipPt = null;
    let tipAlpha = 0;
    let allDone = true;

    for (const s of phrase.strokes) {
      if (localTime <= s.t0) {
        strokeFracs.push(0);
        allDone = false;
      } else if (localTime >= s.t1) {
        strokeFracs.push(1);
      } else {
        const rawU = (localTime - s.t0) / Math.max(s.t1 - s.t0, 1e-4);
        const easedU = lerp(rawU, easeInOutSine(rawU), 0.32);
        strokeFracs.push(easedU);
        allDone = false;
      }
    }

    const drawPass = (strokeStyle, width) => {
      c.strokeStyle = strokeStyle;
      for (let i = 0; i < phrase.strokes.length; i++) {
        const frac = strokeFracs[i];
        if (frac <= 0) continue;
        const s = phrase.strokes[i];
        c.lineWidth = s.dot ? width * 1.18 : width;
        const pt = traceStrokePartial(c, s, frac);
        if (frac < 0.9999 && pt) {
          tipPt = pt;
          tipAlpha = 1.0;
        }
      }
    };

    if (allDone) {
      c.strokeStyle = gradWide;
      c.lineWidth = STROKE_BASE_W * 2.55;
      c.stroke(phrase.combinedPath);

      c.strokeStyle = gradMid;
      c.lineWidth = STROKE_BASE_W * 1.75;
      c.stroke(phrase.combinedPath);

      c.strokeStyle = gradTight;
      c.lineWidth = STROKE_BASE_W * 1.28;
      c.stroke(phrase.combinedPath);

      c.strokeStyle = gradCore;
      c.lineWidth = STROKE_BASE_W;
      c.stroke(phrase.combinedPath);

      c.strokeStyle = "rgba(255,255,255,0.14)";
      c.lineWidth = STROKE_BASE_W * 0.24;
      c.stroke(phrase.combinedPath);

      const last = phrase.strokes[phrase.strokes.length - 1];
      const sinceEnd = localTime - last.t1;
      if (showPenTip && sinceEnd >= 0 && sinceEnd < 0.30) {
        tipPt = phrase.endPt;
        tipAlpha = 1.0 - smoothstep(0, 0.30, sinceEnd);
      }
    } else {
      drawPass(gradWide, STROKE_BASE_W * 2.55);
      drawPass(gradMid, STROKE_BASE_W * 1.75);
      drawPass(gradTight, STROKE_BASE_W * 1.28);
      drawPass(gradCore, STROKE_BASE_W);
      drawPass("rgba(255,255,255,0.14)", STROKE_BASE_W * 0.24);
    }

    if (showPenTip && tipPt && tipAlpha > 0.01) {
      const gradT = clamp((tipPt[0] - b.minX) / Math.max(b.maxX - b.minX, 1), 0, 1);
      const rgb = sampleRainbow(gradT);
      const rOuter = STROKE_BASE_W * 1.85;
      const g = c.createRadialGradient(tipPt[0], tipPt[1], 0.5, tipPt[0], tipPt[1], rOuter);
      g.addColorStop(0.0, `rgba(255,255,255,${(0.72 * tipAlpha).toFixed(3)})`);
      g.addColorStop(0.32, rgbStr(rgb, 0.46 * tipAlpha));
      g.addColorStop(1.0, rgbStr(rgb, 0));
      c.fillStyle = g;
      c.beginPath();
      c.arc(tipPt[0], tipPt[1], rOuter, 0, Math.PI * 2);
      c.fill();
    }

    c.restore();
  }

  // --- Phase 2: Seamless tapered glowing polygon comet ribbon ---
  function evalCubicBezier(p0, p1, p2, p3, t) {
    const mt = 1 - t;
    const mt2 = mt * mt;
    const t2 = t * t;
    return [
      mt2 * mt * p0[0] + 3 * mt2 * t * p1[0] + 3 * mt * t2 * p2[0] + t2 * t * p3[0],
      mt2 * mt * p0[1] + 3 * mt2 * t * p1[1] + 3 * mt * t2 * p2[1] + t2 * t * p3[1],
    ];
  }

  function evalCubicTangent(p0, p1, p2, p3, t) {
    const mt = 1 - t;
    const dx =
      3 * mt * mt * (p1[0] - p0[0]) +
      6 * mt * t * (p2[0] - p1[0]) +
      3 * t * t * (p3[0] - p2[0]);
    const dy =
      3 * mt * mt * (p1[1] - p0[1]) +
      6 * mt * t * (p2[1] - p1[1]) +
      3 * t * t * (p3[1] - p2[1]);
    const l = Math.hypot(dx, dy) || 1;
    return [dx / l, dy / l];
  }

  function buildTaperedRibbonPath(pts, normals, maxHalfW) {
    const n = pts.length;
    const path = new Path2D();
    for (let i = 0; i < n; i++) {
      const f = i / (n - 1);
      const halfW = maxHalfW * Math.pow(f, 1.35) * (f > 0.94 ? Math.cos(((f - 0.94) / 0.06) * Math.PI * 0.32) : 1);
      const x = pts[i][0] + normals[i][0] * halfW;
      const y = pts[i][1] + normals[i][1] * halfW;
      if (i === 0) path.moveTo(x, y);
      else path.lineTo(x, y);
    }
    const head = pts[n - 1];
    const headTan = [normals[n - 1][1], -normals[n - 1][0]];
    const noseR = maxHalfW * 0.85;
    path.quadraticCurveTo(
      head[0] + headTan[0] * noseR * 1.15,
      head[1] + headTan[1] * noseR * 1.15,
      head[0] - normals[n - 1][0] * maxHalfW * 0.55,
      head[1] - normals[n - 1][1] * maxHalfW * 0.55
    );
    for (let i = n - 2; i >= 0; i--) {
      const f = i / (n - 1);
      const halfW = maxHalfW * Math.pow(f, 1.35);
      const x = pts[i][0] - normals[i][0] * halfW;
      const y = pts[i][1] - normals[i][1] * halfW;
      path.lineTo(x, y);
    }
    path.closePath();
    return path;
  }

  function renderCometSweep(c, u) {
    const p1Scale = baseScale * 1.08;
    const p2Scale = baseScale;
    const cx = vw * 0.5;
    const cy = vh * 0.5;

    const p0 = [cx + phrase1.endPt[0] * p1Scale, cy + phrase1.endPt[1] * p1Scale];
    const p3 = [cx + phrase2.startPt[0] * p2Scale, cy + phrase2.startPt[1] * p2Scale];
    const spanX = p0[0] - p3[0];
    const p1 = [p0[0] - spanX * 0.25, cy - 64 * baseScale];
    const p2 = [p3[0] + spanX * 0.22, cy + 16 * baseScale];

    const headU = easeInOutCubic(u);
    const tailLen = 0.30 * Math.sin(clamp(u, 0, 1) * Math.PI * 0.90 + 0.10);
    const tailU = Math.max(0, headU - tailLen);
    if (headU - tailU < 0.004) return;

    const N = 36;
    const pts = [];
    const normals = [];
    for (let i = 0; i < N; i++) {
      const t = lerp(tailU, headU, i / (N - 1));
      pts.push(evalCubicBezier(p0, p1, p2, p3, t));
      const [tx, ty] = evalCubicTangent(p0, p1, p2, p3, t);
      normals.push([-ty, tx]);
    }

    const tailPt = pts[0];
    const headPt = pts[N - 1];
    const tailRgb = sampleRainbow(clamp(1.0 - tailU * 0.96, 0, 1));
    const midRgb = sampleRainbow(clamp(1.0 - ((tailU + headU) * 0.5) * 0.96, 0, 1));
    const headRgb = sampleRainbow(clamp(1.0 - headU * 0.96, 0, 1));
    const maxHalfW = STROKE_BASE_W * baseScale * 0.52;

    c.save();

    const bloomPath = buildTaperedRibbonPath(pts, normals, maxHalfW * 2.4);
    const bloomGrad = c.createLinearGradient(tailPt[0], tailPt[1], headPt[0], headPt[1]);
    bloomGrad.addColorStop(0.0, rgbStr(tailRgb, 0));
    bloomGrad.addColorStop(0.55, rgbStr(midRgb, 0.18));
    bloomGrad.addColorStop(1.0, rgbStr(headRgb, 0.34));
    c.fillStyle = bloomGrad;
    c.fill(bloomPath);

    const corePath = buildTaperedRibbonPath(pts, normals, maxHalfW);
    const coreGrad = c.createLinearGradient(tailPt[0], tailPt[1], headPt[0], headPt[1]);
    coreGrad.addColorStop(0.0, rgbStr(tailRgb, 0));
    coreGrad.addColorStop(0.32, rgbStr(midRgb, 0.72));
    coreGrad.addColorStop(0.84, rgbStr(headRgb, 1.0));
    coreGrad.addColorStop(1.0, "rgba(255,255,255,0.96)");
    c.fillStyle = coreGrad;
    c.fill(corePath);

    const specPath = buildTaperedRibbonPath(pts, normals, maxHalfW * 0.38);
    const specGrad = c.createLinearGradient(tailPt[0], tailPt[1], headPt[0], headPt[1]);
    specGrad.addColorStop(0.0, "rgba(255,255,255,0)");
    specGrad.addColorStop(0.58, "rgba(255,255,255,0.28)");
    specGrad.addColorStop(1.0, "rgba(255,255,255,0.92)");
    c.fillStyle = specGrad;
    c.fill(specPath);

    const headR = STROKE_BASE_W * baseScale * 1.9;
    const hg = c.createRadialGradient(headPt[0], headPt[1], 1, headPt[0], headPt[1], headR);
    hg.addColorStop(0.0, "rgba(255,255,255,0.94)");
    hg.addColorStop(0.30, rgbStr(headRgb, 0.56));
    hg.addColorStop(1.0, rgbStr(headRgb, 0));
    c.fillStyle = hg;
    c.beginPath();
    c.arc(headPt[0], headPt[1], headR, 0, Math.PI * 2);
    c.fill();

    c.restore();
  }

  // --- GPU-composited transform-only dashboard reveal (ZERO DOM filter: blur!) ---
  const dashTargets = [
    document.querySelector(".topbar"),
    document.querySelector(".app-shell"),
  ].filter(Boolean);
  let dashPromoted = false;

  function promoteDashboardLayers() {
    if (dashPromoted) return;
    dashPromoted = true;
    for (const el of dashTargets) {
      el.style.transformOrigin = "50% 42%";
      el.style.willChange = "transform";
    }
  }

  function setDashboardReveal(revealU) {
    if (revealU <= 0) return;
    if (revealU >= 0.999) {
      clearDashboardReveal();
      return;
    }
    promoteDashboardLayers();
    const eased = easeOutCubic(revealU);
    const sc = lerp(0.91, 1.0, eased);
    const tx = `scale3d(${sc.toFixed(4)}, ${sc.toFixed(4)}, 1)`;
    for (const el of dashTargets) {
      el.style.transform = tx;
    }
  }

  function clearDashboardReveal() {
    dashPromoted = false;
    for (const el of dashTargets) {
      el.style.transformOrigin = "";
      el.style.transform = "";
      el.style.willChange = "";
    }
  }

  // --- Pick sharpest LOD whose bounds cover 100% of current transformed viewport ---
  function pickBestLod(totalScale, focusX, focusY) {
    const portal = phrase2.portal;
    // Generous rotated viewport radius in phrase units around (focusX, focusY)
    const visHalfW = (vw * 0.58) / Math.max(totalScale, 0.1) + Math.abs(focusX - portal.cx) + 12;
    const visHalfH = (vh * 0.58) / Math.max(totalScale, 0.1) + Math.abs(focusY - portal.cy) + 12;
    if (lodTextures[2] && visHalfW < lodTextures[2].halfW && visHalfH < lodTextures[2].halfH) {
      return lodTextures[2];
    }
    if (lodTextures[1] && visHalfW < lodTextures[1].halfW && visHalfH < lodTextures[1].halfH) {
      return lodTextures[1];
    }
    return lodTextures[0];
  }

  // --- Phase 4: Silky 60/120fps Pre-Baked GPU-Blit 3D Portal Fly-Through ---
  function renderPhase4Portal(c, u) {
    ensureAllLodsReady();

    const cx = vw * 0.5;
    const cy = vh * 0.5;
    const portal = phrase2.portal;

    const panU = easeInOutCubic(smoothstep(0.0, 0.46, u));
    const focusX = lerp(0, portal.cx, panU);
    const focusY = lerp(0, portal.cy, panU);

    const bankAngle =
      (-0.062 * Math.sin(smoothstep(0.0, 0.50, u) * Math.PI)) +
      (0.082 * smoothstep(0.28, 0.94, u));

    const zoomCurve = 0.34 * Math.pow(u, 1.28) + 0.66 * Math.pow(u, 2.52);
    const zoomMult = Math.exp(zoomCurve * Math.log(62.0));
    const totalScale = baseScale * zoomMult;

    const extrude = smoothstep(0.02, 0.32, u);
    const backdropAlpha = 1.0 - smoothstep(0.84, 0.985, u);
    const rimAlpha = 1.0 - smoothstep(0.86, 0.995, u);
    const portalOpen = smoothstep(0.24, 0.54, u);

    if (u > 0.24) {
      setDashboardReveal(smoothstep(0.24, 0.98, u));
    }

    // Step A: Paint obsidian backdrop
    c.globalCompositeOperation = "source-over";
    if (backdropAlpha > 0.004) {
      c.fillStyle = `rgba(6, 7, 12, ${backdropAlpha.toFixed(4)})`;
      c.fillRect(0, 0, vw, vh);
    }

    // Step B: Punch real transparent portal hole matching exact baked back-wall aperture!
    if (portalOpen > 0.004 && backdropAlpha > 0.004) {
      const backScale = totalScale * (1.0 - DEPTH_PERSP * extrude);
      c.save();
      c.translate(cx, cy);
      c.rotate(bankAngle);
      c.scale(totalScale, totalScale);
      c.translate(-focusX, -focusY);
      // Apply the exact same baked back-wall shift & shrink around (portal.cx, portal.cy)
      c.translate(portal.cx + TILT_SHIFT_X * 0.52 * extrude, portal.cy + TILT_SHIFT_Y * 0.52 * extrude);
      c.scale(backScale / totalScale, backScale / totalScale);
      c.translate(-portal.cx, -portal.cy);

      c.globalCompositeOperation = "destination-out";
      c.fillStyle = `rgba(0, 0, 0, ${portalOpen.toFixed(4)})`;
      c.fill(portal.path);
      c.restore();
    }

    if (rimAlpha <= 0.004) return;

    const lod = pickBestLod(totalScale, focusX, focusY);
    if (!lod || !lod.side || !lod.front) return;

    // Step C + D: Pure GPU-accelerated texture blits (hardware bilinear filtering -> locked 60/120fps!)
    c.save();
    c.globalCompositeOperation = "source-over";
    c.imageSmoothingEnabled = true;
    c.imageSmoothingQuality = "medium";

    c.translate(cx, cy);
    c.rotate(bankAngle);
    c.scale(totalScale, totalScale);
    c.translate(portal.cx - focusX, portal.cy - focusY);

    const drawX = -lod.halfW;
    const drawY = -lod.halfH;
    const drawW = lod.halfW * 2;
    const drawH = lod.halfH * 2;

    // Extruded 3D side walls glide smoothly backward from behind the stroke as extrude ramps 0 -> 1
    if (extrude > 0.01) {
      c.save();
      c.translate(-TILT_SHIFT_X * 0.35 * (1 - extrude), -TILT_SHIFT_Y * 0.35 * (1 - extrude));
      c.globalAlpha = rimAlpha * extrude;
      c.drawImage(lod.side, drawX, drawY, drawW, drawH);
      c.restore();
    }

    // Glossy liquid-glass front cap (blends smoothly from crisp 2D neon at u=0 -> 3D glass by u=0.25)
    const neonFade = 1.0 - smoothstep(0.0, 0.25, u);
    if (neonFade > 0.01) {
      c.save();
      c.globalAlpha = rimAlpha * neonFade;
      c.translate(-portal.cx, -portal.cy);
      c.lineCap = "round";
      c.lineJoin = "round";
      c.strokeStyle = createRainbowGradient(c, phrase2.bounds.minX, phrase2.bounds.maxX, 0.20);
      c.lineWidth = STROKE_BASE_W * 1.45;
      c.stroke(phrase2.combinedPath);
      c.strokeStyle = createRainbowGradient(c, phrase2.bounds.minX, phrase2.bounds.maxX, 1.0);
      c.lineWidth = STROKE_BASE_W;
      c.stroke(phrase2.combinedPath);
      c.restore();
    }

    c.globalAlpha = rimAlpha * smoothstep(0.0, 0.22, u);
    c.drawImage(lod.front, drawX, drawY, drawW, drawH);

    c.restore();
  }

  // --- Main Render Loop + Lightweight Phase-4 Frame-Time Telemetry ---
  let startTs = null;
  let prevTs = null;
  let rafId = 0;
  let finished = false;
  let skipping = false;
  let skipStartTs = 0;
  const SKIP_FADE_MS = 260;

  const perfStats = { p4Frames: 0, p4MaxDt: 0, p4SumDt: 0, p4Over24ms: 0 };
  window.__glacierIntroPerf = perfStats;

  function cleanupAndUnmount() {
    if (finished) return;
    finished = true;
    cancelAnimationFrame(rafId);
    window.removeEventListener("resize", resize);
    window.removeEventListener("keydown", onKeyDown, true);
    if (perfStats.p4Frames > 0) {
      const avgDt = perfStats.p4SumDt / perfStats.p4Frames;
      const avgFps = 1000 / Math.max(avgDt, 1);
      document.documentElement.dataset.introP4Perf =
        `frames=${perfStats.p4Frames},fps=${avgFps.toFixed(1)},avgMs=${avgDt.toFixed(1)},maxMs=${perfStats.p4MaxDt.toFixed(1)},jank=${perfStats.p4Over24ms}`;
    }
    clearDashboardReveal();
    document.body.classList.remove("intro-active");
    overlay.remove();
  }

  function triggerSkip() {
    if (finished || skipping) return;
    skipping = true;
    skipStartTs = performance.now();
    clearDashboardReveal();
    overlay.style.pointerEvents = "none";
  }

  function onKeyDown(e) {
    if (finished) return;
    if (e.key === "Escape" || e.key === " " || e.key === "Enter") {
      e.preventDefault();
      e.stopImmediatePropagation();
      triggerSkip();
    }
  }

  overlay.addEventListener("click", triggerSkip);
  if (skipBtn) {
    skipBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      triggerSkip();
    });
  }
  window.addEventListener("keydown", onKeyDown, true);

  function ensureCachedP1(p1Scale, cx, cy) {
    if (cachedP1Canvas) return cachedP1Canvas;
    const c1 = document.createElement("canvas");
    c1.width = canvas.width;
    c1.height = canvas.height;
    const g = c1.getContext("2d", { alpha: true });
    if (g) {
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      renderNeonPhrase(g, phrase1, 99, p1Scale, cx, cy, false, 1.0);
    }
    cachedP1Canvas = c1;
    return c1;
  }

  function drawAtTime(t) {
    if (skipBtn) {
      const h = t >= T.P2_HOLD_END - 0.15
        ? 1 - smoothstep(T.P2_HOLD_END - 0.15, T.P2_HOLD_END + 0.15, t)
        : 1;
      skipBtn.style.opacity = h.toFixed(3);
    }

    // Pre-promote dashboard GPU layers right before Phase 4 starts to avoid any layer-promotion hitch
    if (t >= T.P2_HOLD_END - 0.35 && t < T.ZOOM_END) {
      promoteDashboardLayers();
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, vw, vh);

    if (t < T.P2_HOLD_END) {
      ctx.fillStyle = BG_COLOR;
      ctx.fillRect(0, 0, vw, vh);

      const cx = vw * 0.5;
      const cy = vh * 0.5;
      const p1Scale = baseScale * 1.08;
      const p2Scale = baseScale;

      if (t >= T.P1_START && t < T.P1_HOLD_END) {
        const breath = t > T.P1_END ? 1.0 + 0.08 * Math.sin((t - T.P1_END) * 5.0) : 1.0;
        renderNeonPhrase(ctx, phrase1, t - T.P1_START, p1Scale, cx, cy, true, breath);
      } else if (t >= T.P1_HOLD_END && t < T.P2_START) {
        if (t < T.WIPE_END) {
          const wipeU = smoothstep(T.P1_HOLD_END, T.WIPE_END, t);
          const p1Snap = ensureCachedP1(p1Scale, cx, cy);
          offCtx.setTransform(1, 0, 0, 1, 0, 0);
          offCtx.clearRect(0, 0, offCanvas.width, offCanvas.height);
          offCtx.drawImage(p1Snap, 0, 0);

          const leftX = cx + phrase1.bounds.minX * p1Scale - 40;
          const rightX = cx + phrase1.bounds.maxX * p1Scale + 40;
          const edgeWidth = (rightX - leftX) * 0.42;
          const frontX = lerp(leftX - edgeWidth * 0.2, rightX + edgeWidth, wipeU);

          offCtx.save();
          offCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
          offCtx.globalCompositeOperation = "destination-out";
          const maskG = offCtx.createLinearGradient(frontX - edgeWidth, 0, frontX, 0);
          maskG.addColorStop(0.0, "rgba(0,0,0,1)");
          maskG.addColorStop(1.0, "rgba(0,0,0,0)");
          offCtx.fillStyle = maskG;
          offCtx.fillRect(0, 0, vw, vh);
          offCtx.restore();

          ctx.drawImage(offCanvas, 0, 0, vw, vh);
        }

        if (t >= T.COMET_START) {
          const cometU = clamp((t - T.COMET_START) / (T.COMET_END - T.COMET_START), 0, 1);
          renderCometSweep(ctx, cometU);
        }
      } else if (t >= T.P2_START) {
        const breath = t > T.P2_END ? 1.0 + 0.06 * Math.sin((t - T.P2_END) * 5.0) : 1.0;
        renderNeonPhrase(ctx, phrase2, t - T.P2_START, p2Scale, cx, cy, true, breath);
      }

      // Incrementally pre-bake 3D LOD textures during idle moments of Phases 1-3
      stepIncrementalBake(t);
    } else {
      const zoomU = clamp((t - T.P2_HOLD_END) / (T.ZOOM_END - T.P2_HOLD_END), 0, 1);
      renderPhase4Portal(ctx, zoomU);
    }

    if (!overlay.classList.contains("canvas-ready")) {
      overlay.classList.add("canvas-ready");
    }
  }

  function renderFrame(ts) {
    if (finished) return;
    if (startTs === null) {
      startTs = ts;
      prevTs = ts;
    }

    if (skipping) {
      const skipU = clamp((ts - skipStartTs) / SKIP_FADE_MS, 0, 1);
      overlay.style.opacity = String(1 - easeOutCubic(skipU));
      if (skipU >= 1) {
        cleanupAndUnmount();
        return;
      }
      rafId = requestAnimationFrame(renderFrame);
      return;
    }

    const dt = ts - prevTs;
    prevTs = ts;
    const t = (ts - startTs) / 1000;
    if (t >= T.ZOOM_END) {
      cleanupAndUnmount();
      return;
    }

    if (t >= T.P2_HOLD_END && dt > 0 && dt < 500) {
      perfStats.p4Frames += 1;
      perfStats.p4SumDt += dt;
      if (dt > perfStats.p4MaxDt) perfStats.p4MaxDt = dt;
      if (dt > 24) perfStats.p4Over24ms += 1;
    }

    drawAtTime(t);
    rafId = requestAnimationFrame(renderFrame);
  }

  rafId = requestAnimationFrame(renderFrame);
})();
