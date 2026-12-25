(function () {
  "use strict";

  const WORLD = window.OPENMAPTRUST_WORLD;
  const BERLIN = window.OPENMAPTRUST_BERLIN;
  const DATA = window.OPENMAPTRUST_DATA;
  const LB = DATA.leaderboard;
  const CASES = DATA.cases;
  const REDUCED = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const CLASS_STD = ["Supported", "Misaligned", "Contradicted", "Unverifiable"];
  const CLASS_OMIT = ["Rejected", "— (3-class)", "Confirmed Missing", "Unverifiable"];
  const PROB_COL = ["#14866E", "#D98A1B", "#CF4947", "#7A63B8"];

  const FAM_COL = {
    G3: "#12856E",
    G2: "#2468A2",
    G4: "#C94B45",
    G5: "#B88116",
    G1: "#7250A0",
    Hist: "#647880"
  };

  const regionById = (id) => WORLD.regions.find((r) => r.id === id) || WORLD.regions[0];

  // =========================================================================
  // 1. HERO LIVING GLOBAL OSM DENSITY TOUR + REAL OSM <-> EO REGIONAL LENS
  // =========================================================================
  const TOUR_STOPS = [
    {
      id: "basel",
      kicker: "WESTERN EUROPE · DENSE MAPPING CORE",
      city: "Basel, Switzerland",
      short: "Basel",
      gsd: "0.50 m Aerial",
      osm: "assets/regions/basel_osm.jpg",
      eo: "assets/regions/basel_eo.jpg",
      desc: "Mature European editing captures dense historic roofs, yet active redevelopment and multi-year edit lags still leave 13.9% structural anomalies."
    },
    {
      id: "dallas",
      kicker: "UNITED STATES · MATCHED AERIAL CORE",
      city: "Dallas, United States",
      short: "Dallas",
      gsd: "1.25 m NAIP",
      osm: "assets/regions/dallas_osm.jpg",
      eo: "assets/regions/dallas_eo.jpg",
      desc: "Part of the 39,893-claim U.S. NAIP anchor split: high road and suburban footprint coverage still hides rigid offsets, demolitions, and 15.0% canopy/blur occlusion."
    },
    {
      id: "medellin",
      kicker: "LATIN AMERICA · RAPID HILLSIDE GROWTH",
      city: "Medellín, Colombia",
      short: "Medellín",
      gsd: "0.10 m UAV",
      osm: "assets/regions/medellin_osm.jpg",
      eo: "assets/regions/medellin_eo.jpg",
      desc: "Steep informal hillside infill outpaces volunteer mapping: 39.9% of audited claims are real omissions or defects, and 45.8% require abstention under cloud/slope occlusion."
    },
    {
      id: "freetown",
      kicker: "WEST AFRICA · SPARSE MAPPING FRONTIER",
      city: "Freetown, Sierra Leone",
      short: "Freetown",
      gsd: "0.15 m UAV",
      osm: "assets/regions/freetown_osm.jpg",
      eo: "assets/regions/freetown_eo.jpg",
      desc: "Uneven global contributor density leaves rapidly expanding coastal settlements with 41.3% actionable defects—over 5× the rate of Utrecht or Auckland."
    },
    {
      id: "banepa",
      kicker: "SOUTH ASIA · COMMUNITY UAV MOSAIC",
      city: "Banepa, Nepal",
      short: "Banepa",
      gsd: "0.15 m UAV",
      osm: "assets/regions/banepa_osm.jpg",
      eo: "assets/regions/banepa_eo.jpg",
      desc: "High-resolution community drone imagery exposes tight Himalayan roofs and footpaths far beyond the 1.25 m orbital/aerial regime that trains most EO models."
    },
    {
      id: "brisbane",
      kicker: "OCEANIA · SUB-METER URBAN AUDIT",
      city: "Brisbane, Australia",
      short: "Brisbane",
      gsd: "0.50 m QSpatial",
      osm: "assets/regions/brisbane_osm.jpg",
      eo: "assets/regions/brisbane_eo.jpg",
      desc: "Crisp 0.50 m state orthophoto archives uncover 21.9% urban defects and test cross-hemisphere geometric generalization under distinct roof typologies."
    }
  ].map((s) => {
    const r = regionById(s.id);
    return Object.assign({}, s, {
      x: r.x,
      y: r.y,
      lat: r.lat,
      lon: r.lon,
      defect_pct: r.defect_pct,
      unverif_pct: r.unverif_pct,
      claims: r.claims,
      scenes: r.scenes,
      source: r.source
    });
  });

  const TOUR_MS = 3800;
  let hmMode = "tour"; // 'tour' | 'sites'
  let hmPlaying = !REDUCED;
  let tourIdx = 0;
  let prevTourIdx = TOUR_STOPS.length - 1;
  let tourElapsed = 0;
  let lensSweepPlaying = !REDUCED;
  let lensPhase = 0;
  let lensPct = 50;
  let globe = null;

  function fmtLatLon(lat, lon) {
    const ns = lat >= 0 ? "N" : "S";
    const ew = lon >= 0 ? "E" : "W";
    return `${Math.abs(lat).toFixed(2)}° ${ns}, ${Math.abs(lon).toFixed(2)}° ${ew}`;
  }

  function applyLensCurtain(pct) {
    lensPct = Math.max(8, Math.min(92, pct));
    document.getElementById("lens-over").style.clipPath = `inset(0 0 0 ${lensPct.toFixed(2)}%)`;
    document.getElementById("lens-line").style.left = `${lensPct.toFixed(2)}%`;
  }

  function syncGlobePins() {
    if (!globe) return;
    globe.setPins(hmMode === "sites" ? WORLD.regions : TOUR_STOPS);
  }

  let lensFadeTimer = null;

  function swapLensContent(applyFn, animateFade) {
    const lens = document.getElementById("geo-lens");
    if (!animateFade || !lens) { applyFn(); return; }
    if (lensFadeTimer) clearTimeout(lensFadeTimer);
    lens.classList.add("is-switching");
    lensFadeTimer = setTimeout(() => {
      applyFn();
      requestAnimationFrame(() => lens.classList.remove("is-switching"));
    }, 170);
  }

  function focusHeroStop(customRegion, animateCamera) {
    const cur = TOUR_STOPS[tourIdx];
    const prev = TOUR_STOPS[prevTourIdx];
    syncGlobePins();

    if (!customRegion) {
      const lbl = `${cur.short} · ${cur.defect_pct}% defects`;
      swapLensContent(() => {
        document.getElementById("lens-kicker").textContent = cur.kicker;
        document.getElementById("lens-city").textContent = cur.city;
        document.getElementById("lens-gsd").textContent = cur.gsd;
        document.getElementById("lens-img-osm").src = cur.osm;
        document.getElementById("lens-img-eo").src = cur.eo;
        document.getElementById("lens-def").textContent = `${cur.defect_pct}%`;
        document.getElementById("lens-unv").textContent = `${cur.unverif_pct}%`;
        document.getElementById("lens-cnt").textContent = cur.claims.toLocaleString();
        document.getElementById("lens-desc").textContent = cur.desc;
      }, animateCamera);
      document.getElementById("globe-telemetry").textContent = `${fmtLatLon(cur.lat, cur.lon)} · ${cur.short} · Drag to rotate`;

      if (globe) {
        if (animateCamera) {
          globe.flyTo(cur.lat, cur.lon, {
            fromCityLat: prev ? prev.lat : undefined,
            fromCityLon: prev ? prev.lon : undefined,
            activeId: cur.id,
            label: lbl,
            closeDist: 1.48,
            toTilt: 1.0,
            color: cur.defect_pct >= 25 ? "#CE5068" : "#068A78"
          });
        } else {
          // Upright opening push-in from West-Southwest (left -> right => left-high, right-low perspective!)
          globe.setViewImmediate(cur.lat - 3, cur.lon - 22, 2.95, cur.id, lbl, 0.0, 248);
          globe.flyTo(cur.lat, cur.lon, {
            duration: 1250,
            liftAmp: 0.0,
            tiltDip: 0.0,
            sideAzimuthDeg: 248,
            activeId: cur.id,
            label: lbl,
            closeDist: 1.48,
            toTilt: 1.0
          });
        }
      }
    } else {
      const fallback = TOUR_STOPS[tourIdx];
      const lbl = `${customRegion.name} · ${customRegion.defect_pct}% defects`;
      swapLensContent(() => {
        document.getElementById("lens-kicker").textContent = `${customRegion.partition === "US" ? "UNITED STATES" : "INTERNATIONAL PROBE"} · ${customRegion.source.toUpperCase()}`;
        document.getElementById("lens-city").textContent = `${customRegion.name}, ${customRegion.country}`;
        document.getElementById("lens-gsd").textContent = customRegion.gsd;
        document.getElementById("lens-def").textContent = `${customRegion.defect_pct}%`;
        document.getElementById("lens-unv").textContent = `${customRegion.unverif_pct}%`;
        document.getElementById("lens-cnt").textContent = customRegion.claims.toLocaleString();
        document.getElementById("lens-desc").textContent = `${customRegion.claims.toLocaleString()} audited claims across ${customRegion.scenes} non-overlapping scenes (${customRegion.source}, ${customRegion.license}). Click any featured city below for matched OSM ↔ EO imagery.`;
        if (customRegion.image) {
          document.getElementById("lens-img-eo").src = customRegion.image;
          document.getElementById("lens-img-osm").src = fallback.osm;
        }
      }, animateCamera);
      document.getElementById("globe-telemetry").textContent = `${fmtLatLon(customRegion.lat, customRegion.lon)} · ${customRegion.name} · Drag to rotate`;
      if (globe) {
        globe.flyTo(customRegion.lat, customRegion.lon, {
          fromCityLat: cur.lat,
          fromCityLon: cur.lon,
          activeId: customRegion.id,
          label: lbl,
          closeDist: 1.48,
          toTilt: 1.0
        });
      }
    }

    document.querySelectorAll(".rail-btn").forEach((btn, i) => {
      btn.classList.toggle("active", !customRegion && i === tourIdx);
      const fill = btn.querySelector(".rail-fill");
      if (fill && (customRegion || i !== tourIdx)) fill.style.width = "0%";
    });
  }

  function initHeroTour() {
    // Preload AND pre-decode all 12 regional OSM + EO tiles so switching Basel -> Dallas never stalls a frame!
    TOUR_STOPS.forEach((s) => {
      const im1 = new Image(); im1.src = s.osm; if (im1.decode) im1.decode().catch(() => {});
      const im2 = new Image(); im2.src = s.eo;  if (im2.decode) im2.decode().catch(() => {});
    });

    if (window.OpenMapTrustGlobe3D && window.OPENMAPTRUST_GLOBE_TEX) {
      globe = window.OpenMapTrustGlobe3D.create({
        container: document.getElementById("globe-stage"),
        glCanvas: document.getElementById("globe-gl"),
        hudCanvas: document.getElementById("globe-hud"),
        textureDataUrl: window.OPENMAPTRUST_GLOBE_TEX,
        onUserInteract: () => {
          hmPlaying = false;
          updatePlayBtns();
        },
        onPinClick: (rid) => {
          const tIdx = TOUR_STOPS.findIndex((s) => s.id === rid);
          hmPlaying = false;
          updatePlayBtns();
          if (tIdx >= 0) {
            prevTourIdx = tourIdx;
            tourIdx = tIdx;
            tourElapsed = 0;
            focusHeroStop(null, true);
          } else {
            focusHeroStop(regionById(rid), true);
          }
        }
      });
    }

    document.getElementById("g-zoom-in").addEventListener("click", () => { if (globe) globe.zoomBy(-0.28); });
    document.getElementById("g-zoom-out").addEventListener("click", () => { if (globe) globe.zoomBy(0.28); });
    document.getElementById("g-orbit").addEventListener("click", () => { if (globe) globe.resetOrbit(); });

    const rail = document.getElementById("tour-rail");
    rail.innerHTML = TOUR_STOPS.map((s, i) => `
      <button class="rail-btn ${i === 0 ? "active" : ""}" data-i="${i}">
        <span class="rail-bar"><span class="rail-fill"></span></span>
        <span class="rail-city">${s.short}</span>
        <span class="rail-sub">${s.defect_pct}% defects · ${s.gsd.split(" ")[0]} m</span>
      </button>
    `).join("");

    rail.addEventListener("click", (e) => {
      const b = e.target.closest(".rail-btn");
      if (!b) return;
      prevTourIdx = tourIdx;
      tourIdx = Number(b.dataset.i);
      tourElapsed = 0;
      hmPlaying = false;
      updatePlayBtns();
      focusHeroStop(null, true);
    });

    document.getElementById("hm-switch").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      hmMode = b.dataset.mode;
      document.querySelectorAll("#hm-switch button").forEach((x) => x.classList.toggle("active", x === b));
      syncGlobePins();
    });

    document.getElementById("hm-play").addEventListener("click", () => {
      hmPlaying = !hmPlaying;
      lensSweepPlaying = hmPlaying;
      updatePlayBtns();
    });

    // Draggable mini OSM<->EO curtain inside Hero Lens
    const curt = document.getElementById("lens-curtain");
    let drag = false;
    const setX = (cx) => {
      const r = curt.getBoundingClientRect();
      applyLensCurtain(((cx - r.left) / r.width) * 100);
    };
    curt.addEventListener("pointerdown", (e) => {
      drag = true;
      lensSweepPlaying = false;
      curt.setPointerCapture(e.pointerId);
      setX(e.clientX);
    });
    curt.addEventListener("pointermove", (e) => { if (drag) setX(e.clientX); });
    curt.addEventListener("pointerup", () => { drag = false; });

    // Pause tour gracefully only while mouse hovers inside the right-hand lens
    const lens = document.getElementById("geo-lens");
    lens.addEventListener("mouseenter", () => { lens.dataset.hover = "1"; });
    lens.addEventListener("mouseleave", () => { lens.dataset.hover = "0"; });

    focusHeroStop(null, false);
    applyLensCurtain(50);
  }

  // =========================================================================
  // 2. SECTION 01: RAW 2026 BERLIN ORTHOPHOTO + LIVE PROGRAMMATIC SVG OSM VECTORS
  // =========================================================================
  let berlinPlaying = !REDUCED;
  let berlinPhase = -0.62;
  let berlinPct = 32;

  function applyBerlinCurtain(pct) {
    berlinPct = Math.max(4, Math.min(96, pct));
    document.getElementById("berlin-over").style.clipPath = `inset(0 0 0 ${berlinPct.toFixed(2)}%)`;
    document.getElementById("berlin-handle").style.left = `${berlinPct.toFixed(2)}%`;
    document.getElementById("berlin-stage").setAttribute("aria-valuenow", String(Math.round(berlinPct)));
  }

  function initBerlinStage() {
    const svg = document.getElementById("berlin-svg");
    if (BERLIN && svg) {
      svg.setAttribute("viewBox", `0 0 ${BERLIN.width} ${BERLIN.height}`);
      let out = "";

      // Real OSM roads first (underneath footprints)
      (BERLIN.roads || []).forEach((rd) => {
        const sw = rd.major ? 3.2 : 1.7;
        const op = rd.major ? 0.72 : 0.45;
        out += `<path d="${rd.d}" fill="none" stroke="rgba(255,255,255,${op})" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round"/>`;
      });

      // All real surrounding OSM building polygons
      const tId = BERLIN.target ? BERLIN.target.id : -1;
      (BERLIN.buildings || []).forEach((b) => {
        if (b.id === tId) return;
        out += `<path d="${b.d}" fill="rgba(16, 178, 150, 0.25)" stroke="#6DF5DE" stroke-width="1.45" fill-rule="evenodd"/>`;
      });

      // Featured central target building claim + exact physical 12 m Euclidean ring
      if (BERLIN.target) {
        const t = BERLIN.target;
        out += `<path d="${t.ring_12m_d}" fill="rgba(245, 201, 95, 0.10)" stroke="#F5C95F" stroke-width="2.4" stroke-dasharray="8,5"/>`;
        out += `<path d="${t.d}" fill="rgba(235, 78, 76, 0.38)" stroke="#FFD6D6" stroke-width="2.6" fill-rule="evenodd"/>`;
        const tagText = `OSM way #${t.id} · ${t.area_m2} m² + 12 m ring`;
        const tw = tagText.length * 6.9 + 20;
        const tx = Math.max(16, Math.min(BERLIN.width - tw - 16, t.cx - tw / 2));
        const ty = Math.max(24, t.cy - 68);
        out += `
          <g>
            <rect x="${tx.toFixed(1)}" y="${ty.toFixed(1)}" width="${tw.toFixed(1)}" height="26" rx="13" fill="rgba(17,24,28,0.88)" stroke="rgba(255,214,214,0.6)" stroke-width="1.2"/>
            <text x="${(tx + tw / 2).toFixed(1)}" y="${(ty + 17).toFixed(1)}" text-anchor="middle" fill="#FFFFFF" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600">${tagText}</text>
          </g>
        `;
        document.getElementById("berlin-cap-text").innerHTML =
          `<strong>Raw official 2026 orthophoto co-registered with ${BERLIN.buildings.length} live OpenStreetMap building polygons &amp; ${BERLIN.roads.length} road centerlines (Berlin-Mitte).</strong> Programmatic SVG footprints (emerald), roads (white), and audited claim <em>OSM way #${t.id}</em> (${t.area_m2} m², coral) with its exact physical 12 m exterior ring (dashed amber).`;
      }
      svg.innerHTML = out;
    }

    const stage = document.getElementById("berlin-stage");
    let drag = false;
    const setX = (cx) => {
      const r = stage.getBoundingClientRect();
      applyBerlinCurtain(((cx - r.left) / r.width) * 100);
    };
    stage.addEventListener("pointerdown", (e) => {
      drag = true;
      berlinPlaying = false;
      updatePlayBtns();
      stage.setPointerCapture(e.pointerId);
      setX(e.clientX);
    });
    stage.addEventListener("pointermove", (e) => { if (drag) setX(e.clientX); });
    stage.addEventListener("pointerup", () => { drag = false; });
    stage.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") { berlinPlaying = false; updatePlayBtns(); applyBerlinCurtain(berlinPct - 5); }
      if (e.key === "ArrowRight") { berlinPlaying = false; updatePlayBtns(); applyBerlinCurtain(berlinPct + 5); }
    });
    document.getElementById("berlin-play").addEventListener("click", () => {
      berlinPlaying = !berlinPlaying;
      updatePlayBtns();
    });
    applyBerlinCurtain(32);
  }

  // =========================================================================
  // 3. PUBLICATION PLATE SWITCHERS & LIGHTBOX
  // =========================================================================
  const PLATE_INFO = {
    fig3: {
      src: "assets/figures/fig3_protocol_outcomes.png",
      title: "Fig. 3 — Observational Verification Protocol and Physical Audit Outcomes",
      cap: "<strong>Fig. 3 · Observational verification protocol and physical audit outcomes (N = 49,786).</strong> Co-registered target footprints and 12 m exterior rings map into four queue-specific verdict distributions, highlighting both high omission false-alarm rates (57.5% extractor spillover/clutter) and the 21.1% share (10,496 claims) of visually unverifiable claims driven by blur, low resolution, tile clipping, canopy, and deep shadow."
    },
    fig4: {
      src: "assets/figures/fig4_global_corpus.png",
      title: "Fig. 4 — Nine-Country Evaluation Corpus, Scale Span, and Split Allocation",
      cap: "<strong>Fig. 4 · Nine-country evaluation corpus and filtering funnel.</strong> 50,000 reviewed tasks across five U.S. NAIP regions (1.25 m) and 14 international study regions across eight countries (0.50 m national aerial down to 0.10–0.15 m community UAV mosaics), partitioned into strictly scene-disjoint train (29,879), validation (5,003), U.S. test (5,011), and zero-shot international probe (9,893) splits."
    },
    fig5: {
      src: "assets/figures/fig5_pareto_radar.png",
      title: "Fig. 5 — Cross-Domain Pareto Frontier and Six-Axis Diagnostic Capabilities",
      cap: "<strong>Fig. 5 · Cross-domain reversal and six-axis capability trade-offs.</strong> Four distinct architectures—<em>SatlasPretrain</em> (G4), <em>SAM 3</em> (G4), <em>DINOv3-SAT</em> (G2), and <em>DINOv3-Web</em> (G3)—span the Pareto frontier between U.S. 1.25 m matched aerial auditing and zero-shot 8-country transfer. Right: six diagnostic axes reveal sharp specialization across small roofs, rigid offsets, transfer, canopy abstention, error AUROC, and calibration."
    },
    fig2: {
      src: "assets/figures/fig2_model_lineage.png",
      title: "Fig. 2 — Five Foundation-Model Pretraining Paradigms Evaluated Under One Frozen Probe",
      cap: "<strong>Fig. 2 · Five foundation-model pretraining paradigms (G1–G5).</strong> Lineage and inductive biases separating masked EO reconstruction (G1), sub-meter orbital self-distillation (G2), open-world multi-scale SSL (G3), dense vector/mask supervision (G4), and vision–language contrastive alignment (G5)."
    }
  };

  function wirePlateSwitcher(tabsId, imgId, zoomId, capId) {
    document.getElementById(tabsId).addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      const info = PLATE_INFO[b.dataset.plate];
      if (!info) return;
      document.querySelectorAll(`#${tabsId} button`).forEach((x) => x.classList.toggle("active", x === b));
      document.getElementById(imgId).src = info.src;
      const z = document.getElementById(zoomId);
      z.dataset.zoom = info.src;
      z.dataset.title = info.title;
      document.getElementById(capId).innerHTML = info.cap;
    });
  }

  function initPlatesAndLightbox() {
    wirePlateSwitcher("proto-tabs", "proto-img", "proto-zoom", "proto-cap");
    wirePlateSwitcher("find-tabs", "find-img", "find-zoom", "find-cap");

    const lb = document.getElementById("lightbox");
    const lbImg = document.getElementById("lb-img");
    const lbTitle = document.getElementById("lb-title");
    document.querySelectorAll("[data-zoom]").forEach((btn) => {
      btn.addEventListener("click", () => {
        lbImg.src = btn.dataset.zoom;
        lbTitle.textContent = btn.dataset.title || "Figure";
        lb.classList.add("open");
      });
    });
    const close = () => lb.classList.remove("open");
    document.getElementById("lb-close").addEventListener("click", close);
    lb.addEventListener("click", (e) => { if (e.target === lb) close(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  }

  // =========================================================================
  // 4. AUTO-ANIMATED MULTI-ROLE VISUAL LEADERBOARD (MODELS GLIDE & RE-RANK!)
  // =========================================================================
  const CORE_MODELS = LB.models.filter((m) => !m.historical);
  const VB_ORDER = ["reversal", "uav", "ece", "lift", "auroc"];
  const VB_MS = 2000;
  let vbIdx = 0;
  let vbElapsed = 0;
  let vbPlaying = !REDUCED;
  const vbRowEls = new Map();

  const VB_CONFIG = {
    reversal: {
      insight: "Cross-domain reversal: SatlasPretrain wins U.S. 1.25 m (○ 0.4977) yet drops −0.118 zero-shot; DINOv3-Web stays #1 across 8 countries (● 0.4638, −0.011).",
      min: 0.30, max: 0.52,
      ticks: [0.32, 0.36, 0.40, 0.44, 0.48],
      tickFmt: (v) => v.toFixed(2),
      rightHeader: "8-Ctry F1 (Δ vs U.S.)",
      sortFn: (a, b) => b.probe_f1 - a.probe_f1
    },
    uav: {
      insight: "0.10 m community UAV scaling: multi-distance open-world SSL (DINOv2 0.3495, DINOv3-Web 0.3321) outperforms orbital and map-supervised encoders.",
      min: 0.20, max: 0.38,
      ticks: [0.20, 0.24, 0.28, 0.32, 0.36],
      tickFmt: (v) => v.toFixed(2),
      rightHeader: "0.10 m UAV F1",
      sortFn: (a, b) => b.uav_010_f1 - a.uav_010_f1
    },
    ece: {
      insight: "Zero-shot calibration reliability (lower ECE = better): vision–language alignment leads across continents (RemoteCLIP 0.0504, SigLIP 2 0.0581).",
      min: 0.80, max: 0.97,
      ticks: [0.82, 0.86, 0.90, 0.94],
      tickFmt: (v) => `ECE ${(1 - v).toFixed(2)}`,
      rightHeader: "Probe ECE ↓",
      sortFn: (a, b) => a.probe_ece_cal - b.probe_ece_cal
    },
    lift: {
      insight: "Operational defect capture at 10% review budget: DINOv3-SAT (2.93×) and SigLIP 2 (2.89×) more than double raw extractor heuristics (1.43× dashed line).",
      min: 1.0, max: 3.15,
      ticks: [1.0, 1.5, 2.0, 2.5, 3.0],
      tickFmt: (v) => `${v.toFixed(1)}×`,
      refVal: 1.43,
      rightHeader: "Lift@10% (Rec@10%)",
      sortFn: (a, b) => b.lift10_probe - a.lift10_probe
    },
    auroc: {
      insight: "Intrinsic self-error detection via predictive entropy: DINOv3-Web (0.6739 AUROC) best signals when a frozen model is likely to err without extra supervision.",
      min: 0.50, max: 0.71,
      ticks: [0.52, 0.56, 0.60, 0.64, 0.68],
      tickFmt: (v) => v.toFixed(2),
      rightHeader: "Error AUROC",
      sortFn: (a, b) => b.err_auroc_probe - a.err_auroc_probe
    }
  };

  function updateVisualLeaderboard() {
    const key = VB_ORDER[vbIdx];
    const cfg = VB_CONFIG[key];
    document.getElementById("vb-insight").textContent = cfg.insight;

    // Tabs active state
    document.querySelectorAll(".vb-tab").forEach((t, i) => {
      t.classList.toggle("active", i === vbIdx);
      const p = t.querySelector(".vb-prog");
      if (p && i !== vbIdx) p.style.width = "0%";
    });

    // Axis header
    const pctOf = (v) => Math.max(0, Math.min(100, ((v - cfg.min) / (cfg.max - cfg.min)) * 100));
    const ticksHtml = cfg.ticks.map((tk) => `<span class="vb-tick" style="left:${pctOf(tk).toFixed(1)}%">${cfg.tickFmt(tk)}</span>`).join("");
    const legendExtra = key === "reversal" ? "○ U.S. 1.25 m → ● 8-Country" : "";
    document.getElementById("vb-axis-row").innerHTML = `
      <span>#</span>
      <span>Model ${legendExtra ? `<span style="color:var(--accent);font-weight:600;margin-left:4px;"></span>` : ""}</span>
      <div class="vb-axis-scale">${ticksHtml}</div>
      <span style="text-align:right;">${cfg.rightHeader}</span>
    `;

    // Sort models and glide each row smoothly into its new vertical slot
    const sorted = [...CORE_MODELS].sort(cfg.sortFn);
    sorted.forEach((m, rank) => {
      const row = vbRowEls.get(m.id);
      row.style.transform = `translateY(${rank * 38}px)`;
      row.classList.toggle("top1", rank === 0);
      row.querySelector(".vb-rank").textContent = String(rank + 1);

      const barArea = row.querySelector(".vb-bar-area");
      const valEl = row.querySelector(".vb-val");
      const col = FAM_COL[m.paradigm];
      const gridHtml = cfg.ticks.map((tk) => `<span class="vb-gridline" style="left:${pctOf(tk).toFixed(1)}%"></span>`).join("");

      if (key === "reversal") {
        const pUs = pctOf(m.us_f1);
        const pPr = pctOf(m.probe_f1);
        const left = Math.min(pUs, pPr);
        const width = Math.abs(pUs - pPr);
        const dCls = m.transfer_delta >= -0.025 ? "good" : (m.transfer_delta <= -0.085 ? "bad" : "mid");
        const spanCol = m.transfer_delta >= -0.025 ? "#12856E" : (m.transfer_delta <= -0.085 ? "#CF4947" : "#7D8E96");
        barArea.innerHTML = `
          <div class="vb-db-track">
            ${gridHtml}
            <div class="vb-db-rail"></div>
            <div class="vb-db-span" style="left:${left.toFixed(1)}%;width:${width.toFixed(1)}%;background:${spanCol};"></div>
            <div class="vb-dot-us" style="left:${pUs.toFixed(1)}%;" title="U.S. 1.25 m Macro-F1: ${m.us_f1.toFixed(4)}"></div>
            <div class="vb-dot-probe" style="left:${pPr.toFixed(1)}%;background:${col};" title="8-Country Zero-Shot F1: ${m.probe_f1.toFixed(4)}"></div>
          </div>
        `;
        valEl.innerHTML = `${m.probe_f1.toFixed(4)}<span class="vb-delta ${dCls}">${m.transfer_delta.toFixed(3)}</span>`;
      } else {
        let v = 0, label = "";
        if (key === "uav") { v = m.uav_010_f1; label = `${v.toFixed(4)}`; }
        else if (key === "ece") { v = 1 - m.probe_ece_cal; label = `${m.probe_ece_cal.toFixed(4)}`; }
        else if (key === "lift") { v = m.lift10_probe; label = `${v.toFixed(2)}× <span style="color:var(--ink-3);font-weight:500;">(${m.rec10_probe.toFixed(1)}%)</span>`; }
        else if (key === "auroc") { v = m.err_auroc_probe; label = `${v.toFixed(4)}`; }

        const wPct = pctOf(v);
        const refHtml = cfg.refVal ? `<span class="vb-refline" style="left:${pctOf(cfg.refVal).toFixed(1)}%;" title="Raw extractor heuristic: 1.43×"></span>` : "";
        barArea.innerHTML = `
          ${gridHtml}
          ${refHtml}
          <div class="vb-bar-bg">
            <div class="vb-bar-fill" style="width:${wPct.toFixed(1)}%;background:${col};"></div>
          </div>
        `;
        valEl.innerHTML = label;
      }
    });
  }

  function initVisualLeaderboard() {
    const tracks = document.getElementById("vb-tracks");
    tracks.innerHTML = "";
    CORE_MODELS.forEach((m, i) => {
      const row = document.createElement("div");
      row.className = "vb-row";
      row.style.transform = `translateY(${i * 38}px)`;
      row.innerHTML = `
        <span class="vb-rank">${i + 1}</span>
        <span class="vb-name">
          <span class="vb-g" style="background:${FAM_COL[m.paradigm]}">${m.paradigm}</span>
          <span>${m.name}${m.pareto ? ' <span style="color:var(--accent);" title="Pareto-optimal">★</span>' : ""}</span>
        </span>
        <div class="vb-bar-area"></div>
        <span class="vb-val"></span>
      `;
      tracks.appendChild(row);
      vbRowEls.set(m.id, row);
    });

    document.getElementById("vb-tabs").addEventListener("click", (e) => {
      const b = e.target.closest(".vb-tab");
      if (!b) return;
      vbIdx = VB_ORDER.indexOf(b.dataset.metric);
      vbElapsed = 0;
      // Keep auto-switching alive once the mouse leaves #vboard (hovering holds it still!)
      updateVisualLeaderboard();
    });

    document.getElementById("vb-play").addEventListener("click", () => {
      vbPlaying = !vbPlaying;
      updatePlayBtns();
    });

    const board = document.getElementById("vboard");
    board.addEventListener("mouseenter", () => { board.dataset.hover = "1"; });
    board.addEventListener("mouseleave", () => { board.dataset.hover = "0"; });

    updateVisualLeaderboard();
  }

  // Secondary Collapsible 10-Column Numeric Table
  let sortCol = "probe_f1";
  let sortAsc = false;
  let gFilter = "ALL";
  let showHist = true;

  function renderTable() {
    let rows = LB.models.filter((m) => showHist || !m.historical);
    if (gFilter !== "ALL") rows = rows.filter((m) => m.paradigm === gFilter);
    rows.sort((a, b) => {
      const va = a[sortCol], vb = b[sortCol];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (typeof va === "string") return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      return sortAsc ? va - vb : vb - va;
    });

    const f = (v, d = 4) => (v == null ? "—" : Number(v).toFixed(d));
    document.getElementById("lb-tbody").innerHTML = rows.map((m) => `
      <tr>
        <td><strong>${m.name}</strong>${m.pareto ? ' <span style="color:var(--accent);" title="Pareto-optimal">★</span>' : ""}</td>
        <td><span style="font-family:var(--font-mono);font-size:0.72rem;font-weight:650;color:${FAM_COL[m.paradigm]};">${m.paradigm}</span></td>
        <td style="font-family:var(--font-mono);font-size:0.77rem;color:var(--ink-2);">${m.backbone} /${m.stride}</td>
        <td class="num">${f(m.us_f1)}<span class="sd">±${f(m.us_sd, 3)}</span></td>
        <td class="num"><strong>${f(m.probe_f1)}</strong><span class="sd">±${f(m.probe_sd, 3)}</span></td>
        <td class="num">${f(m.uav_010_f1)}</td>
        <td class="num">${f(m.probe_ece_cal)}</td>
        <td class="num">${f(m.mech7_probe_f1)}</td>
        <td class="num">${f(m.err_auroc_probe)}</td>
        <td class="num">${m.lift10_probe != null ? m.lift10_probe.toFixed(2) + "×" : "—"}</td>
      </tr>
    `).join("");
  }

  function initTable() {
    document.querySelectorAll("#lb-table th").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.dataset.col;
        if (sortCol === col) sortAsc = !sortAsc;
        else { sortCol = col; sortAsc = col === "probe_ece_cal" || col === "stride" || col === "name"; }
        renderTable();
      });
    });
    document.getElementById("g-filters").addEventListener("click", (e) => {
      const b = e.target.closest(".f-pill");
      if (!b) return;
      gFilter = b.dataset.g;
      document.querySelectorAll("#g-filters .f-pill").forEach((x) => x.classList.toggle("active", x === b));
      renderTable();
    });
    document.getElementById("tog-hist").addEventListener("change", (e) => {
      showHist = e.target.checked;
      renderTable();
    });
    renderTable();
  }

  // =========================================================================
  // 5. SINGLE-SCREEN COMMERCIAL MAP VERIFICATION DEMO (HOVER-FOLLOW + CLICK-LOCK)
  // =========================================================================
  const DEMO = window.OPENMAPTRUST_DEMO;
  const FAM_LABEL = {
    OSM_EXISTING: "Building",
    MODEL_WITHOUT_OSM: "Omission",
    ROAD_SEGMENT: "Road",
    ROAD_INTERSECTION: "Junction"
  };

  let dsSceneIdx = 0;
  let dsModelId = "dinov3_web";
  let dsClaimIdx = 0;
  let dsLocked = false;
  let dsLayerMode = "map"; // 'map' | 'hybrid'
  let dsShowOverlay = true;
  const DS_MODEL_MS = 2000;
  let dsModelElapsed = 0;
  let dsAutoPlaying = !REDUCED;
  let mapVB = { x: 0, y: 0, w: 1000, h: 1000 };
  // Smooth 60-FPS gliding satellite camera viewBox on the right panel!
  let eoCurVB = [0, 0, 300, 300];
  let eoTgtVB = [0, 0, 300, 300];
  let eoHasInit = false;
  const dsElMap = new Map();

  function dsVerdictLabel(family, idx4) {
    return (family === "MODEL_WITHOUT_OSM" ? CLASS_OMIT : CLASS_STD)[idx4] || "Supported";
  }

  function dsApplyMapVB() {
    mapVB.w = Math.max(240, Math.min(1000, mapVB.w));
    mapVB.h = mapVB.w;
    mapVB.x = Math.max(0, Math.min(1000 - mapVB.w, mapVB.x));
    mapVB.y = Math.max(0, Math.min(1000 - mapVB.h, mapVB.y));
    document.getElementById("ds-map-svg").setAttribute("viewBox", `${mapVB.x.toFixed(1)} ${mapVB.y.toFixed(1)} ${mapVB.w.toFixed(1)} ${mapVB.h.toFixed(1)}`);
  }

  function dsAnalyzePred(claim, modelId) {
    const p4 = (claim.preds && claim.preds[modelId]) || [0.25, 0.25, 0.25, 0.25];
    const isOmit = claim.family === "MODEL_WITHOUT_OSM";
    let bestK = 0, bestP = -1;
    const validKs = isOmit ? [0, 2, 3] : [0, 1, 2, 3];
    validKs.forEach((k) => {
      if ((p4[k] || 0) > bestP) { bestP = p4[k] || 0; bestK = k; }
    });
    let h = 0;
    validKs.forEach((k) => {
      const pk = Math.max(1e-7, p4[k] || 0);
      h -= pk * Math.log(pk);
    });
    const normH = h / Math.log(validKs.length);
    const agrees = claim.audited ? (bestK === claim.human_idx4) : null;
    return { p4, predIdx4: bestK, conf: bestP, entropy: normH, agrees };
  }

  // Rebuild SVG map objects ONLY when scene, model, layer, or zoom changes (zero DOM rebuild on hover!)
  function dsRenderMap() {
    if (!DEMO) return;
    const sc = DEMO.scenes[dsSceneIdx];
    document.getElementById("ds-map-base").setAttribute("href", sc.map_image || sc.eo_image);
    const underlay = document.getElementById("ds-map-underlay");
    underlay.setAttribute("href", sc.eo_image);
    underlay.setAttribute("opacity", dsLayerMode === "hybrid" ? "1" : "0");
    document.getElementById("ds-eo-img").setAttribute("href", sc.eo_image);

    const claimsG = document.getElementById("ds-claims-layer");
    const scK = mapVB.w / 1000;
    const drawOrder = sc.claims.map((cl, idx) => ({ cl, idx }));
    const ord = { ROAD_SEGMENT: 0, OSM_EXISTING: 1, MODEL_WITHOUT_OSM: 2, ROAD_INTERSECTION: 3 };
    drawOrder.sort((a, b) => (ord[a.cl.family] ?? 1) - (ord[b.cl.family] ?? 1));

    let html = "";
    drawOrder.forEach(({ cl, idx }) => {
      const res = dsAnalyzePred(cl, dsModelId);
      const col = PROB_COL[res.predIdx4];
      const isAnomaly = res.predIdx4 !== 0; // Highlight anomalies crisply; keep Supported airy & clean!
      const isSel = idx === dsClaimIdx;
      const cls = `ds-claim-hit${isSel ? " selected" : ""}`;
      const isOmit = cl.family === "MODEL_WITHOUT_OSM";

      if (cl.kind === "poly") {
        const dash = isOmit ? ' stroke-dasharray="6,4"' : "";
        const fillOp = isSel ? 0.52 : (isAnomaly ? 0.32 : (dsLayerMode === "hybrid" ? 0.12 : 0.07));
        const strokeOp = isSel ? 1.0 : (isAnomaly ? 0.88 : 0.36);
        const sw = (isSel ? 3.2 : (isAnomaly ? 1.55 : 0.75)) * scK;
        html += `<path class="${cls}" data-ci="${idx}" d="${cl.d}" fill="${col}" fill-opacity="${fillOp}" stroke="${isSel ? "#11181C" : col}" stroke-opacity="${strokeOp}" stroke-width="${sw.toFixed(2)}"${dash}/>`;
      } else if (cl.kind === "line") {
        const op = isSel ? 1.0 : (isAnomaly ? 0.92 : 0.32);
        html += `<g class="${cls}" data-ci="${idx}" opacity="${op}">
          <path d="${cl.d}" fill="none" stroke="transparent" stroke-width="${(18 * scK).toFixed(1)}" stroke-linecap="round"/>
          <path d="${cl.d}" fill="none" stroke="${isSel ? "#11181C" : "rgba(255,255,255,0.85)"}" stroke-width="${((isSel ? 6.4 : 4.0) * scK).toFixed(2)}" stroke-linecap="round"/>
          <path d="${cl.d}" fill="none" stroke="${col}" stroke-width="${((isSel ? 3.6 : 2.3) * scK).toFixed(2)}" stroke-linecap="round"/>
        </g>`;
      } else {
        const op = isSel ? 1.0 : (isAnomaly ? 0.95 : 0.45);
        html += `<g class="${cls}" data-ci="${idx}" opacity="${op}">
          <circle cx="${cl.cx}" cy="${cl.cy}" r="${((isSel ? 15 : 10) * scK).toFixed(1)}" fill="${col}" fill-opacity="0.22" stroke="${isSel ? "#11181C" : col}" stroke-width="${((isSel ? 2.4 : 1.5) * scK).toFixed(2)}"/>
          <circle cx="${cl.cx}" cy="${cl.cy}" r="${((isSel ? 5.2 : 3.8) * scK).toFixed(1)}" fill="${col}" stroke="#FFFFFF" stroke-width="${(1.4 * scK).toFixed(2)}"/>
        </g>`;
      }
    });
    claimsG.innerHTML = html;

    dsElMap.clear();
    claimsG.querySelectorAll(".ds-claim-hit").forEach((el) => dsElMap.set(Number(el.dataset.ci), el));
    dsUpdateSelection(true);
  }

  // Helper: compute aspect-matched satellite viewBox so the full 12 m ring never clips vertically
  function dsTargetEoVB(cl) {
    const eoStage = document.getElementById("ds-eo-stage");
    const rect = eoStage ? eoStage.getBoundingClientRect() : null;
    const ar = (rect && rect.height > 40) ? Math.max(0.8, Math.min(2.2, rect.width / rect.height)) : 1.48;
    const [zx, zy, zs] = cl.zoom;
    const cx = zx + zs * 0.5;
    const cy = zy + zs * 0.5;
    let vh = Math.min(1000, zs * 1.06);
    let vw = vh * ar;
    if (vw > 1000) {
      vw = 1000;
      vh = vw / ar;
    }
    const vx = Math.max(0, Math.min(1000 - vw, cx - vw * 0.5));
    const vy = Math.max(0, Math.min(1000 - vh, cy - vh * 0.5));
    return [vx, vy, vw, vh];
  }

  // Ultra-fast O(1) selection update (zero map rebuild -> 60 FPS live hover-follow!)
  function dsUpdateSelection(snapCamera) {
    if (!DEMO) return;
    const sc = DEMO.scenes[dsSceneIdx];
    const cl = sc.claims[dsClaimIdx] || sc.claims[0];
    const res = dsAnalyzePred(cl, dsModelId);

    // 1. Update selected highlight & 12 m contrast ring on map (supports poly, line, and point cleanly!)
    const scK = mapVB.w / 1000;
    dsElMap.forEach((el, idx) => {
      const isSel = idx === dsClaimIdx;
      if (el.classList.contains("selected") !== isSel) {
        el.classList.toggle("selected", isSel);
        const item = sc.claims[idx];
        const r = dsAnalyzePred(item, dsModelId);
        const col = PROB_COL[r.predIdx4];
        const isAnom = r.predIdx4 !== 0;
        if (item.kind === "poly") {
          el.setAttribute("stroke", isSel ? "#11181C" : col);
          el.setAttribute("stroke-opacity", isSel ? "1" : (isAnom ? "0.88" : "0.36"));
          el.setAttribute("stroke-width", ((isSel ? 3.2 : (isAnom ? 1.55 : 0.75)) * scK).toFixed(2));
        } else if (item.kind === "line") {
          el.setAttribute("opacity", isSel ? "1" : (isAnom ? "0.92" : "0.32"));
          const paths = el.querySelectorAll("path");
          if (paths[1]) {
            paths[1].setAttribute("stroke", isSel ? "#11181C" : "rgba(255,255,255,0.85)");
            paths[1].setAttribute("stroke-width", ((isSel ? 6.4 : 4.0) * scK).toFixed(2));
          }
          if (paths[2]) {
            paths[2].setAttribute("stroke-width", ((isSel ? 3.6 : 2.3) * scK).toFixed(2));
          }
        } else {
          el.setAttribute("opacity", isSel ? "1" : (isAnom ? "0.95" : "0.45"));
          const circles = el.querySelectorAll("circle");
          if (circles[0]) {
            circles[0].setAttribute("r", ((isSel ? 15 : 10) * scK).toFixed(1));
            circles[0].setAttribute("stroke", isSel ? "#11181C" : col);
            circles[0].setAttribute("stroke-width", ((isSel ? 2.4 : 1.5) * scK).toFixed(2));
          }
          if (circles[1]) {
            circles[1].setAttribute("r", ((isSel ? 5.2 : 3.8) * scK).toFixed(1));
          }
        }
      }
    });

    document.getElementById("ds-active-ring").innerHTML = cl.ring_d
      ? `<path d="${cl.ring_d}" fill="rgba(217,138,27,0.12)" stroke="#D98A1B" stroke-width="${(2.2 * scK).toFixed(2)}" stroke-dasharray="${(7 * scK).toFixed(1)},${(5 * scK).toFixed(1)}"/>`
      : "";

    const lockPill = document.getElementById("ds-lock-pill");
    lockPill.classList.toggle("locked", dsLocked);
    lockPill.textContent = dsLocked ? `Pinned #${cl.num} · Click map to release` : "Hover to inspect · Click to pin";

    // 2. Smoothly glide right-hand satellite camera viewBox onto clicked/hovered element!
    eoTgtVB = dsTargetEoVB(cl);
    if (snapCamera || !eoHasInit) {
      eoCurVB = eoTgtVB.slice();
      eoHasInit = true;
      document.getElementById("ds-eo-svg").setAttribute("viewBox", eoCurVB.map((v) => v.toFixed(1)).join(" "));
    }

    const kScale = cl.zoom[2] / 1000;
    const eoOv = document.getElementById("ds-eo-overlay");
    if (dsShowOverlay) {
      const col = PROB_COL[res.predIdx4];
      let ov = "";
      if (cl.ring_d) {
        ov += `<path d="${cl.ring_d}" fill="none" stroke="#F4C75B" stroke-width="${(3.0 * kScale).toFixed(2)}" stroke-dasharray="${(9 * kScale).toFixed(1)},${(6 * kScale).toFixed(1)}"/>`;
      }
      if (cl.kind === "poly") {
        const dash = cl.family === "MODEL_WITHOUT_OSM" ? ` stroke-dasharray="${(8 * kScale).toFixed(1)},${(5 * kScale).toFixed(1)}"` : "";
        ov += `<path d="${cl.d}" fill="${col}" fill-opacity="0.26" stroke="#FFFFFF" stroke-width="${(3.8 * kScale).toFixed(2)}"${dash}/>`;
        ov += `<path d="${cl.d}" fill="none" stroke="${col}" stroke-width="${(2.1 * kScale).toFixed(2)}"${dash}/>`;
      } else if (cl.kind === "line") {
        ov += `<path d="${cl.d}" fill="none" stroke="#FFFFFF" stroke-width="${(7.0 * kScale).toFixed(2)}" stroke-linecap="round"/>`;
        ov += `<path d="${cl.d}" fill="none" stroke="${col}" stroke-width="${(3.8 * kScale).toFixed(2)}" stroke-linecap="round"/>`;
      } else {
        ov += `<circle cx="${cl.cx}" cy="${cl.cy}" r="${(16 * kScale).toFixed(1)}" fill="${col}" fill-opacity="0.28" stroke="#FFFFFF" stroke-width="${(2.8 * kScale).toFixed(2)}"/>`;
        ov += `<circle cx="${cl.cx}" cy="${cl.cy}" r="${(5.6 * kScale).toFixed(1)}" fill="#FFFFFF"/>`;
      }
      eoOv.innerHTML = ov;
    } else {
      eoOv.innerHTML = "";
    }

    document.getElementById("ds-claim-title").textContent = `#${cl.num} · ${FAM_LABEL[cl.family]} · ${sc.gsd_m.toFixed(2)} m`;

    // 3. Compact verdict, confidence, entropy & optional human badge
    const badge = document.getElementById("ds-pred-badge");
    badge.textContent = dsVerdictLabel(cl.family, res.predIdx4);
    badge.style.color = PROB_COL[res.predIdx4];
    document.getElementById("ds-pred-conf").textContent = `${(res.conf * 100).toFixed(1)}%`;
    document.getElementById("ds-pred-ent").textContent = `H ${res.entropy.toFixed(2)}`;

    const hPill = document.getElementById("ds-human-pill");
    if (cl.audited) {
      hPill.style.display = "inline-block";
      hPill.className = `ds-rd-human ${res.agrees ? "agree" : "disagree"}`;
      hPill.textContent = res.agrees
        ? "✓ Matches Human"
        : `✕ Human: ${dsVerdictLabel(cl.family, cl.human_idx4)}`;
    } else {
      hPill.style.display = "none";
    }

    // 4. Clean 4-class calibrated probability bars (reuse rows when family stays same for smooth width glide!)
    const isOmit = cl.family === "MODEL_WITHOUT_OSM";
    const labels = isOmit ? CLASS_OMIT : CLASS_STD;
    const validKs = isOmit ? [0, 2, 3] : [0, 1, 2, 3];
    const probsEl = document.getElementById("ds-probs");

    if (probsEl.dataset.mode !== (isOmit ? "omit" : "std")) {
      probsEl.dataset.mode = isOmit ? "omit" : "std";
      probsEl.innerHTML = validKs.map((k) => `
        <div class="ds-brow" data-k="${k}">
          <span class="ds-blbl"></span>
          <div class="ds-btrack"><div class="ds-bfill" style="width:0%;background:${PROB_COL[k]};"></div></div>
          <span class="ds-bpct" style="font-family:var(--font-mono);text-align:right;"></span>
        </div>
      `).join("");
    }

    validKs.forEach((k) => {
      const row = probsEl.querySelector(`.ds-brow[data-k="${k}"]`);
      if (!row) return;
      const p = res.p4[k] || 0;
      const isPred = k === res.predIdx4;
      const isGT = cl.audited && k === cl.human_idx4;
      const lblEl = row.querySelector(".ds-blbl");
      lblEl.textContent = labels[k] + (isGT ? " ★" : "");
      lblEl.style.fontWeight = (isPred || isGT) ? "680" : "500";
      lblEl.style.color = (isPred || isGT) ? "#11181C" : "#52626A";
      row.querySelector(".ds-bfill").style.width = `${(p * 100).toFixed(1)}%`;
      const pctEl = row.querySelector(".ds-bpct");
      pctEl.textContent = `${(p * 100).toFixed(1)}%`;
      pctEl.style.fontWeight = isPred ? "700" : "500";
      pctEl.style.color = isPred ? "#11181C" : "#52626A";
    });
  }

  function dsSyncModelPills() {
    document.querySelectorAll("#ds-models .ds-mbtn").forEach((b) => {
      const act = b.dataset.mid === dsModelId;
      b.classList.toggle("active", act);
      const pr = b.querySelector(".mprog");
      if (pr && !act) pr.style.width = "0%";
    });
  }

  function initDemoStudio() {
    if (!DEMO) return;

    // 1. Single-row City Pills
    const scenesEl = document.getElementById("ds-scenes");
    scenesEl.innerHTML = DEMO.scenes.map((sc, i) => `
      <button class="ds-scene-btn${i === 0 ? " active" : ""}" data-si="${i}">${sc.title.split(",")[0]}</button>
    `).join("");
    scenesEl.addEventListener("click", (e) => {
      const b = e.target.closest(".ds-scene-btn");
      if (!b) return;
      dsSceneIdx = Number(b.dataset.si);
      dsClaimIdx = DEMO.scenes[dsSceneIdx].default_claim_idx || 0;
      dsLocked = false;
      mapVB = { x: 0, y: 0, w: 1000, h: 1000 };
      dsApplyMapVB();
      scenesEl.querySelectorAll(".ds-scene-btn").forEach((x, i) => x.classList.toggle("active", i === dsSceneIdx));
      dsRenderMap();
    });

    // 2. Single-row 5 Model Pills (with live 2s auto-cycle progress hairline)
    const modelsEl = document.getElementById("ds-models");
    modelsEl.innerHTML = DEMO.models.map((m) => {
      const shortN = m.name.replace("SatlasPretrain", "Satlas").replace("Clay v1.5", "Clay");
      return `<button class="ds-mbtn${m.id === dsModelId ? " active" : ""}" data-mid="${m.id}">
        <span class="mdot" style="background:${FAM_COL[m.paradigm]};"></span>
        <span>${shortN}</span>
        <span class="mprog"></span>
      </button>`;
    }).join("");
    modelsEl.addEventListener("click", (e) => {
      const b = e.target.closest(".ds-mbtn");
      if (!b) return;
      dsModelId = b.dataset.mid;
      dsModelElapsed = 0;
      dsSyncModelPills();
      dsRenderMap();
    });

    // 3. Hover-to-Inspect + Click-to-Pin + Scroll-Zoom + Drag-Pan on Commercial Map
    const mapStage = document.getElementById("ds-map-stage");
    const claimsLayer = document.getElementById("ds-claims-layer");

    let mapDrag = false, mapMoved = false, mapStartX = 0, mapStartY = 0, startVBX = 0, startVBY = 0;

    mapStage.addEventListener("pointerdown", (e) => {
      if (e.target.closest(".ds-float-br")) return;
      if (mapVB.w >= 999) return;
      mapDrag = true; mapMoved = false;
      mapStartX = e.clientX; mapStartY = e.clientY;
      startVBX = mapVB.x; startVBY = mapVB.y;
    });
    window.addEventListener("pointermove", (e) => {
      if (!mapDrag) return;
      const dx = e.clientX - mapStartX, dy = e.clientY - mapStartY;
      if (Math.hypot(dx, dy) > 4) mapMoved = true;
      if (!mapMoved) return;
      const rect = mapStage.getBoundingClientRect();
      mapVB.x = startVBX - (dx / rect.width) * mapVB.w;
      mapVB.y = startVBY - (dy / rect.height) * mapVB.h;
      dsApplyMapVB();
    });
    window.addEventListener("pointerup", () => { mapDrag = false; });

    mapStage.addEventListener("wheel", (e) => {
      e.preventDefault();
      const rect = mapStage.getBoundingClientRect();
      const rx = (e.clientX - rect.left) / rect.width;
      const ry = (e.clientY - rect.top) / rect.height;
      const mx = mapVB.x + rx * mapVB.w;
      const my = mapVB.y + ry * mapVB.h;
      const factor = e.deltaY > 0 ? 1.18 : 0.84;
      mapVB.w = Math.max(240, Math.min(1000, mapVB.w * factor));
      mapVB.h = mapVB.w;
      mapVB.x = mx - rx * mapVB.w;
      mapVB.y = my - ry * mapVB.h;
      dsApplyMapVB();
      dsRenderMap();
    }, { passive: false });

    // Real-time hover follow! (Active whenever NOT locked)
    claimsLayer.addEventListener("pointerover", (e) => {
      if (dsLocked || mapDrag) return;
      const hit = e.target.closest(".ds-claim-hit");
      if (!hit) return;
      const idx = Number(hit.dataset.ci);
      if (idx !== dsClaimIdx) {
        dsClaimIdx = idx;
        dsUpdateSelection(false);
      }
    });

    // Click building to pin/switch lock; click same building or empty background to release lock!
    mapStage.addEventListener("click", (e) => {
      if (e.target.closest(".ds-float-br")) return;
      if (mapMoved) { mapMoved = false; return; }
      const hit = e.target.closest(".ds-claim-hit");
      if (!hit) {
        if (dsLocked) { dsLocked = false; dsUpdateSelection(false); }
        return;
      }
      const idx = Number(hit.dataset.ci);
      if (dsLocked && idx === dsClaimIdx) {
        dsLocked = false;
      } else {
        dsClaimIdx = idx;
        dsLocked = true;
      }
      dsUpdateSelection(false);
    });

    // Compact corner map controls
    document.getElementById("ds-map-zi").addEventListener("click", () => {
      const cx = mapVB.x + mapVB.w * 0.5, cy = mapVB.y + mapVB.h * 0.5;
      mapVB.w = Math.max(240, mapVB.w * 0.72); mapVB.h = mapVB.w;
      mapVB.x = cx - mapVB.w * 0.5; mapVB.y = cy - mapVB.h * 0.5;
      dsApplyMapVB(); dsRenderMap();
    });
    document.getElementById("ds-map-zo").addEventListener("click", () => {
      const cx = mapVB.x + mapVB.w * 0.5, cy = mapVB.y + mapVB.h * 0.5;
      mapVB.w = Math.min(1000, mapVB.w * 1.38); mapVB.h = mapVB.w;
      mapVB.x = cx - mapVB.w * 0.5; mapVB.y = cy - mapVB.h * 0.5;
      dsApplyMapVB(); dsRenderMap();
    });
    document.getElementById("ds-map-zr").addEventListener("click", () => {
      mapVB = { x: 0, y: 0, w: 1000, h: 1000 };
      dsApplyMapVB(); dsRenderMap();
    });

    document.getElementById("ds-layer-vec").addEventListener("click", () => {
      dsLayerMode = "map";
      document.getElementById("ds-layer-vec").classList.add("active");
      document.getElementById("ds-layer-hyb").classList.remove("active");
      dsRenderMap();
    });
    document.getElementById("ds-layer-hyb").addEventListener("click", () => {
      dsLayerMode = "hybrid";
      document.getElementById("ds-layer-hyb").classList.add("active");
      document.getElementById("ds-layer-vec").classList.remove("active");
      dsRenderMap();
    });

    const ovBtn = document.getElementById("ds-eo-ov-btn");
    ovBtn.addEventListener("click", () => {
      dsShowOverlay = !dsShowOverlay;
      ovBtn.classList.toggle("active", dsShowOverlay);
      dsUpdateSelection(false);
    });

    // Pause 2s model auto-cycling ONLY while hovering inside #demo-studio; resume immediately on mouseleave!
    const dsBox = document.getElementById("demo-studio");
    dsBox.addEventListener("mouseenter", () => { dsBox.dataset.hover = "1"; });
    dsBox.addEventListener("mouseleave", () => { dsBox.dataset.hover = "0"; dsModelElapsed = 0; });

    dsClaimIdx = DEMO.scenes[0].default_claim_idx || 0;
    dsApplyMapVB();
    dsRenderMap();
  }

  // =========================================================================
  // 6. CITATION FIRST (BIBTEX DEFAULT) + SDK TABS
  // =========================================================================
  const CODE = {
    bibtex: `@misc{sun2026openmaptrust,
  title         = {Maps as Claims: {OpenMapTrust} for Verifying
                   Open Vector Maps Against Earth Observation Evidence},
  author        = {Sun, Yuzhe and Dong, Zhe and Jiang, Haochen and
                   Ma, Yuchen and Liu, Tianzhu and Gu, Yanfeng},
  year          = {2026},
  eprint        = {2612.40468},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.40468}
}`,
    plugin: `import torch
from openmaptrust import register_backbone, extract_claim_embedding_4d

@register_backbone("my_rsfm", paradigm="G1", stride=16, embed_dim=1024)
def build_encoder(device: torch.device):
    net = MyEOBackbone.from_pretrained("org/my-rsfm").to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return lambda rgb, gsd: net.forward_spatial_tokens(rgb, gsd=gsd)

# Parameter-free 4x upsampled [z_tgt ; z_ring (12 m) ; z_glb ; z_tgt - z_ring]
z = extract_claim_embedding_4d(
    scene_feature_map=feat_grid,
    geometry_px=claim_geojson,
    scene_hw=(512, 512),
    gsd_m=0.50,
)`,
    cli: `pip install -e .
openmaptrust-eval --include-historical --smoke-test
python demo/app.py`
  };

  function initCode() {
    const pre = document.getElementById("code-body");
    const copyBtn = document.getElementById("c-copy");
    let activeTab = "bibtex";
    const setTab = (k) => {
      activeTab = k;
      pre.textContent = CODE[k] || CODE.bibtex;
      document.querySelectorAll(".c-tab").forEach((x) => x.classList.toggle("active", x.dataset.tab === k));
      copyBtn.textContent = k === "bibtex" ? "Copy BibTeX" : "Copy Code";
    };
    setTab("bibtex");
    document.getElementById("c-tabs").addEventListener("click", (e) => {
      const b = e.target.closest(".c-tab");
      if (b) setTab(b.dataset.tab);
    });
    document.querySelectorAll("[data-dev]").forEach((a) => a.addEventListener("click", () => setTab(a.dataset.dev)));
    copyBtn.addEventListener("click", () => {
      navigator.clipboard.writeText(pre.textContent);
      copyBtn.textContent = "Copied ✓";
      setTimeout(() => { copyBtn.textContent = activeTab === "bibtex" ? "Copy BibTeX" : "Copy Code"; }, 1400);
    });
  }

  // =========================================================================
  // 6B. LEFT FLOATING CURVED-SPINE OUTLINE (SCROLL-SPY + MOBILE DRAWER)
  // =========================================================================
  function initOutlineSidebar() {
    const rail = document.getElementById("toc-rail");
    const fab = document.getElementById("toc-fab");
    const backdrop = document.getElementById("toc-backdrop");
    if (!rail) return;

    const links = Array.from(rail.querySelectorAll(".toc-link"));
    const items = links.map((a) => ({
      link: a,
      id: a.dataset.target,
      el: document.getElementById(a.dataset.target)
    })).filter((x) => x.el);

    let activeId = items[0] ? items[0].id : null;
    let rafPending = false;
    let lockUntil = 0;

    function setOpen(open) {
      rail.classList.toggle("open", open);
      backdrop.classList.toggle("open", open);
      if (fab) fab.setAttribute("aria-expanded", open ? "true" : "false");
    }

    function applyActive(id) {
      activeId = id;
      items.forEach((it) => {
        it.link.classList.toggle("active", it.id === id);
      });
    }

    function updateScrollSpy() {
      rafPending = false;
      if (performance.now() < lockUntil) return;

      const scrollY = window.scrollY || window.pageYOffset || 0;
      const docH = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      const anchorY = Math.min(260, window.innerHeight * 0.28);
      let current = items[0] ? items[0].id : null;

      if (scrollY >= docH - 24 && items.length) {
        current = items[items.length - 1].id;
      } else {
        for (let i = 0; i < items.length; i++) {
          const top = items[i].el.getBoundingClientRect().top;
          if (top <= anchorY) {
            current = items[i].id;
          } else {
            break;
          }
        }
      }
      if (current && current !== activeId) {
        applyActive(current);
      }
    }

    const onScroll = () => {
      if (!rafPending) {
        rafPending = true;
        requestAnimationFrame(updateScrollSpy);
      }
    };

    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);

    links.forEach((a) => {
      a.addEventListener("click", (e) => {
        const tgt = document.getElementById(a.dataset.target);
        if (tgt) {
          e.preventDefault();
          lockUntil = performance.now() + 950;
          applyActive(a.dataset.target);
          tgt.scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" });
          history.replaceState(null, "", `#${a.dataset.target}`);
        }
        setOpen(false);
      });
    });

    if (fab) {
      fab.addEventListener("click", () => setOpen(!rail.classList.contains("open")));
    }
    if (backdrop) {
      backdrop.addEventListener("click", () => setOpen(false));
    }
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") setOpen(false);
    });

    applyActive(activeId);
    updateScrollSpy();
  }

  // =========================================================================
  // 7. UNIFIED AUTONOMOUS LIVING MOTION LOOP (ZERO CLICKING NEEDED)
  // =========================================================================
  function updatePlayBtns() {
    const hmB = document.getElementById("hm-play");
    const bB = document.getElementById("berlin-play");
    const vB = document.getElementById("vb-play");
    if (hmB) hmB.textContent = hmPlaying ? "❚❚" : "▶";
    if (bB) bB.textContent = berlinPlaying ? "❚❚ Auto-sweep" : "▶ Auto-sweep";
    if (vB) vB.textContent = vbPlaying ? "❚❚" : "▶";
  }

  let lastTs = performance.now();
  function tick(now) {
    const dtMs = Math.min(80, now - lastTs);
    const dt = dtMs / 1000;
    lastTs = now;

    // 1. Hero 3D Globe Tour + Cinematic Camera + Mini OSM<->EO Curtain
    const lensBox = document.getElementById("geo-lens");
    if (hmPlaying && lensBox.dataset.hover !== "1") {
      tourElapsed += dtMs;
      const pct = Math.min(100, (tourElapsed / TOUR_MS) * 100);
      const actFill = document.querySelector(`.rail-btn[data-i="${tourIdx}"] .rail-fill`);
      if (actFill) actFill.style.width = `${pct.toFixed(1)}%`;
      if (tourElapsed >= TOUR_MS) {
        tourElapsed = 0;
        prevTourIdx = tourIdx;
        tourIdx = (tourIdx + 1) % TOUR_STOPS.length;
        focusHeroStop(null, true);
      }
    }
    if (globe) {
      globe.step(now, dt, hmPlaying && lensBox.dataset.hover !== "1");
    }
    if (lensSweepPlaying && lensBox.dataset.hover !== "1") {
      lensPhase += dt * 1.32;
      applyLensCurtain(50 + 30 * Math.sin(lensPhase));
    }

    // 2. Section 01 Berlin Raw EO <-> Live SVG OSM Vectors Curtain
    if (berlinPlaying) {
      berlinPhase += dt * 0.88;
      applyBerlinCurtain(50 + 32 * Math.sin(berlinPhase));
    }

    // 3. Section 03 Auto-Cycling Multi-Role Visual Leaderboard (2s cadence, pauses only while hovered!)
    const vboard = document.getElementById("vboard");
    if (vbPlaying && vboard.dataset.hover !== "1") {
      vbElapsed += dtMs;
      const pct = Math.min(100, (vbElapsed / VB_MS) * 100);
      const actProg = document.querySelector(`.vb-tab[data-metric="${VB_ORDER[vbIdx]}"] .vb-prog`);
      if (actProg) actProg.style.width = `${pct.toFixed(1)}%`;
      if (vbElapsed >= VB_MS) {
        vbElapsed = 0;
        vbIdx = (vbIdx + 1) % VB_ORDER.length;
        updateVisualLeaderboard();
      }
    }

    // 4. Section 04 Single-Screen Demo — 60 FPS Satellite Camera Glide + 2s Model Cycling when mouse is outside!
    if (DEMO && eoHasInit) {
      let diff = 0;
      const gk = 1 - Math.exp(-dt * 15.0);
      for (let i = 0; i < 4; i++) {
        const d = eoTgtVB[i] - eoCurVB[i];
        diff += Math.abs(d);
        eoCurVB[i] += d * gk;
      }
      if (diff > 0.12) {
        document.getElementById("ds-eo-svg").setAttribute("viewBox", eoCurVB.map((v) => v.toFixed(1)).join(" "));
      }
    }
    const dsBox = document.getElementById("demo-studio");
    if (DEMO && dsAutoPlaying && dsBox && dsBox.dataset.hover !== "1") {
      dsModelElapsed += dtMs;
      const pct = Math.min(100, (dsModelElapsed / DS_MODEL_MS) * 100);
      const actProg = document.querySelector(`#ds-models .ds-mbtn[data-mid="${dsModelId}"] .mprog`);
      if (actProg) actProg.style.width = `${pct.toFixed(1)}%`;
      if (dsModelElapsed >= DS_MODEL_MS) {
        dsModelElapsed = 0;
        const curMi = DEMO.models.findIndex((m) => m.id === dsModelId);
        const nextMi = (curMi + 1) % DEMO.models.length;
        dsModelId = DEMO.models[nextMi].id;
        dsSyncModelPills();
        dsRenderMap();
      }
    }

    requestAnimationFrame(tick);
  }

  initHeroTour();
  initBerlinStage();
  initPlatesAndLightbox();
  initVisualLeaderboard();
  initTable();
  initDemoStudio();
  initCode();
  initOutlineSidebar();
  updatePlayBtns();
  requestAnimationFrame(tick);
})();
