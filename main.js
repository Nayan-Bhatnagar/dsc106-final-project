/**
 * Rising Tides: CMIP6 Regional Sea Level Projections
 * DSC 106 Final Project
 * D3.js v7 + TopoJSON + Scrollama.js
 */

(function () {
  "use strict";

  // ========================================================
  // 1. APPLICATION STATE
  // ========================================================
  const state = {
    region: "global",
    scenario: "ssp126", // 'ssp126' (Low) or 'ssp585' (High)
    year: 2100,         // decade from 2020 to 2100 (10-year average ending that year)
    showDifference: false,
    isAnimating: false,
    isDragging: false,
    camera: { tx: 0, ty: 0, k: 1 },
    worldData: null,
    scenarioData: null,
    oceanData: null
  };

  // ========================================================
  // 2. D3 & SVG SETUP
  // ========================================================
  const container = document.getElementById("map-container");
  let width = container.clientWidth || window.innerWidth;
  let height = container.clientHeight || window.innerHeight;

  const svg = d3.select("#sea-level-map")
    .attr("width", width)
    .attr("height", height)
    .attr("viewBox", [0, 0, width, height]);

  // Equirectangular (Plate Carrée) projection matching the CMIP6 climate proposal notebook.
  // Perfectly fits the 2:1 global aspect ratio [-180, 180] x [-90, 90] with zero vertical distortion or cropping.
  const calcBaseScale = () => Math.min(width / (2 * Math.PI), height / Math.PI) * 0.96;
  const initialBaseScale = calcBaseScale();

  const projection = d3.geoEquirectangular()
    .center([0, 0])
    .scale(initialBaseScale)
    .translate([width / 2, height / 2]);

  const pathGenerator = d3.geoPath().projection(projection);

  // Blue colormap from -10 cm to +70 cm: darker blue = more sea level rise.
  // The few spots where sea level falls are shown in sand so they stand out.
  // Almost all values fall between 0 and 70 cm, so this range shows the most contrast.
  const oceanColorScale = d3.scaleLinear()
    .domain([-10, -5, 0, 10, 20, 30, 40, 55, 70])
    .range([
      "#d9c7a7", // Sand (-10 cm, sea level falls)
      "#ece3d2", // Pale sand (-5 cm)
      "#f7fbff", // Near white (0 cm)
      "#deebf7", // Very pale blue (+10 cm)
      "#c6dbef", // Pale blue (+20 cm)
      "#9ecae1", // Light blue (+30 cm)
      "#6baed6", // Medium blue (+40 cm)
      "#2171b5", // Deep blue (+55 cm)
      "#08306b"  // Navy (+70 cm)
    ])
    .clamp(true);

  // SVG Defs for smooth continuous ocean scalar field (anti-aliased heatmap filter)
  const defs = svg.append("defs");
  const oceanFilter = defs.append("filter")
    .attr("id", "ocean-smooth-filter")
    .attr("x", "-20%")
    .attr("y", "-20%")
    .attr("width", "140%")
    .attr("height", "140%");

  oceanFilter.append("feGaussianBlur")
    .attr("stdDeviation", 1.3)
    .attr("result", "blur");

  // SVG Layer Groups (in precise z-index order)
  const gSphere = svg.append("g").attr("class", "layer-sphere");

  // GPU-accelerated Zoom Group containing all projected geographic elements
  const gZoom = svg.append("g").attr("class", "layer-zoom");
  const gGraticule = gZoom.append("g").attr("class", "layer-graticule");
  const gOcean = gZoom.append("g")
    .attr("class", "layer-ocean")
    .attr("filter", "url(#ocean-smooth-filter)");
  const gLand = gZoom.append("g").attr("class", "layer-land");

  // Copy of the land just past the 180° line, one world-width to the right.
  // Without it, zooming in near the date line (Pacific Atolls) leaves half the screen blank.
  // (The ocean copy lives inside gOcean so the blur blends across the line.)
  const gLandWrap = gZoom.append("g").attr("class", "layer-land-wrap");

  // Move the copies one world-width (360° of longitude) to the right
  function placeWrapCopies() {
    const worldWidth = 2 * Math.PI * projection.scale();
    gLandWrap.attr("transform", `translate(${worldWidth}, 0)`);
    gOcean.selectAll(".wrap-cell").attr("transform", `translate(${worldWidth}, 0)`);
  }

  // Sphere ocean background & Graticules
  gSphere.append("rect")
    .attr("class", "sphere-bg")
    .attr("width", width)
    .attr("height", height);

  const graticule = d3.geoGraticule();
  gGraticule.append("path")
    .datum(graticule)
    .attr("class", "graticule")
    .attr("d", pathGenerator);

  // ========================================================
  // 3. DATA LOADING & INITIALIZATION
  // ========================================================
  async function init() {
    try {
      const [world, scenarios, ocean] = await Promise.all([
        d3.json("data/world-50m.json").catch(() => d3.json("https://unpkg.com/world-atlas@2/countries-50m.json")),
        d3.json("data/scenarios.json"),
        d3.json("data/ocean_grid.json")
      ]);

      state.worldData = world;
      state.scenarioData = scenarios;
      state.oceanData = ocean;

      renderBaseMap();
      renderOceanGrid();
      fillChapterNumbers();
      updateMetricBar();
      handleResize();

      initScrollama();
      initUIControls();
      initMapZoomPan();

      window.addEventListener("resize", debounce(handleResize, 200));
    } catch (err) {
      console.error("Initialization error loading datasets:", err);
    }
  }

  // ========================================================
  // 4. RENDERING FUNCTIONS
  // ========================================================

  function renderBaseMap() {
    const countries = topojson.feature(state.worldData, state.worldData.objects.countries);

    gLand.selectAll(".country-land")
      .data(countries.features)
      .join("path")
      .attr("class", "country-land")
      .attr("d", pathGenerator);

    gLandWrap.selectAll(".country-land")
      .data(countries.features)
      .join("path")
      .attr("class", "country-land")
      .attr("d", pathGenerator);
  }

  function renderOceanGrid() {
    const key = `${state.scenario}_${state.year}`;

    const cells = state.oceanData.features;

    // The grid column centered on 180° was cut in half at the map edge (it stops at -178.75°).
    // Add its other half (178.75° to 180°) so there is no gap at the date line.
    const missingHalves = cells
      .filter(d => d.geometry.coordinates[0][0][0] === -180)
      .map(d => {
        const [lat0, lat1] = [d.geometry.coordinates[0][0][1], d.geometry.coordinates[0][1][1]];
        return {
          type: "Feature",
          properties: d.properties,
          geometry: { type: "Polygon", coordinates: [[[178.75, lat0], [178.75, lat1], [180, lat1], [180, lat0], [178.75, lat0]]] }
        };
      });

    // Copy of the western Pacific (west of 120°W), shown just east of 180° on the Pacific Atolls chapter
    const wrapCopies = cells
      .filter(d => d.geometry.coordinates[0][0][0] < -120)
      .map(d => ({ ...d, wrap: true }));

    gOcean.selectAll(".ocean-cell")
      .data(cells.concat(missingHalves, wrapCopies))
      .join("path")
      .attr("class", d => d.wrap ? "ocean-cell wrap-cell" : "ocean-cell")
      .attr("d", pathGenerator)
      .style("fill", d => oceanColorScale(d.properties[key] ?? 0))
      .on("mousemove", (event, d) => showTooltip(event, d))
      .on("mouseleave", hideTooltip);

    placeWrapCopies();
  }

  // ========================================================
  // HOVER TOOLTIP: value at the cell under the mouse
  // ========================================================
  const tooltip = document.getElementById("map-tooltip");
  let hoveredCell = null;

  function tooltipHTML(d) {
    const yr = state.year;
    const low = d.properties[`ssp126_${yr}`];
    const high = d.properties[`ssp585_${yr}`];

    // Cell center from its corners
    const corners = d.geometry.coordinates[0];
    const lon = (corners[0][0] + corners[2][0]) / 2;
    const lat = (corners[0][1] + corners[1][1]) / 2;
    const place = `${Math.abs(lat).toFixed(1)}°${lat >= 0 ? "N" : "S"}, ${Math.abs(lon).toFixed(1)}°${lon >= 0 ? "E" : "W"}`;

    if (state.showDifference) {
      const diff = high - low;
      const moreOrLess = diff >= 0 ? "more" : "less";
      return `<strong>${Math.abs(diff).toFixed(1)} cm</strong> ${moreOrLess} under high emissions by ${yr}<br><span class="tt-sub">${place}</span>`;
    }
    const val = state.scenario === "ssp585" ? high : low;
    const name = state.scenario === "ssp585" ? "High emissions" : "Low emissions";
    return `<strong>${val >= 0 ? "+" : ""}${val.toFixed(1)} cm</strong> by ${yr} · ${name}<br><span class="tt-sub">${place}</span>`;
  }

  function showTooltip(event, d) {
    if (state.isDragging) return;
    hoveredCell = d;
    tooltip.innerHTML = tooltipHTML(d);
    tooltip.hidden = false;
    // Keep the tooltip on screen near the right edge
    const x = event.clientX + 14 + 230 > window.innerWidth ? event.clientX - 244 : event.clientX + 14;
    tooltip.style.left = `${x}px`;
    tooltip.style.top = `${event.clientY + 14}px`;
  }

  function hideTooltip() {
    hoveredCell = null;
    tooltip.hidden = true;
  }



  // Fill numbers in the chapter text from scenarios.json so they always match the data.
  // <span class="stat" data-r="northeast" data-s="ssp585" data-y="2100"></span> -> rise in cm
  // Add data-diff="true" to show (high minus low) instead.
  function fillChapterNumbers() {
    document.querySelectorAll(".stat").forEach(el => {
      const metrics = state.scenarioData.regions[el.dataset.r]?.metrics;
      if (!metrics) return;
      const yr = el.dataset.y || "2100";
      let val;
      if (el.dataset.diff) {
        val = metrics.ssp585[yr].rise_cm - metrics.ssp126[yr].rise_cm;
      } else {
        val = metrics[el.dataset.s][yr].rise_cm;
      }
      el.textContent = val.toFixed(1);
    });
  }

  // ========================================================
  // 5. CAMERA & REGION ZOOM TRANSITIONS (GPU Compositor CSS)
  // ========================================================
  function applyCameraTransform(tx, ty, k, durationMs = 1000) {
    const clampedK = Math.max(1, Math.min(20, k));
    let nextTx = tx;
    let nextTy = ty;

    if (clampedK <= 1.001) {
      nextTx = 0;
      nextTy = 0;
    } else {
      const wrapAllowance = state.region === "pacific-atolls" ? clampedK * width * 0.25 : 0;
      const minTx = width * (1 - clampedK) - wrapAllowance;
      const minTy = height * (1 - clampedK);
      nextTx = Math.min(0, Math.max(minTx, nextTx));
      nextTy = Math.min(0, Math.max(minTy, nextTy));
    }

    state.camera = { tx: nextTx, ty: nextTy, k: clampedK };

    const canPan = clampedK > 1.01;
    container.classList.toggle("can-pan", canPan);

    const btnZoomIn = document.getElementById("btn-zoom-in");
    const btnZoomOut = document.getElementById("btn-zoom-out");
    if (btnZoomIn) btnZoomIn.disabled = clampedK >= 19.99;
    if (btnZoomOut) btnZoomOut.disabled = !canPan;

    const svgNode = svg.node();
    const targetTransform = `translate3d(${nextTx}px, ${nextTy}px, 0) scale(${clampedK})`;

    if (durationMs === 0) {
      svgNode.style.transition = "none";
      svgNode.style.transform = targetTransform;
      void svgNode.getBoundingClientRect(); // flush layout before restoring transition
      svgNode.style.transition = "";
    } else {
      svgNode.style.transition = `transform ${durationMs}ms cubic-bezier(0.22, 1, 0.36, 1)`;
      svgNode.style.transform = targetTransform;
    }
  }

  function zoomAtPoint(factor, cx, cy, durationMs = 280) {
    const { tx, ty, k } = state.camera;
    const kNext = Math.max(1, Math.min(20, k * factor));
    const ratio = kNext / k;
    const txNext = cx - (cx - tx) * ratio;
    const tyNext = cy - (cy - ty) * ratio;
    applyCameraTransform(txNext, tyNext, kNext, durationMs);
  }

  function initMapZoomPan() {
    const btnIn = document.getElementById("btn-zoom-in");
    const btnOut = document.getElementById("btn-zoom-out");
    const btnReset = document.getElementById("btn-zoom-reset");

    if (btnIn) {
      btnIn.addEventListener("click", () => {
        zoomAtPoint(1.6, width / 2, height / 2, 280);
      });
    }

    if (btnOut) {
      btnOut.addEventListener("click", () => {
        zoomAtPoint(1 / 1.6, width / 2, height / 2, 280);
      });
    }

    if (btnReset) {
      btnReset.addEventListener("click", () => {
        transitionToRegion(state.region, false);
      });
    }

    // Double-click on map to zoom in toward cursor
    container.addEventListener("dblclick", e => {
      if (e.target.closest(".map-zoom-controls")) return;
      const rect = container.getBoundingClientRect();
      zoomAtPoint(1.8, e.clientX - rect.left, e.clientY - rect.top, 320);
    });

    // Scroll wheel / trackpad zoom when cursor is over the map
    container.addEventListener("wheel", e => {
      e.preventDefault();
      const rect = container.getBoundingClientRect();
      const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
      const sensitivity = (e.ctrlKey || e.metaKey) ? 0.008 : 0.0025;
      const factor = Math.exp(-delta * sensitivity);
      zoomAtPoint(factor, e.clientX - rect.left, e.clientY - rect.top, 0);
    }, { passive: false });

    // Click-and-drag panning when zoomed in
    let activePointerId = null;
    let startX = 0;
    let startY = 0;
    let startTx = 0;
    let startTy = 0;

    container.addEventListener("pointerdown", e => {
      if (e.button !== 0 || state.camera.k <= 1.01) return;
      if (e.target.closest(".map-zoom-controls")) return;

      activePointerId = e.pointerId;
      startX = e.clientX;
      startY = e.clientY;
      startTx = state.camera.tx;
      startTy = state.camera.ty;
      state.isDragging = true;
      container.classList.add("is-panning");
      hideTooltip();

      try {
        container.setPointerCapture(e.pointerId);
      } catch (_) {}
    });

    container.addEventListener("pointermove", e => {
      if (!state.isDragging || e.pointerId !== activePointerId) return;
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;
      applyCameraTransform(startTx + dx, startTy + dy, state.camera.k, 0);
    });

    function endPan(e) {
      if (!state.isDragging || e.pointerId !== activePointerId) return;
      state.isDragging = false;
      activePointerId = null;
      container.classList.remove("is-panning");
      try {
        if (container.hasPointerCapture(e.pointerId)) {
          container.releasePointerCapture(e.pointerId);
        }
      } catch (_) {}
    }

    container.addEventListener("pointerup", endPan);
    container.addEventListener("pointercancel", endPan);
  }

  function transitionToRegion(regionId, immediate = false) {
    state.region = regionId;
    const reg = state.scenarioData.regions[regionId];
    if (!reg) return;

    // Calculate dynamic scale relative to viewport dimensions
    const baseScale = calcBaseScale();
    const targetScale = (reg.scale / 160) * baseScale;
    const k = targetScale / baseScale;
    const [targetLon, targetLat] = reg.center;

    // Direct 2D affine transform for Equirectangular projection:
    // Centers target [lon, lat] precisely at [width/2, height/2] with magnification k
    const tx = (width / 2) * (1 - k) - k * baseScale * (Math.PI / 180) * targetLon;
    const ty = (height / 2) * (1 - k) + k * baseScale * (Math.PI / 180) * targetLat;

    // Only show the copies past 180° when zoomed in near the date line
    const nearDateLine = regionId === "pacific-atolls";
    gOcean.classed("show-wrap", nearDateLine);
    gLandWrap.classed("show-wrap", nearDateLine);

    applyCameraTransform(tx, ty, k, immediate ? 0 : 1000);

    updateMetricBar(true);
  }

  // ========================================================
  // 6. SCENARIO / YEAR TRANSITION & ROLLING NUMBERS
  // ========================================================
  function updateDataViews(animated = false) {
    const key = `${state.scenario}_${state.year}`;

    // Direct synchronous style update:
    // Sets CSS inline style property 'fill', triggering GPU hardware-accelerated CSS transition
    gZoom.selectAll(".ocean-cell")
      .style("fill", d => {
        if (state.showDifference) {
          const delta = (d.properties[`ssp585_${state.year}`] ?? 0) - (d.properties[`ssp126_${state.year}`] ?? 0);
          return oceanColorScale(delta);
        }
        return oceanColorScale(d.properties[key] ?? 0);
      });

    // If the mouse is over a cell, update its tooltip too
    if (hoveredCell) tooltip.innerHTML = tooltipHTML(hoveredCell);

    // Update Metric Bar with Rolling Numbers
    updateMetricBar(animated);
  }

  function updateMetricBar(animated = false) {
    const reg = state.scenarioData.regions[state.region];
    if (!reg) return;

    const elRegion = document.getElementById("metric-region");
    const elRiseCm = document.getElementById("metric-rise-cm");
    const elRiseIn = document.getElementById("metric-rise-in");
    const elDiffCm = document.getElementById("metric-diff-cm");
    const elDiffIn = document.getElementById("metric-diff-in");

    elRegion.textContent = reg.name;

    const lowMetrics = reg.metrics.ssp126[state.year] || reg.metrics.ssp126["2100"];
    const highMetrics = reg.metrics.ssp585[state.year] || reg.metrics.ssp585["2100"];

    // Scenario Divergence (Delta = SSP5-8.5 minus SSP1-2.6)
    const diffValCm = highMetrics.rise_cm - lowMetrics.rise_cm;
    const diffValIn = diffValCm / 2.54;

    // The rise number always shows the selected scenario
    // (the difference already has its own box next to it)
    const activeMetrics = reg.metrics[state.scenario][state.year] || reg.metrics[state.scenario]["2100"];
    const targetRiseCm = activeMetrics.rise_cm;
    const targetRiseIn = activeMetrics.rise_in;

    const formatSigned = (val) => {
      const num = typeof val === "number" ? val : parseFloat(val);
      if (isNaN(num)) return "0.0";
      return (num > 0 ? "+" : "") + num.toFixed(1);
    };

    if (animated) {
      const currentCm = parseFloat(elRiseCm.textContent) || 0;
      const currentDiff = parseFloat(elDiffCm.textContent) || 0;

      d3.transition("metric-numbers")
        .duration(1200)
        .tween("metrics", () => {
          const iCm = d3.interpolateNumber(currentCm, targetRiseCm);
          const iDiff = d3.interpolateNumber(currentDiff, diffValCm);
          return function (t) {
            const v = iCm(t);
            const d = iDiff(t);
            elRiseCm.textContent = formatSigned(v);
            elRiseIn.textContent = `(${formatSigned(v / 2.54)} in)`;
            elDiffCm.textContent = formatSigned(d);
            elDiffIn.textContent = `(${formatSigned(d / 2.54)} in)`;
          };
        });
    } else {
      elRiseCm.textContent = formatSigned(targetRiseCm);
      elRiseIn.textContent = `(${formatSigned(targetRiseIn)} in)`;
      elDiffCm.textContent = formatSigned(diffValCm);
      elDiffIn.textContent = `(${formatSigned(diffValIn)} in)`;
    }
  }

  // ========================================================
  // 7. SCROLLAMA SCROLLYTELLING ENGINE
  // ========================================================
  function initScrollama() {
    const scroller = scrollama();

    scroller
      .setup({
        step: ".story-step",
        offset: 0.55,
        debug: false
      })
      .onStepEnter(response => {
        const stepId = response.element.getAttribute("data-step");

        // Highlight active story card
        document.querySelectorAll(".story-step").forEach(el => el.classList.remove("active"));
        response.element.classList.add("active");

        if (stepId && stepId !== state.region) {
          transitionToRegion(stepId);
        }
      });
  }

  // ========================================================
  // 9. UI CONTROLS & EVENT LISTENERS
  // ========================================================
  function initUIControls() {
    // Scenario Buttons
    const scenarioBtns = document.querySelectorAll(".scenario-toggle .toggle-btn");
    scenarioBtns.forEach(btn => {
      btn.addEventListener("click", () => {
        scenarioBtns.forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        state.scenario = btn.getAttribute("data-scenario");
        state.showDifference = false;
        document.getElementById("btn-difference").classList.remove("active");
        updateDataViews(true);
      });
    });

    // Year Slider (2020-2100 by decade; each value is a 10-year average)
    const yearSlider = document.getElementById("year-slider");
    const yearLabel = document.getElementById("year-label");

    function setYear(yr) {
      state.year = yr;
      yearSlider.value = yr;
      yearLabel.textContent = yr;
      updateDataViews(true);
    }

    yearSlider.addEventListener("input", () => setYear(+yearSlider.value));

    // Play button: steps through the decades so you can watch the two futures split
    const btnPlay = document.getElementById("btn-play-years");
    let playTimer = null;

    function stopPlaying() {
      clearInterval(playTimer);
      playTimer = null;
      btnPlay.textContent = "▶";
    }

    btnPlay.addEventListener("click", () => {
      if (playTimer) {
        stopPlaying();
        return;
      }
      btnPlay.textContent = "⏸";
      if (state.year >= 2100) setYear(2020); // start over from the beginning
      playTimer = setInterval(() => {
        if (state.year >= 2100) {
          stopPlaying();
        } else {
          setYear(state.year + 10);
        }
      }, 900);
    });

    // Dragging the slider yourself stops the playback
    yearSlider.addEventListener("pointerdown", stopPlaying);

    // Difference Button
    const btnDiff = document.getElementById("btn-difference");
    btnDiff.addEventListener("click", () => {
      state.showDifference = !state.showDifference;
      btnDiff.classList.toggle("active", state.showDifference);
      updateDataViews(true);
    });

    // Animate Transition Button (Morph back and forth between SSP1-2.6 and SSP5-8.5)
    const btnAnimate = document.getElementById("btn-animate");
    let animInterval = null;

    function stopAnimation() {
      if (animInterval) {
        clearInterval(animInterval);
        animInterval = null;
      }
      state.isAnimating = false;
      btnAnimate.innerHTML = `<span class="icon">▶</span> Animate Transition`;
      btnAnimate.classList.remove("active");
    }

    function toggleScenarioStep() {
      state.scenario = (state.scenario === "ssp126") ? "ssp585" : "ssp126";
      state.showDifference = false;
      btnDiff.classList.remove("active");

      // Sync scenario buttons UI
      scenarioBtns.forEach(b => {
        b.classList.toggle("active", b.getAttribute("data-scenario") === state.scenario);
      });

      updateDataViews(true);
    }

    btnAnimate.addEventListener("click", () => {
      if (state.isAnimating) {
        stopAnimation();
      } else {
        state.isAnimating = true;
        btnAnimate.innerHTML = `<span class="icon">⏸</span> Pause Animation`;
        btnAnimate.classList.add("active");

        // Trigger immediate step
        toggleScenarioStep();

        // Loop morphing every 2.6s (1.4s transition + 1.2s observation pause)
        animInterval = setInterval(() => {
          toggleScenarioStep();
        }, 2600);
      }
    });

    // Stop animation when user manually clicks other controls
    scenarioBtns.forEach(btn => btn.addEventListener("click", stopAnimation));
    btnDiff.addEventListener("click", stopAnimation);
  }

  // ========================================================
  // 10. RESIZE HANDLER
  // ========================================================
  function handleResize() {
    width = container.clientWidth || window.innerWidth;
    height = container.clientHeight || window.innerHeight;

    svg.attr("width", width)
      .attr("height", height)
      .attr("viewBox", [0, 0, width, height]);

    gSphere.select(".sphere-bg")
      .attr("width", width)
      .attr("height", height);

    const baseScale = calcBaseScale();
    projection
      .scale(baseScale)
      .center([0, 0])
      .translate([width / 2, height / 2]);

    gGraticule.selectAll("path").attr("d", pathGenerator);
    gZoom.selectAll(".country-land").attr("d", pathGenerator);
    gZoom.selectAll(".ocean-cell").attr("d", pathGenerator);
    placeWrapCopies();

    transitionToRegion(state.region, true);
  }

  function debounce(fn, ms) {
    let timer;
    return function (...args) {
      clearTimeout(timer);
      timer = setTimeout(() => fn.apply(this, args), ms);
    };
  }

  // Bootstrap when DOM is loaded
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
