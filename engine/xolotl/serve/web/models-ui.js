// serve/web/models-ui.js - Models (Start a model + Download models + card tabs) & Settings views for KeeFerence.
// Adapted from M-Strata's web frontend (secure_frontend/web/app.js, https://github.com/shift-f10/m-strata @71db351,
// Copyright (C) 2026 shift-f10 and the Secure Strata contributors), AGPL-3.0-only. See NOTICE.md in the repository root.
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const DOT = " \u00b7 ";
  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }
  function clear(node) {
    if (!node) return;
    while (node.firstChild) node.removeChild(node.firstChild);
  }
  function icon(id, small) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("class", small ? "st-icon st-icon--sm" : "st-icon");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS(SVG_NS, "use");
    use.setAttribute("href", "web/sprite.svg#" + id);
    svg.appendChild(use);
    return svg;
  }

  function fmt(value, digits) {
    if (value === null || value === undefined || !isFinite(value)) return "-";
    const d = digits || 0;
    return Number(value).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
  }
  function gb(bytes, digits) {
    return fmt(bytes / 1073741824, digits === undefined ? 1 : digits);
  }
  function dgb(bytes) {
    return fmt((Number(bytes) || 0) / 1e9, 1);
  }
  function clock(seconds) {
    const s = Math.max(0, Math.round(seconds));
    const rest = s % 60;
    return Math.floor(s / 60) + ":" + (rest < 10 ? "0" : "") + rest;
  }

  function load(key, fallback) {
    try {
      const raw = sessionStorage.getItem(key);
      return raw === null ? fallback : JSON.parse(raw);
    } catch (e) {
      return fallback;
    }
  }
  function save(key, value) {
    try {
      sessionStorage.setItem(key, JSON.stringify(value));
    } catch (e) {
      /* sessionStorage unavailable */
    }
  }

  function app() {
    return window.KeeFerenceApp || null;
  }
  function toast(kind, title, detail) {
    const a = app();
    if (a && typeof a.toast === "function") a.toast(kind, title, detail || "");
  }
  function syncHostApp() {
    const a = app();
    if (!a) return;
    if (typeof a.loadModels === "function") a.loadModels();
    if (typeof a.loadHealth === "function") a.loadHealth();
  }
  function hostGpus() {
    const a = app();
    const m = a && typeof a.getLastMetrics === "function" ? a.getLastMetrics() : null;
    const hw = (m && m.hardware) || {};
    return Array.isArray(hw.gpus) ? hw.gpus : [];
  }
  function currentApiKey() {
    const a = app();
    return a && typeof a.getApiKey === "function" ? String(a.getApiKey() || "") : "";
  }

  function api(path, opts) {
    const a = app();
    const hasBody = Boolean(opts && opts.body !== undefined);
    const baseHeaders = a && typeof a.headers === "function"
      ? a.headers(hasBody)
      : (hasBody ? { "Content-Type": "application/json" } : {});
    const mergedHeaders = Object.assign({}, baseHeaders, (opts && opts.headers) || {});
    const reqOpts = Object.assign({}, opts || {}, { headers: mergedHeaders });
    return fetch(String(path).replace(/^\//, ""), reqOpts);
  }
  function jsonPost(payload) {
    return {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    };
  }

  function errorCode(text) {
    try {
      const parsed = JSON.parse(text);
      return parsed && parsed.error && typeof parsed.error.code === "string" ? parsed.error.code : "";
    } catch (e) {
      return "";
    }
  }
  function errorText(status, text) {
    try {
      const parsed = JSON.parse(text);
      if (parsed && parsed.error && parsed.error.message) {
        let msg = String(parsed.error.message);
        if (parsed.error.param) msg += " (" + parsed.error.param + ")";
        if (parsed.error.code) msg += " [" + parsed.error.code + "]";
        return msg;
      }
    } catch (e) {
      /* not JSON */
    }
    return text && text.length < 300 ? text : "HTTP " + status;
  }

  async function downloadsAnswer(request) {
    let response, text;
    try {
      response = await request;
      text = await response.text();
    } catch (e) {
      return { error: "Cannot reach the server: " + (e && e.message ? e.message : e) };
    }
    if (response.status === 401) {
      return { error: errorText(response.status, text) || "API key needed", code: "unauthorized" };
    }
    if (!response.ok) {
      return { error: errorText(response.status, text), code: errorCode(text) };
    }
    let parsed = null;
    try {
      parsed = text ? JSON.parse(text) : null;
    } catch (e) {
      parsed = null;
    }
    return { body: parsed };
  }

  // ---------------------------------------------------------------- Models subtabs
  let modelsSubtab = "start";
  function showModelsSubtab(which) {
    modelsSubtab = which === "download" ? "download" : (which === "compat" ? "compat" : "start");
    const startBtn = $("models-subtab-start");
    const dlBtn = $("models-subtab-download");
    const compatBtn = $("models-subtab-compat");
    const startPane = $("models-pane-start");
    const dlPane = $("models-pane-download");
    const compatPane = $("models-pane-compat");
    if (startBtn) startBtn.setAttribute("aria-selected", String(modelsSubtab === "start"));
    if (dlBtn) dlBtn.setAttribute("aria-selected", String(modelsSubtab === "download"));
    if (compatBtn) compatBtn.setAttribute("aria-selected", String(modelsSubtab === "compat"));
    if (startPane) startPane.hidden = modelsSubtab !== "start";
    if (dlPane) dlPane.hidden = modelsSubtab !== "download";
    if (compatPane) compatPane.hidden = modelsSubtab !== "compat";
    if (modelsSubtab === "compat") refreshCompat();
  }

  // ---------------------------------------------------------------- Launcher state & helpers
  const PROFILES = {
    qwen: "Qwen engine (upstream Strata)",
    swift: "Swift engine",
    deepseek: "DeepSeek engine",
    glm53: "GLM-5.3 engine",
    gemma4: "Gemma 4 engine (strata-gemma4-engine)",
    minimax: "MiniMax engine",
    raon1: "Raon-1 engine",
    flint: "flint engine",
    qwen36: "Qwen 3.6 MoE engine",
    inkling2: "llama.cpp · 2 GPUs",
    "inkling2-native": "Strata Inkling · native layer split · 2 GPUs",
    "inkling-xq": "Inkling XQ · native Xolotl · 1 GPU",
    "qwen4-poly": "Qwen4 · strata-poly · 1 GPU",
    "inkling-maya": "Inkling 2 Mini · maya-ik2 · 3090 + Vision",
  };
  const CARD_STATES = {
    stopped: ["", "Stopped"],
    starting: ["st-badge--queued", "Starting"],
    running: ["st-badge--generating", "Running"],
    failed: ["st-badge--error", "Failed"],
    calibrating: ["st-badge--reading", "Calibrating"],
  };
  const CARD_TABS = ["generation", "memory", "speed", "template", "calibration", "files"];

  const launcher = {
    enabled: false,
    data: null,
    selected: "",
    formFor: "",
    cardTab: "generation",
    controls: [],
    limits: [],
    updateTradeoffs: null,
    timer: null,
    startedAt: 0,
    acting: false,
    vram: "",
    metricsOff: false,
    calibrateThenStart: "",
  };

  function launcherStarting(d) {
    if (!d) return false;
    if (d.state === "starting") return true;
    return (Array.isArray(d.data) ? d.data : []).some(function (card) {
      return card && (card.state === "starting" || card.state === "calibrating");
    });
  }
  function cardsOf(d) {
    return d && Array.isArray(d.data)
      ? d.data.filter(function (card) { return card && typeof card.name === "string"; })
      : [];
  }
  function findCard(name) {
    const cards = cardsOf(launcher.data);
    for (let i = 0; i < cards.length; i += 1) {
      if (cards[i].name === name) return cards[i];
    }
    return null;
  }
  function startingName(d) {
    const cards = cardsOf(d).filter(function (card) { return card.state === "starting" || card.state === "calibrating"; });
    return cards.length ? cards[0].name : (d && d.running ? d.running : "");
  }
  function profileText(profile) {
    return PROFILES[profile] || (profile ? "Engine profile " + profile : "");
  }
  function stateBadge(name) {
    const badge = CARD_STATES[name] || ["", name || "-"];
    return el("span", "st-badge " + badge[0], badge[1]);
  }
  function num(n) {
    if (n > 0 && n < 1e-6) return "above 0";
    return Math.floor(n) === n ? fmt(n) : String(n);
  }
  function valueText(v) {
    return typeof v === "boolean" ? (v ? "on" : "off") : typeof v === "number" ? num(v) : String(v);
  }
  function labelOf(option, v) {
    if (Array.isArray(option.choices) && Array.isArray(option.choice_labels)) {
      const at = option.choices.indexOf(v);
      if (at >= 0 && at < option.choice_labels.length) return String(option.choice_labels[at]);
    }
    return valueText(v);
  }
  function boundsText(option) {
    const parts = [];
    const listed = option.kind !== "choice" && Array.isArray(option.choices);
    if (!listed && typeof option.min === "number" && typeof option.max === "number") {
      parts.push(num(option.min) + " to " + num(option.max));
    }
    if (option.default !== undefined && option.default !== null) {
      parts.push("default " + labelOf(option, option.default));
    }
    return parts.join(DOT);
  }

  // ---------------------------------------------------------------- Option controls
  function switchControl(option, value) {
    const toggle = el("button", "st-toggle");
    toggle.type = "button";
    toggle.id = "opt-" + option.name;
    toggle.setAttribute("role", "switch");
    toggle.setAttribute("aria-label", option.label || option.name);
    const set = function (v) { toggle.setAttribute("aria-checked", v === true ? "true" : "false"); };
    toggle.addEventListener("click", function () { set(toggle.getAttribute("aria-checked") !== "true"); });
    set(value);
    return { node: toggle, read: function () { return { value: toggle.getAttribute("aria-checked") === "true" }; }, set: set };
  }

  function numberControl(option, value, integral, withAuto) {
    const name = option.label || option.name;
    const hasMin = typeof option.min === "number";
    const hasMax = typeof option.max === "number";
    const wrap = el("div", "option-number");
    const input = el("input", "st-input");
    input.type = "number";
    input.id = "opt-" + option.name;
    // A decimal field's arrows move by 0.05 (with "any" the browser moves by a whole 1: 0.7 -> 1.7).  Any typed value
    // is still accepted: read() below checks the range itself, and nothing here uses the browser's own validation.
    let step = 0.05;
    if (!integral && hasMin && hasMax && option.max - option.min < 0.5) step = (option.max - option.min) / 20 || 0.05;
    input.step = integral ? "1" : String(step);
    // the arrows count from min: a min off the step's grid (Top P's 1e-9) is left out so they land on 0.05, 0.10, ...
    const onGrid = integral || !hasMin || Math.abs(option.min / step - Math.round(option.min / step)) < 1e-6;
    if (hasMin && onGrid) input.min = String(option.min);
    if (hasMax) input.max = String(option.max);
    input.placeholder = hasMin && hasMax ? num(option.min) + " to " + num(option.max) : "a number";

    let slider = null;
    const syncSlider = function () {
      if (!slider) return;
      const n = Number(input.value);
      if (input.value !== "" && isFinite(n)) slider.value = String(n);
      slider.setAttribute("aria-valuetext", input.value || "No value");
    };
    if (!integral && hasMin && hasMax) {
      wrap.className += " option-slider";
      slider = el("input", "st-slider");
      slider.type = "range";
      slider.id = input.id;
      slider.max = String(option.max);
      slider.step = "0.01";
      const span = option.max - option.min;
      if (span > 0 && span < 0.01) slider.step = String(span / 100 || span);
      slider.min = String(option.min > 0 && option.min < Number(slider.step) ? Math.min(Number(slider.step), option.max) : option.min);
      input.id += "-value";
      input.setAttribute("aria-label", name + " value");
      slider.addEventListener("input", function () { input.value = slider.value; syncSlider(); });
      input.addEventListener("input", syncSlider);
    }

    let auto = null;
    if (withAuto) {
      const autoLabel = el("label", "option-auto");
      auto = el("input");
      auto.type = "checkbox";
      auto.setAttribute("aria-label", name + ": auto");
      auto.addEventListener("change", function () {
        input.disabled = auto.checked;
        if (slider) slider.disabled = auto.checked;
        if (!auto.checked) input.focus();
      });
      autoLabel.appendChild(auto);
      autoLabel.appendChild(document.createTextNode("auto"));
      wrap.appendChild(autoLabel);
    }
    if (slider) wrap.appendChild(slider);
    wrap.appendChild(input);

    const set = function (v) {
      const isAuto = withAuto && v === "auto";
      if (auto) auto.checked = isAuto;
      input.disabled = isAuto;
      if (slider) slider.disabled = isAuto;
      input.value = typeof v === "number" && isFinite(v) ? String(v) : "";
      syncSlider();
    };
    const read = function () {
      if (auto && auto.checked) return { value: "auto" };
      const text = input.value.trim();
      const n = Number(text);
      if (!text || !isFinite(n)) return { error: name + ": enter a number" + (withAuto ? " or tick auto" : "") };
      if (integral && Math.floor(n) !== n) return { error: name + ": enter a whole number" };
      if ((hasMin && n < option.min) || (hasMax && n > option.max)) {
        return {
          error: name + ": " + (hasMin && hasMax
            ? "from " + num(option.min) + " to " + num(option.max)
            : hasMin ? "at least " + num(option.min) : "at most " + num(option.max)),
        };
      }
      return { value: n };
    };
    set(value);
    return { node: wrap, read: read, set: set };
  }

  function choiceControl(option, value) {
    const choices = Array.isArray(option.choices) ? option.choices : [];
    const labels = Array.isArray(option.choice_labels) && option.choice_labels.length === choices.length
      ? option.choice_labels : null;
    const select = el("select", "st-input");
    select.id = "opt-" + option.name;
    choices.forEach(function (choice, i) {
      const item = el("option", null, labels ? String(labels[i]) : valueText(choice));
      item.value = String(choice);
      if (labels && typeof choice === "number" && String(labels[i]) !== String(choice)) {
        item.title = fmt(choice) + " tokens";
      }
      select.appendChild(item);
    });
    const set = function (v) { select.value = v === undefined || v === null ? "" : String(v); };
    const read = function () {
      const picked = choices.filter(function (choice) { return String(choice) === select.value; });
      return picked.length ? { value: picked[0] } : { error: (option.label || option.name) + ": pick one of the choices" };
    };
    const limit = function (ceiling) {
      let best = null;
      choices.forEach(function (choice, i) {
        const over = typeof choice === "number" && typeof ceiling === "number" && choice > ceiling;
        select.options[i].disabled = over;
        select.options[i].hidden = over;
        if (!over) best = choice;
      });
      const current = choices.filter(function (choice) { return String(choice) === select.value; });
      if (current.length && typeof ceiling === "number" && typeof current[0] === "number" && current[0] > ceiling && best !== null) {
        select.value = String(best);
      }
    };
    set(value);
    return { node: select, read: read, set: set, limit: limit, element: select };
  }

  function devicesControl(option, value) {
    const gpus = hostGpus();
    const most = typeof option.max === "number" ? option.max : 16;
    const wrap = el("div", "option-devices");
    wrap.id = "opt-" + option.name;
    const boxes = [];
    gpus.forEach(function (g) {
      const label = el("label", "option-auto");
      const box = el("input");
      box.type = "checkbox";
      box.value = String(g.index);
      box.addEventListener("change", function () {
        if (most === 1 && box.checked) {
          boxes.forEach(function (b) { if (b !== box) b.checked = false; });
        }
      });
      const mem = g.mem_bytes || g.mem_total || 0;
      label.appendChild(box);
      label.appendChild(document.createTextNode("GPU " + g.index + ": " + (g.name || "GPU") + (mem ? " (" + gb(mem, 0) + " GB)" : "")));
      boxes.push(box);
      wrap.appendChild(label);
    });
    const set = function (v) {
      const picked = typeof v === "string" && v !== "auto" ? v.split(",") : [];
      boxes.forEach(function (b) { b.checked = picked.indexOf(b.value) >= 0; });
    };
    const read = function () {
      if (gpus.length < 2) return { skip: true };
      const picked = boxes.filter(function (b) { return b.checked; }).map(function (b) { return b.value; });
      if (picked.length > most) return { error: (option.label || option.name) + ": at most " + most + (most === 1 ? " GPU" : " GPUs") };
      return { value: picked.length ? picked.join(",") : "auto" };
    };
    set(value);
    return { node: wrap, read: read, set: set, hidden: gpus.length < 2 };
  }

  function optionControl(option, value) {
    switch (option.kind) {
      case "devices": return devicesControl(option, value);
      case "boolean": return switchControl(option, value);
      case "integer": return Array.isArray(option.choices) ? choiceControl(option, value) : numberControl(option, value, true, false);
      case "decimal": return numberControl(option, value, false, false);
      case "choice": return choiceControl(option, value);
      case "integer_or_auto": return numberControl(option, value, true, true);
      case "decimal_or_auto": return numberControl(option, value, false, true);
      default:
        return { node: el("code", "option-fixed", JSON.stringify(value)), read: function () { return { skip: true }; }, set: function () {} };
    }
  }

  // ---------------------------------------------------------------- Card tabs & options
  function showCardTab(name, focus) {
    if (CARD_TABS.indexOf(name) < 0) name = "generation";
    launcher.cardTab = name;
    CARD_TABS.forEach(function (tab) {
      const selected = tab === name;
      const button = $("model-card-tab-" + tab);
      const panel = $("model-card-panel-" + tab);
      if (button) {
        button.setAttribute("aria-selected", selected ? "true" : "false");
        button.tabIndex = selected ? 0 : -1;
      }
      if (panel) panel.hidden = !selected;
    });
    if ($("model-options")) $("model-options").hidden = ["generation", "memory", "speed"].indexOf(name) < 0;
    if (name === "template" && !templateReview.attempted && !templateReview.busy) inspectCardTemplate();
    if (focus && $("model-card-tab-" + name)) $("model-card-tab-" + name).focus();
  }

  function initCardTabs() {
    CARD_TABS.forEach(function (name, index) {
      const button = $("model-card-tab-" + name);
      if (!button) return;
      button.addEventListener("click", function () { showCardTab(name); });
      button.addEventListener("keydown", function (event) {
        let next = index;
        if (event.key === "ArrowRight") next = (index + 1) % CARD_TABS.length;
        else if (event.key === "ArrowLeft") next = (index + CARD_TABS.length - 1) % CARD_TABS.length;
        else if (event.key === "Home") next = 0;
        else if (event.key === "End") next = CARD_TABS.length - 1;
        else return;
        event.preventDefault();
        showCardTab(CARD_TABS[next], true);
      });
    });
  }

  function cardOptionTab(option) {
    if (option.tab === "speed" || option.tab === "memory") return option.tab;
    if (
      option.accuracy_tradeoff === true ||
      option.name.indexOf("switch_") === 0 ||
      ["mtp", "spec", "spec_min_p"].indexOf(option.name) >= 0
    ) {
      return "speed";
    }
    if ([
      "max_context", "kv", "kv_resident", "kv_grow", "expert_cache", "expert_vram",
      "prefill", "chunk", "low_ram", "vram_reserve", "ram_headroom", "gpus",
    ].indexOf(option.name) >= 0) {
      return "memory";
    }
    return "generation";
  }

  function findControl(name) {
    for (let i = 0; i < launcher.controls.length; i += 1) {
      if (launcher.controls[i].option.name === name) return launcher.controls[i];
    }
    return null;
  }

  function buildOptions(card) {
    const box = $("model-options");
    if (!box) return;
    clear(box);
    if (launcher.formFor !== card.name) launcher.cardTab = "generation";
    launcher.formFor = card.name;
    launcher.controls = [];
    launcher.limits = [];

    const panels = {};
    ["generation", "memory", "speed"].forEach(function (name) {
      const panel = el("section", "model-card-panel model-option-grid");
      panel.id = "model-card-panel-" + name;
      panel.setAttribute("role", "tabpanel");
      panel.setAttribute("aria-labelledby", "model-card-tab-" + name);
      panel.tabIndex = 0;
      panels[name] = panel;
      box.appendChild(panel);
    });

    if (card.profile === "inkling2") {
      panels.memory.appendChild(el("p", "muted", "Both CUDA devices are required (40:60 layer split)."));
    }

    let speedGroup = null;
    let speedFields = null;
    let speedStatus = null;
    const updateTradeoffs = function () {
      let active = 0;
      let invalid = 0;
      launcher.controls.forEach(function (c) {
        if (!c.tradeoffStatus) return;
        const result = c.read();
        const changed = !result.error && !result.skip && result.value !== c.option.accuracy_default;
        if (changed) active += 1;
        if (result.error) invalid += 1;
        c.tradeoffStatus.textContent = result.error ? "Check value" : changed ? "May reduce accuracy" : "Accuracy default";
        c.field.classList.toggle("accuracy-tradeoff-active", changed);
      });
      if (speedStatus) {
        speedStatus.textContent = active ? active + " active - May reduce accuracy" : invalid ? "Check values" : "Accuracy defaults";
      }
      const warning = $("model-tradeoff-warning");
      if (warning) {
        warning.hidden = !active && !invalid;
        warning.textContent = active
          ? active + " speed setting(s) may reduce accuracy. Review the Speed tab."
          : invalid ? "Check the invalid settings in the Speed tab." : "";
      }
    };
    launcher.updateTradeoffs = updateTradeoffs;

    const options = Array.isArray(card.options) ? card.options.filter(function (o) {
      return o && typeof o.name === "string" &&
             !(o.name === "mtp" && card.draft && card.draft.kind === "inside" && card.draft.in_file === false);
    }) : [];

    options.forEach(function (option) {
      const tab = cardOptionTab(option);
      const tradeoff = option.accuracy_tradeoff === true;
      const fallback = tradeoff ? option.accuracy_default : option.default;
      const control = optionControl(option, option.value === undefined || option.value === null ? fallback : option.value);
      const field = el("div", "st-field model-option");
      const label = el("label", "st-label");
      label.htmlFor = "opt-" + option.name;
      label.appendChild(document.createTextNode(option.label || option.name));
      const bounds = boundsText(option);
      if (bounds) label.appendChild(el("output", null, bounds));
      field.appendChild(label);
      field.appendChild(control.node);
      if (option.help) field.appendChild(el("span", "muted small", option.help));
      field.hidden = control.hidden === true;

      let tradeoffStatus = null;
      if (tradeoff) {
        if (!speedGroup) {
          speedGroup = el("details", "model-speed-group");
          const summary = el("summary", "model-speed-summary");
          summary.appendChild(el("span", null, "Speed improvements (accuracy tradeoffs)"));
          speedStatus = el("span", "model-speed-status small");
          speedStatus.setAttribute("aria-live", "polite");
          summary.appendChild(speedStatus);
          speedGroup.appendChild(summary);
          speedGroup.appendChild(el(
            "p",
            "model-speed-warning small",
            "May reduce accuracy. These settings can change generated results. Accuracy defaults keep these tradeoffs off. Changes apply the next time this model starts."
          ));
          const resetSpeed = el("button", "st-btn st-btn--secondary st-btn--sm", "Reset speed settings to accuracy defaults");
          resetSpeed.type = "button";
          resetSpeed.addEventListener("click", function () {
            launcher.controls.forEach(function (c) {
              if (c.option.accuracy_tradeoff !== true) return;
              c.field.classList.remove("invalid");
              c.set(c.option.accuracy_default);
            });
            updateTradeoffs();
          });
          speedGroup.appendChild(resetSpeed);
          speedFields = el("div", "model-speed-fields");
          speedGroup.appendChild(speedFields);
        }
        tradeoffStatus = el("span", "model-speed-option-status small");
        field.appendChild(tradeoffStatus);
        ["input", "change", "click"].forEach(function (ev) { field.addEventListener(ev, updateTradeoffs); });
        speedFields.appendChild(field);
      } else {
        panels[tab].appendChild(field);
      }
      launcher.controls.push({
        option: option,
        read: control.read,
        set: function (value) { control.set(value); updateTradeoffs(); },
        field: field,
        tab: tab,
        limit: control.limit,
        element: control.element,
        tradeoffStatus: tradeoffStatus,
      });
    });

    if (speedGroup) panels.speed.appendChild(speedGroup);
    Object.keys(panels).forEach(function (name) {
      if (!launcher.controls.some(function (c) { return c.tab === name && !c.field.hidden; })) {
        panels[name].appendChild(el("p", "muted small", "This model has no settings in this section."));
      }
    });

    launcher.controls.forEach(function (c) {
      if (!c.option.at_most || !c.limit) return;
      const ceiling = findControl(c.option.at_most);
      if (!ceiling || !ceiling.element) return;
      const apply = function () {
        const r = ceiling.read();
        if (r.value !== undefined) c.limit(r.value);
      };
      ceiling.element.addEventListener("change", apply);
      launcher.limits.push(apply);
      apply();
    });

    updateTradeoffs();
    showCardTab(launcher.cardTab);
  }

  function revealModelOption(control) {
    showCardTab(control.tab);
    if (control.tradeoffStatus && control.field.parentNode && control.field.parentNode.parentNode) {
      control.field.parentNode.parentNode.open = true;
    }
    control.field.tabIndex = -1;
    control.field.focus();
  }

  function collectOptions() {
    const values = {};
    const errors = [];
    let firstInvalid = null;
    launcher.controls.forEach(function (c) {
      c.field.classList.remove("invalid");
      const result = c.read();
      if (result.error) {
        errors.push(result.error);
        c.field.classList.add("invalid");
        firstInvalid = firstInvalid || c;
        return;
      }
      if (!result.skip) values[c.option.name] = result.value;
    });
    if (firstInvalid) revealModelOption(firstInvalid);
    return { values: values, error: errors.join("; ") };
  }

  function resetOptions() {
    launcher.controls.forEach(function (c) {
      c.field.classList.remove("invalid");
      c.set(c.option.accuracy_tradeoff === true ? c.option.accuracy_default : c.option.default);
    });
    launcher.limits.forEach(function (apply) { apply(); });
    if (launcher.updateTradeoffs) launcher.updateTradeoffs();
    showStartError("");
  }

  // ---------------------------------------------------------------- Template review
  const templateReview = { name: "", data: null, busy: false, attempted: false, viewing: false, serial: 0 };
  function templateError(message) {
    const box = $("model-template-error");
    if (!box) return;
    box.textContent = message || "";
    box.hidden = !message;
  }
  function templateChoiceSaved(data, mode) {
    return Boolean(data) && data.mode === mode && (
      mode === "frontend" ||
      (data.available === true && data.needs_review !== true && !data.error && /^[a-f0-9]{64}$/i.test(data.sha256 || ""))
    );
  }
  function updateTemplateSave() {
    const d = templateReview.data;
    const modeSel = $("model-template-mode");
    const ack = $("model-template-ack");
    const saveBtn = $("model-template-save");
    if (!modeSel || !ack || !saveBtn) return;
    const embedded = modeSel.value === "embedded";
    const saved = templateChoiceSaved(d, embedded ? "embedded" : "frontend");
    $("model-template-ack-row").hidden = !embedded;
    $("model-template-inspect").hidden = !embedded;
    $("model-template-source-review").hidden = !embedded || !templateReview.viewing;
    ack.disabled = templateReview.busy || (!templateReview.viewing && !saved);
    modeSel.disabled = templateReview.busy;
    $("model-template-inspect").disabled = templateReview.busy;
    $("model-template-frontend").disabled = templateReview.busy;
    saveBtn.textContent = templateReview.busy
      ? "Working..."
      : saved ? "Saved" : embedded ? "Save embedded template" : "Save frontend template";
    saveBtn.disabled = templateReview.busy || saved || !d ||
      (embedded && (d.available !== true || !/^[a-f0-9]{64}$/i.test(d.sha256 || "") || !templateReview.viewing || !ack.checked));
  }
  function changeTemplateMode() {
    if ($("model-template-mode").value !== "embedded") templateReview.viewing = false;
    $("model-template-ack").checked = $("model-template-mode").value === "embedded" &&
      templateChoiceSaved(templateReview.data, "embedded");
    updateTemplateSave();
  }
  function resetTemplateReview(name) {
    if (templateReview.name === name) return;
    templateReview.name = name;
    templateReview.data = null;
    templateReview.busy = false;
    templateReview.attempted = false;
    templateReview.viewing = false;
    templateReview.serial += 1;
    if ($("model-template")) $("model-template").hidden = false;
    if ($("model-template-review")) $("model-template-review").hidden = true;
    if ($("model-template-ack")) $("model-template-ack").checked = false;
    if ($("model-template-status")) $("model-template-status").textContent = "Loading saved template choice...";
    clear($("model-template-source"));
    clear($("model-template-risks"));
    templateError("");
    updateTemplateSave();
  }
  function renderTemplateReview(data) {
    templateReview.data = data;
    // a family whose template is fixed in the server (Inkling 2): say so instead of offering a choice
    $("model-template").hidden = data.fixed === true;
    if (data.fixed === true) {
      $("model-template-status").textContent = typeof data.note === "string" ? data.note : "Built-in template.";
      templateError("");
      return;
    }
    $("model-template-review").hidden = false;
    $("model-template-mode").value = data.mode === "embedded" ? "embedded" : "frontend";
    $("model-template-ack").checked = templateChoiceSaved(data, "embedded");
    $("model-template-hash").textContent = typeof data.sha256 === "string" && data.sha256 ? data.sha256 : "Not available";
    $("model-template-status").textContent =
      "Saved choice: " + (data.mode === "embedded" ? "model's embedded template" : "frontend template") +
      ". Used at the next model start; restart a running model to apply a new choice." +
      (data.available === true ? "" : " No embedded template is available for this card.");
    const source = typeof data.source === "string" ? data.source : "";
    const lines = source.split(/\r?\n/);
    const risks = Array.isArray(data.risks) ? data.risks : [];
    const marked = {};
    clear($("model-template-risks"));
    risks.forEach(function (risk) {
      const first = Math.max(1, Math.floor(Number(risk.line) || 1));
      const last = Math.max(first, Math.floor(Number(risk.end_line) || first));
      const location = first === last ? "Line " + first : "Lines " + first + "-" + last;
      const message = location + ": " + (typeof risk.message === "string" ? risk.message : String(risk.code || "Review this construct"));
      $("model-template-risks").appendChild(el("li", null, message));
      for (let i = first; i <= Math.min(last, lines.length); i += 1) marked[i] = true;
    });
    if (!risks.length) {
      $("model-template-risks").appendChild(el("li", null, "No suspicious constructs reported. This is not a safety guarantee."));
    }
    clear($("model-template-source"));
    lines.forEach(function (text, i) {
      const row = el("div", "template-line" + (marked[i + 1] ? " template-line--risk" : ""));
      row.appendChild(el("span", "template-line__number", String(i + 1)));
      const visible = text.replace(/[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/g, function (c) {
        return "[U+" + ("0000" + c.charCodeAt(0).toString(16).toUpperCase()).slice(-4) + "]";
      });
      row.appendChild(el("code", null, visible));
      $("model-template-source").appendChild(row);
    });
    templateError(
      typeof data.error === "string" && data.error
        ? data.error
        : data.needs_review === true
          ? "The selected template has changed. Review this source again before the next model start, or use the frontend template."
          : ""
    );
    updateTemplateSave();
  }
  async function inspectCardTemplate() {
    const card = findCard(launcher.selected);
    if (!card || templateReview.busy) return;
    resetTemplateReview(card.name);
    templateReview.attempted = true;
    const serial = ++templateReview.serial;
    templateReview.busy = true;
    templateReview.data = null;
    $("model-template-review").hidden = true;
    $("model-template-ack").checked = false;
    templateError("");
    $("model-template-status").textContent = "Reading embedded template...";
    updateTemplateSave();
    const answer = await downloadsAnswer(api("/v1/strata/cards/template", jsonPost({ name: card.name })));
    if (serial !== templateReview.serial) return;
    templateReview.busy = false;
    if (answer.error || !answer.body) {
      templateError(answer.error || "The template could not be read.");
      $("model-template-status").textContent = "Template review unavailable.";
      updateTemplateSave();
      return;
    }
    renderTemplateReview(answer.body);
  }
  async function saveCardTemplate(modeOverride) {
    updateTemplateSave();
    const restore = modeOverride === "frontend";
    if (templateReview.busy || (!restore && $("model-template-save").disabled)) return;
    const name = templateReview.name;
    if (name !== launcher.selected) return;
    const mode = !restore && $("model-template-mode").value === "embedded" ? "embedded" : "frontend";
    const payload = { name: name, mode: mode };
    if (mode === "embedded") {
      payload.sha256 = templateReview.data.sha256;
      payload.acknowledge = true;
    }
    const serial = ++templateReview.serial;
    templateReview.busy = true;
    templateError("");
    updateTemplateSave();
    const answer = await downloadsAnswer(api("/v1/strata/cards/template", jsonPost(payload)));
    if (serial !== templateReview.serial) return;
    templateReview.busy = false;
    if (answer.error) {
      templateError(answer.error);
      updateTemplateSave();
      return;
    }
    await inspectCardTemplate();
    if (templateReview.name === name) {
      $("model-template-status").textContent =
        "Saved: " + (mode === "embedded" ? "model's embedded template" : "frontend template") +
        ". Applies at the next model start. Restart a running model to apply this change.";
    }
  }

  // ---------------------------------------------------------------- Launcher render & actions
  function progressText(d) {
    if (launcherStarting(d)) {
      const seconds = launcher.startedAt ? Math.max(0, Math.round((Date.now() - launcher.startedAt) / 1000)) : 0;
      return "Loading " + (startingName(d) || "the model") + DOT + seconds + " s" + (launcher.vram ? DOT + launcher.vram : "");
    }
    if (d.state === "running" && d.running) return d.running + " is running";
    if (d.state === "failed") return "The last start failed";
    return "No model is running";
  }

  function renderDetail(card, rebuild) {
    const d = launcher.data;
    if ($("model-detail")) $("model-detail").hidden = !card || !d;
    if ($("model-launch-controls")) $("model-launch-controls").hidden = !card || !d;
    if (!card || !d) return;

    $("model-launch-name").textContent = card.name;
    $("model-stop").title = d.running ? "Stop " + d.running : "No model is running";
    resetTemplateReview(card.name);
    $("model-detail-name").textContent = card.name;
    const badgeBox = $("model-detail-state");
    clear(badgeBox);
    badgeBox.appendChild(stateBadge(card.state));
    $("model-detail-profile").textContent = profileText(card.profile);
    const error = card.error || (card.state === "failed" ? (d.error || "The engine stopped before it was ready.") : "");
    $("model-detail-error").textContent = error ? "Needs attention: " + error : "";
    $("model-detail-error").hidden = !error;
    if (rebuild) buildOptions(card);

    const starting = launcherStarting(d);
    const thisRuns = d.state === "running" && d.running === card.name;
    $("model-start").textContent = thisRuns ? "Restart" : "Start";
    $("model-start").disabled = starting || launcher.acting;
    $("model-stop").disabled = !d.running || launcher.acting;
    $("model-defaults").disabled = !launcher.controls.length;

    const pageCard = card.page_card === true;
    $("model-folder").hidden = !pageCard || typeof card.folder !== "string";
    $("model-folder-path").textContent = pageCard && typeof card.folder === "string" ? card.folder : "";
    $("model-folder-change").disabled = launcher.acting || card.state === "starting";

    const draft = pageCard && card.draft && typeof card.draft === "object" ? card.draft : null;
    const inside = draft !== null && draft.kind === "inside";
    const dspark = draft !== null && typeof draft.label === "string";
    $("model-draft").hidden = !draft;
    $("model-draft-label").textContent = dspark ? draft.label : "MTP draft layer";
    let draftText = "";
    if (draft && inside) {
      draftText = draft.in_file === true
        ? (draft.enabled === false ? "In the model file (drafting is switched off on Speed)"
                                  : "In the model file: the card drafts with it (the MTP switch disables it)")
        : "This model file has no MTP draft layer, so the card runs without one";
    } else if (draft && typeof draft.path === "string") {
      draftText = draft.path + (draft.exists === false ? " (missing: the engine cannot draft with it)"
        : draft.enabled === false ? " (drafting is switched off on Speed)" : "");
    } else if (draft) {
      draftText = "None found: the model runs without one";
    }
    $("model-draft-path").textContent = draftText;
    $("model-draft-change").hidden = inside;
    $("model-draft-change").disabled = launcher.acting || card.state === "starting";
    $("model-draft-help").textContent = inside
      ? "This model's draft layer is embedded inside its model file; there is no separate folder to point at."
      : dspark
        ? "The DSpark drafter guesses several tokens ahead; the model checks them in one pass. Choose another drafter file (" +
          (draft.suffixes || []).map(function (s) { return "*" + s; }).join(", ") + "); it applies at the next start."
        : "The model's draft layer guesses tokens ahead for faster answers. Kept somewhere else? Point the card at it.";
    renderCardFiles(pageCard ? card.files : null);

    $("danger-zone").hidden = !pageCard;
    $("model-remove-box").hidden = !pageCard;
    $("model-remove").disabled = launcher.acting || card.state === "starting" || card.state === "calibrating";

    const pinned = card.pinned === true;
    $("model-pin-note").textContent = pinned
      ? "This model is pinned for startup."
      : "Pin this model to start at startup. One model is pinned at a time.";
    $("model-pin").textContent = pinned ? "Unpin" : "Pin";
    $("model-pin").disabled = launcher.acting;

    const inUse = card.state === "running" || card.state === "starting" || d.running === card.name;
    $("model-delete").disabled = inUse || launcher.acting;
    $("model-delete").title = inUse ? "Stop the model first" : "";
    $("model-loading").hidden = !starting;
    $("model-progress").textContent = progressText(d);
    if ($("model-reload-pending")) $("model-reload-pending").hidden = card.reload_pending !== true || starting;
    renderCalibration(card, starting);
  }

  function renderCardFiles(files) {
    const box = $("model-files");
    const list = $("model-files-list");
    if (!box || !list) return;
    const rows = Array.isArray(files) ? files.filter(function (f) { return f && typeof f.path === "string"; }) : [];
    box.hidden = !rows.length;
    clear(list);
    let total = 0;
    rows.forEach(function (f) {
      const item = el("li", "model-files__row");
      item.title = f.path;
      item.appendChild(el("span", "model-files__role", String(f.label || f.role || "File")));
      item.appendChild(el("span", "model-files__name", String(f.name || f.path)));
      const known = typeof f.bytes === "number";
      if (known) total += f.bytes;
      item.appendChild(el("span", "model-files__size" + (f.exists === false ? " msg-error" : ""),
        f.exists === false ? (known ? dgb(f.bytes) + " GB, parts missing" : "missing") : dgb(f.bytes) + " GB"));
      list.appendChild(item);
    });
    $("model-files-total").textContent = rows.length > 1 ? "Together: " + dgb(total) + " GB on disk" : "";
  }

  // ---------------------------------------------------------------- Calibration & Compatibility
  const CAL_STATES = {
    missing: ["", "Not calibrated"],
    fresh: ["st-badge--generating", "Calibrated"],
    stale: ["st-badge--error", "Out of date"],
    settings_changed: ["st-badge--queued", "Settings changed"],
  };
  let calibrationManualFor = "";
  let calibrationReportOpen = {};

  function updateCalibrationControls() {
    const enabled = $("calibration-manual-enabled");
    const fields = $("calibration-manual-fields");
    const workload = $("calibration-workload");
    const customField = $("calibration-custom-field");
    if (!enabled || !fields || !workload || !customField) return;
    const card = findCard(launcher.selected);
    const busy = launcher.acting || launcherStarting(launcher.data) || Boolean(card && card.calibration && card.calibration.running);
    enabled.disabled = busy;
    fields.disabled = busy || !enabled.checked;
    const long = workload.querySelector('option[value="long_context"]');
    if (long) long.disabled = !(card && card.calibration && card.calibration.long_context);
    customField.hidden = workload.value !== "custom";
  }

  function readCalibrationBenchmark() {
    const enabled = $("calibration-manual-enabled");
    if (!enabled || !enabled.checked) return { value: null };
    const mode = $("calibration-mode").value;
    const workload = $("calibration-workload").value;
    const minutes = Number($("calibration-budget").value);
    const label = $("calibration-label").value.trim();
    if (["quick", "thorough"].indexOf(mode) < 0 || ["chat", "long_context", "coding", "tools", "custom"].indexOf(workload) < 0) {
      return { error: "Choose a benchmark mode and workload." };
    }
    if (!isFinite(minutes) || minutes < 1 || minutes > 1440) {
      return { error: "Time budget: enter 1 to 1440 minutes." };
    }
    if (label.length > 64 || /[^\x20-\x7e]/.test(label)) {
      return { error: "Run label: use at most 64 printable ASCII characters." };
    }
    const value = {
      mode: mode,
      workload: workload,
      budget_seconds: Math.round(minutes * 60),
      resume: $("calibration-resume").checked,
      compare_speed: $("calibration-compare").checked,
      label: label,
      memory_probe: $("calibration-memory").checked,
    };
    if (workload === "custom") {
      const prompt = $("calibration-custom").value;
      if (!prompt.trim() || new TextEncoder().encode(prompt).length > 16384) {
        return { error: "Custom workload: enter a prompt of 1 to 16384 UTF-8 bytes." };
      }
      value.custom_prompt = prompt;
    }
    return { value: value };
  }

  function calibrationMetric(value, unit) {
    return typeof value === "number" && isFinite(value) ? fmt(value, 1) + (unit ? " " + unit : "") : "Unavailable";
  }

  function calibrationSettings(value) {
    if (value === undefined || value === null) return "Unavailable";
    return Array.isArray(value) ? value.join("\n") : (typeof value === "object" ? JSON.stringify(value, null, 2) : String(value));
  }

  function calibrationDetails(key, className, title) {
    const details = el("details", className);
    const name = calibrationManualFor;
    details.open = calibrationReportOpen[key] === true;
    details.appendChild(el("summary", null, title));
    details.addEventListener("toggle", function () {
      if (calibrationManualFor === name) calibrationReportOpen[key] = details.open;
    });
    return details;
  }

  function appendCalibrationSummary(parent, summary) {
    const s = summary && typeof summary === "object" ? summary : {};
    const list = el("dl", "calibration-metrics");
    [
      ["Decode", calibrationMetric(s.decode_tok_s, "tok/s")],
      ["Prompt processing", calibrationMetric(s.prompt_tok_s, "tok/s")],
      ["Time to first token", calibrationMetric(s.ttft_ms, "ms")],
      ["Engine restart / load", calibrationMetric(s.load_ms, "ms")],
      ["Cold time to first token", calibrationMetric(s.cold_ttft_ms, "ms")],
      ["Warm time to first token", calibrationMetric(s.warm_ttft_ms, "ms")],
      ["Warm decode", calibrationMetric(s.warm_decode_tok_s, "tok/s")],
      ["Sustained decode", calibrationMetric(s.sustained_decode_tok_s, "tok/s")],
      ["Variation", calibrationMetric(s.variation_pct, "%")],
      ["Greedy prefix match", s.prefix_pass === true ? "Passed" : s.prefix_pass === false ? "Failed" : "Unavailable"],
      ["Workload acceptance", s.quality_pass === true ? "Passed" : s.quality_pass === false ? "Failed" : "Unavailable"],
    ].filter(row => row[1] !== "Unavailable").forEach(function (row) {
      list.appendChild(el("dt", null, row[0]));
      list.appendChild(el("dd", null, row[1]));
    });
    const m = s.memory && typeof s.memory === "object" ? s.memory : {};
    [
      ["Peak RAM used (sampled)", calibrationMetric(typeof m.ram_peak_bytes === "number" ? m.ram_peak_bytes / 1048576 : null, "MiB")],
      ["Peak VRAM used (sampled)", calibrationMetric(typeof m.vram_peak_bytes === "number" ? m.vram_peak_bytes / 1048576 : null, "MiB")],
      ["Free RAM", calibrationMetric(typeof m.ram_free_bytes === "number" ? m.ram_free_bytes / 1048576 : null, "MiB")],
      ["Free VRAM", calibrationMetric(typeof m.vram_free_bytes === "number" ? m.vram_free_bytes / 1048576 : null, "MiB")],
      ["Tested context", calibrationMetric(m.context_tokens, "tokens")],
      ["Target context", calibrationMetric(m.target_context_tokens, "tokens")],
      ["Context coverage", m.coverage === undefined || m.coverage === null ? "Unavailable" : String(m.coverage)],
    ].filter(row => row[1] !== "Unavailable").forEach(function (row) {
      list.appendChild(el("dt", null, row[0]));
      list.appendChild(el("dd", null, row[1]));
    });
    parent.appendChild(list);
  }

  function appendCalibrationNotes(parent, notes) {
    if (!Array.isArray(notes) || !notes.length) return;
    const list = el("ul", "calibration-notes small");
    notes.forEach(function (note) { list.appendChild(el("li", null, String(note))); });
    parent.appendChild(list);
  }

  function appendCalibrationChange(parent, row, settings) {
    parent.appendChild(el("p", "small", "Before: " + calibrationMetric(row.before, "tok/s") +
      ". After: " + calibrationMetric(row.after, "tok/s") + "."));
    if (settings !== undefined) {
      parent.appendChild(el("pre", "calibration-settings small", "Settings\n" + calibrationSettings(settings)));
    }
  }

  function renderCalibrationExperiment(card, experiment) {
    const box = $("model-calibration-experiment");
    if (!box) return;
    clear(box);
    box.hidden = !experiment || typeof experiment !== "object";
    if (box.hidden) return;
    const e = experiment;
    const hasBenchmark = Boolean(e.mode || e.workload || e.summary || e.outcome || e.error);
    box.appendChild(el("h4", null, hasBenchmark ? "Benchmark results" : "Saved calibration results"));
    if (hasBenchmark) {
      const outcomes = {
        applied: "Applied for the next start",
        paused: "Paused - prior calibration retained",
        comparison_complete: "Comparison complete - card unchanged",
        benchmark_complete: "Benchmark complete - no settings tuned",
        not_applied: "No confirmed faster setting - kept current settings",
      };
      box.appendChild(el("p", "small", (e.paused ? "Paused" : "Benchmark") + DOT + String(e.mode || "Unknown mode") + DOT + String(e.workload || "Unknown workload")));
      if (e.outcome) box.appendChild(el("p", "small", outcomes[e.outcome] || "Outcome: " + String(e.outcome)));
      if (Array.isArray(e.trials)) {
        [true, false].forEach(function (on) {
          const rates = e.trials.filter(t => t.settings && t.settings.embedded_mtp === on && t.status === "passed" && typeof t.decode_tok_s === "number").map(t => fmt(t.decode_tok_s, 1));
          if (rates.length) box.appendChild(el("p", "small", "Embedded MTP " + (on ? "on" : "off") + ": " + rates.join(" / ") + " tok/s"));
        });
      }
      if (e.error) {
        const errEl = el("p", "msg-error", String(e.error));
        errEl.setAttribute("role", "alert");
        box.appendChild(errEl);
      }
      if (e.summary && e.summary.reason && e.summary.status !== "passed") {
        box.appendChild(el("p", "msg-error", "Trial stopped: " + String(e.summary.reason)));
      }
      if (e.noisy === true) box.appendChild(el("p", "small", "Noisy measurements: variation was too high for a stable conclusion."));
      const progress = el("p", "small");
      progress.setAttribute("aria-live", "polite");
      progress.textContent = "Completed " + calibrationMetric(e.completed, "") + " of about " + calibrationMetric(e.estimated_trials, "") +
        " trials. Elapsed: " + calibrationMetric(e.elapsed_s, "s") + ". Estimated remaining: " + calibrationMetric(e.remaining_s, "s") + ".";
      box.appendChild(progress);
      if (e.paused) {
        box.appendChild(el("p", "muted small", "Completed trials may be resumed only if their identity still matches. Re-enter the same custom prompt when resuming a custom workload."));
      }
      appendCalibrationNotes(box, e.notes);
      if (e.outcome) {
        appendCalibrationChange(box, e, e.settings);
        box.appendChild(el("p", "small", "Result variation: " + calibrationMetric(e.variation_pct, "%")));
      }
      box.appendChild(el("h5", null, e.outcome === "applied" ? "Selected trial measurements" : "Trial measurements (not automatically applied)"));
      appendCalibrationSummary(box, e.summary);
      if (e.summary) appendCalibrationNotes(box, e.summary.warnings);
      box.appendChild(el("p", "muted small", "Workload acceptance checks cover these benchmark cases; they do not prove general model accuracy. Missing measurements are unavailable, not zero."));
    }
    if (Array.isArray(e.skipped) && e.skipped.length) {
      const skipped = calibrationDetails("skipped", "calibration-result", "Settings not tested");
      e.skipped.forEach(function (row) {
        skipped.appendChild(el("p", "small", String(row.setting || "Setting") + ": " + String(row.reason || "No reason supplied")));
      });
      box.appendChild(skipped);
    }
    if (Array.isArray(e.trials) && e.trials.length) {
      const trials = calibrationDetails("trials", "calibration-result", "Trial details (including failures and competing activity)");
      e.trials.forEach(function (row) {
        const trial = calibrationDetails("trial-" + String(row.number), "calibration-trial",
          "Trial " + String(row.number) + DOT + String(row.stage || "") + DOT + String(row.status || "Unknown status"));
        if (row.reason) trial.appendChild(el("p", "small", String(row.reason)));
        appendCalibrationNotes(trial, row.warnings);
        appendCalibrationSummary(trial, row);
        trial.appendChild(el("pre", "calibration-settings small", calibrationSettings(row.settings)));
        trials.appendChild(trial);
      });
      box.appendChild(trials);
    }
    if (Array.isArray(e.comparison) && e.comparison.length) {
      const comparisons = calibrationDetails("comparison", "calibration-result", "Speed and accuracy comparisons");
      comparisons.appendChild(el("p", "small", "Comparison settings may reduce accuracy. These results do not automatically change the card or select a winner."));
      e.comparison.forEach(function (row) {
        const comparison = el("section", "calibration-trial");
        comparison.appendChild(el("h5", null, String(row.label || row.id || "Comparison") + DOT + String(row.status || "Result")));
        if (row.reason) comparison.appendChild(el("p", "small", String(row.reason)));
        appendCalibrationSummary(comparison, row.summary);
        appendCalibrationChange(comparison, row, row.settings !== undefined ? row.settings : row.summary && row.summary.settings);
        comparisons.appendChild(comparison);
      });
      box.appendChild(comparisons);
    }
    if (Array.isArray(e.history) && e.history.length) {
      const history = calibrationDetails("history", "calibration-result", "Saved results and restore");
      history.appendChild(el("p", "muted small", "Restore selects a prior calibration record. It does not restart a running model."));
      e.history.forEach(function (row) {
        const item = el("section", "calibration-trial");
        item.appendChild(el("h5", null, String(row.label || row.id || "Saved result") + (row.date ? DOT + String(row.date) : "")));
        appendCalibrationChange(item, row, row.settings);
        if (row.reason) item.appendChild(el("p", "small", String(row.reason)));
        const restore = el("button", "st-btn st-btn--secondary st-btn--sm", "Restore this record");
        restore.type = "button";
        restore.disabled = row.applicable !== true || !row.id || launcher.acting || launcherStarting(launcher.data);
        restore.addEventListener("click", function () { return restoreCalibration(card.name, row.id); });
        item.appendChild(restore);
        history.appendChild(item);
      });
      box.appendChild(history);
    }
  }

  async function restoreCalibration(name, id) {
    const card = findCard(name);
    const experiment = card && card.calibration && card.calibration.experiment;
    const row = experiment && Array.isArray(experiment.history) ? experiment.history.filter(function (h) { return h.id === id; })[0] : null;
    if (launcher.selected !== name || launcher.acting || launcherStarting(launcher.data) || !row || row.applicable !== true) return;
    launcher.acting = true;
    renderDetail(card, false);
    const answer = await downloadsAnswer(api("/v1/strata/models/calibrate", jsonPost({ name: name, restore: id })));
    launcher.acting = false;
    if (answer.signedOut) return;
    if (answer.error) {
      showStartError(answer.error);
    } else {
      launcher.formFor = "";
      toast("info", "Calibration record restored", "The running model was not restarted.");
    }
    await refreshLauncher();
  }

  function calibrationText(card, cal) {
    if (cal.running && cal.running.stage === "prompt reading") {
      return "Measuring how this PC reads prompts; duration depends on the model and hardware. The chat is unavailable meanwhile.";
    }
    if (cal.running) {
      const run = cal.running;
      return "Measuring the engine's settings: " + (run.trials > 0 ? "trial " + run.trial + " of up to " + run.trials : "preparing calibration") +
        (run.stage ? " (" + run.stage + ")" : "") +
        (typeof run.best_tok_s === "number" ? DOT + "best so far " + fmt(run.best_tok_s, 1) + " tok/s" : "") +
        (cal.restarts ? ". The engine restarts for each tried setting; chat requests wait until calibration finishes."
                      : ". Runtime settings are tested in the loaded engine; chat requests wait until calibration finishes.");
    }
    if (cal.error) return "The last calibration did not finish: " + cal.error;
    const found = typeof cal.before === "number" && typeof cal.after === "number"
      ? fmt(cal.before, 1) + " tok/s at the baseline, " + fmt(cal.after, 1) + " tok/s " +
        (Array.isArray(cal.args) && cal.args.length ? "with " + cal.args.join(" ") : "(the defaults were retained)")
      : "";
    const latest = cal.latest_attempt && typeof cal.latest_attempt === "object" ? cal.latest_attempt : null;
    const attempt = latest ? " Latest attempt" + (latest.date ? " " + String(latest.date).slice(0, 16).replace("T", " ") : "") +
      (latest.workload ? " (" + String(latest.workload) + ")" : "") + ": " + fmt(latest.after, 1) + " tok/s, " +
      (latest.outcome === "benchmark_complete" ? "benchmark only" : "no confirmed faster setting") + "; the saved calibration is unchanged." : "";
    if (cal.state === "fresh") return "Saved calibration" + (cal.date ? " " + String(cal.date).slice(0, 10) : "") + ": " + found + "." + attempt;
    if (cal.state === "stale") return "This PC, the engine or the model changed since the calibration, so it is not used: calibrate again.";
    if (cal.state === "settings_changed") {
      return "These options differ from the ones it was calibrated at, so it is not used at them: recalibrate" +
        (found ? " (it found " + found + ")" : "") + ".";
    }
    if (card.page_card === true && cal.first_start === true) {
      return "Not calibrated yet: the first start compares engine settings, then serves. Duration depends on the model and hardware.";
    }
    if (typeof cal.about === "string" && cal.about) return cal.about;
    return "Not calibrated: Calibrate measures PCIe share and, with MTP enabled, draft confidence in this engine. It holds the inference queue; selected settings apply on the next model start.";
  }

  function prefillText(card, p) {
    if (!p) {
      return card.page_card === true
        ? "Prompt reading: the first start measures how this PC reads prompts; duration varies."
        : "Prompt reading: not measured yet; Calibrate measures it.";
    }
    if (p.state === "failed") {
      return "Prompt reading: the last measurement did not finish, so the engine reads prompts with its defaults; Calibrate measures again.";
    }
    if (p.state === "stale") {
      return "Prompt reading: this PC, the engine or the model changed since it was measured; the next start measures it again.";
    }
    return "Prompt reading" + (p.date ? " (" + String(p.date).slice(0, 10) + ")" : "") + ": chunks of " + p.chunk + " tokens, " +
      (p.gemm === "hipblaslt" ? "hipBLASLt" : "BLAS") + " matrix products, " + fmt(p.tok_s, 0) + " tok/s (the engine's defaults " +
      fmt(p.default_tok_s, 0) + " tok/s).";
  }

  function renderCalibration(card, starting) {
    const calBox = $("model-calibration");
    if (!calBox) return;
    const cal = card.calibration && typeof card.calibration === "object" ? card.calibration : null;
    calBox.hidden = !cal;
    if (!cal) return;
    if (calibrationManualFor !== card.name) {
      calibrationManualFor = card.name;
      calibrationReportOpen = {};
      $("calibration-manual-enabled").checked = false;
      $("calibration-mode").value = "quick";
      $("calibration-workload").value = "chat";
      $("calibration-budget").value = "30";
      $("calibration-label").value = "";
      $("calibration-custom").value = "";
      $("calibration-resume").checked = false;
      $("calibration-memory").checked = false;
      $("calibration-compare").checked = false;
    }
    const badge = CAL_STATES[cal.running ? "" : cal.state] || ["st-badge--reading", "Calibrating"];
    const box = $("model-calibration-state");
    clear(box);
    box.appendChild(el("span", "st-badge " + badge[0], cal.running ? "Calibrating" : badge[1]));
    $("model-calibration-text").textContent = calibrationText(card, cal);
    const prefill = $("model-calibration-prefill");
    prefill.hidden = !("prefill" in cal);
    prefill.textContent = "prefill" in cal ? prefillText(card, cal.prefill) : "";
    const run = cal.running;
    const report = cal.report && typeof cal.report === "object" && typeof cal.report.file === "string" ? cal.report : null;
    $("model-calibration-report").hidden = !report || Boolean(run);
    $("model-calibration-report-text").textContent = !report ? "" : cal.error
      ? "A report for a bug report was made: what failed and this PC's hardware."
      : "Some trials failed and were left out; a report for a bug report was made.";
    $("model-calibration-progress").hidden = !run;
    $("model-calibration-bar").style.width = run && run.trials ? Math.min(100, (100 * run.trial) / run.trials) + "%" : "0%";
    $("model-calibrate").textContent = cal.state === "missing" ? "Calibrate" : "Recalibrate";
    $("model-calibrate").disabled = Boolean(run) || starting || launcher.acting || cal.supported === false;
    $("model-calibrate").title = cal.supported === false && cal.about ? String(cal.about) : "";
    $("model-calibrate-cancel").hidden = !run;
    $("model-calibration-auto").checked = cal.auto === true;
    $("model-calibration-auto").disabled = true;
    $("model-calibration-auto").title = "Automatic recalibration is not implemented; use Calibrate explicitly.";
    updateCalibrationControls();
    renderCalibrationExperiment(card, cal.experiment);
  }

  async function showCalibrationReport() {
    const card = findCard(launcher.selected);
    if (!card) return;
    const name = card.name;
    let response, text;
    try {
      response = await api("/v1/strata/models/calibrate/report", jsonPost({ name: name }));
      text = await response.text();
    } catch (e) {
      toast("error", "The server did not answer");
      return;
    }
    let d = null;
    try { d = JSON.parse(text); } catch (e) { d = null; }
    if (!response.ok || !d || typeof d.report !== "string" || typeof d.file !== "string") {
      toast("error", (d && d.error && d.error.message) || "The calibration report could not be read");
      return;
    }
    const dialog = $("calibration-report");
    $("calibration-report-file").textContent = "calibration-reports/" + d.file;
    $("calibration-report-text").textContent = d.report;
    $("calibration-report-copy").textContent = "Copy";
    $("calibration-report-copy").onclick = function () {
      if (navigator.clipboard) {
        navigator.clipboard.writeText(d.report).then(function () { $("calibration-report-copy").textContent = "Copied"; });
      }
    };
    $("calibration-report-save").onclick = function () { saveText(d.report, d.file); };
    $("calibration-report-close").onclick = function () { $("calibration-report-text").textContent = ""; dialog.close(); };
    if (typeof dialog.showModal === "function") dialog.showModal();
  }

  async function calibrateModel(thenStart) {
    const start = thenStart === true;
    const d = launcher.data;
    const card = findCard(launcher.selected);
    if (!d || !card || launcher.acting || launcherStarting(d)) return;
    showStartError("");
    const collected = collectOptions();
    if (collected.error) { showStartError(collected.error); return; }
    const benchmark = start ? { value: null } : readCalibrationBenchmark();
    if (benchmark.error) { showStartError(benchmark.error); return; }
    const running = d.running && d.state === "running" ? d.running : "";
    const cal = card.calibration && typeof card.calibration === "object" ? card.calibration : {};
    if (!start && (running || cal.restarts) && !window.confirm(typeof cal.confirm === "string" && cal.confirm ? cal.confirm
      : "Calibrating loads the selected model and blocks the inference queue while PCIe/MTP settings are measured. Selected settings apply on the next model start. Go on?")) return;
    launcher.acting = true;
    renderDetail(card, false);
    const request = { name: card.name, options: collected.values };
    if (start) request.then_start = true;
    if (benchmark.value) request.benchmark = benchmark.value;
    const answer = await downloadsAnswer(api("/v1/strata/models/calibrate", jsonPost(request)));
    launcher.acting = false;
    if (answer.signedOut) return;
    if (answer.error) { showStartError(answer.error); await refreshLauncher(); return; }
    launcher.calibrateThenStart = start ? card.name : "";
    launcher.startedAt = Date.now();
    stopLauncherPoll();
    await pollLauncher();
  }

  async function cancelCalibration() {
    const thenStart = launcher.calibrateThenStart;
    const answer = await downloadsAnswer(api("/v1/strata/models/calibrate/cancel", jsonPost({})));
    if (answer.signedOut) return;
    if (answer.error) { showStartError(answer.error); await refreshLauncher(); return; }
    launcher.calibrateThenStart = "";
    toast("info", "Calibration cancelled", "The prior calibration is unchanged. Completed benchmark trials may be available to resume.");
    await refreshLauncher();
    if (!thenStart) return;
    for (let i = 0; i < 120 && launcherStarting(launcher.data); i += 1) {
      await new Promise(function (resolve) { setTimeout(resolve, 500); });
      await refreshLauncher();
    }
    if (launcher.selected !== thenStart || launcherStarting(launcher.data)) return;
    if (window.confirm(thenStart + ": calibration cancelled. Start it now without calibrating?")) {
      await startModel(true);
    }
  }

  async function setAutoRecalibrate() {
    const card = findCard(launcher.selected);
    if (!card) return;
    const on = $("model-calibration-auto").checked;
    const answer = await downloadsAnswer(api("/v1/strata/models/calibrate/auto", jsonPost({ name: card.name, on: on })));
    if (answer.signedOut) return;
    if (answer.error) showStartError(answer.error);
    await refreshLauncher();
  }

  function saveText(text, name) {
    const link = el("a");
    link.href = URL.createObjectURL(new Blob([text], { type: "text/markdown" }));
    link.download = name;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.setTimeout(function () { URL.revokeObjectURL(link.href); }, 1000);
  }

  const COMPAT_HEADER = "| OS | CPU | GPU Type | VRAM | RAM | Model Family | Pass | Fail | Notes |";
  const COMPAT_NOTES = "strata.compatNotes";
  const COMPAT_PASS = "\u2705";
  const COMPAT_FAIL = "\u274C";
  const FAMILIES = {
    qwen: "Qwen",
    swift: "Swift",
    qwen36: "Qwen3.6",
    gemma4: "Gemma 4",
    glm53: "GLM-5.3",
    raon1: "Raon-1",
    deepseek: "DeepSeek-V4.1",
    minimax: "MiniMax-M3.1",
    flint: "flint",
  };
  const compat = { about: null };

  function compatNotes() {
    const notes = load(COMPAT_NOTES, {});
    return notes && typeof notes === "object" ? notes : {};
  }

  function saveCompatNote(card, text) {
    const all = compatNotes();
    if (text) all[card] = text;
    else delete all[card];
    save(COMPAT_NOTES, all);
  }

  function wholeGb(bytes) {
    return typeof bytes === "number" && bytes > 0 ? Math.round(bytes / 1073741824) + " GB" : "-";
  }

  function compatMachine() {
    const h = (compat.about && compat.about.hardware) || {};
    const gpus = Array.isArray(h.gpus) ? h.gpus : [];
    return {
      os: h.os || "-",
      cpu: h.cpu || "-",
      gpu: gpus.length ? gpus.map(function (g) { return g.name; }).join(" + ") : (h.gpu ? String(h.gpu).split(",")[0] : "-"),
      vram: gpus.length ? gpus.map(function (g) { return wholeGb(g.mem_bytes || g.mem_total); }).join(" + ") : "-",
      ram: wholeGb(h.ram_bytes),
    };
  }

  function compatRows() {
    const d = launcher.data;
    const notes = compatNotes();
    const combined = [];
    const seen = {};
    cardsOf(d).concat(d && Array.isArray(d.calibrated) ? d.calibrated : []).forEach(function (item) {
      if (!item || !item.name) return;
      const key = String(item.name).toLowerCase();
      if (seen[key]) return;
      seen[key] = true;
      combined.push(item);
    });
    return combined.map(function (card) {
      const cal = card.calibration && typeof card.calibration === "object" ? card.calibration : null;
      if (!cal) return null;
      const failed = typeof cal.error === "string" && cal.error !== "";
      const measured = typeof cal.after === "number" && typeof cal.before === "number";
      if (!failed && !measured) return null;
      const speed = measured
        ? fmt(cal.after, 1) + " tok/s after calibration" + (cal.date ? " (" + String(cal.date).slice(0, 10) + ")" : "") +
          ", " + fmt(cal.before, 1) + " tok/s with the engine's defaults" +
          (Array.isArray(cal.args) && cal.args.length ? ", kept " + cal.args.join(" ") : "")
        : "";
      const auto = failed
        ? "Calibration failed: " + cal.error.replace(/ \(see the server log\)$/, "") +
          (cal.report && cal.report.file ? " (report: " + cal.report.file + ")" : "") +
          (speed ? "; earlier " + speed : "")
        : speed;
      return {
        card: card.name,
        family: (FAMILIES[card.profile] || card.profile || "") + ": " + card.name,
        pass: !failed,
        auto: auto,
        note: typeof notes[card.name] === "string" ? notes[card.name] : "",
      };
    }).filter(function (row) { return Boolean(row); });
  }

  function compatCell(text) {
    return String(text).replace(/\|/g, "\\|").replace(/[\r\n]+/g, " ");
  }

  function compatMarkdown() {
    const m = compatMachine();
    const lines = [COMPAT_HEADER, "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"];
    compatRows().forEach(function (row) {
      const notes = row.auto + (row.note ? ". " + row.note : "");
      lines.push("| " + [m.os, m.cpu, m.gpu, m.vram, m.ram, row.family, row.pass ? COMPAT_PASS : "", row.pass ? "" : COMPAT_FAIL, notes]
        .map(compatCell).join(" | ") + " |");
    });
    const b = compat.about && compat.about.build;
    return lines.join("\n") + "\n" + (b ? "\nM-Strata build " + (b.commit || "-") + " (" + (b.built || "-") + "), GPU targets " +
      (b.cuda_arch || "-") + ".\n" : "");
  }

  async function refreshCompat() {
    if (!launcher.data) await refreshLauncher();
    let d = null;
    try {
      const response = await api("/v1/strata/about");
      if (response && response.ok) d = JSON.parse(await response.text());
    } catch (e) { d = null; }
    compat.about = d;
    renderCompat();
  }

  function renderCompat() {
    const table = $("compat-table");
    if (!table) return;
    clear(table);
    const rows = compatRows();
    const m = compatMachine();
    if ($("compat-empty")) $("compat-empty").hidden = rows.length > 0;
    table.hidden = !rows.length;
    if ($("compat-result")) $("compat-result").textContent = "";
    const b = compat.about && compat.about.build;
    if ($("compat-build")) {
      $("compat-build").textContent = b ? "M-Strata build " + (b.commit || "-") + " (" + (b.built || "-") + "), GPU targets " + (b.cuda_arch || "-") + "." : "";
    }
    if (!rows.length) return;
    const labels = COMPAT_HEADER.split("|").map(function (c) { return c.trim(); }).filter(function (c) { return Boolean(c); });
    const head = el("tr");
    labels.forEach(function (label) { head.appendChild(el("th", null, label)); });
    const thead = el("thead");
    thead.appendChild(head);
    table.appendChild(thead);
    const tbody = el("tbody");
    rows.forEach(function (row) {
      const tr = el("tr");
      const cells = [m.os, m.cpu, m.gpu, m.vram, m.ram, row.family, row.pass ? COMPAT_PASS : "", row.pass ? "" : COMPAT_FAIL];
      cells.forEach(function (text, i) {
        const td = el("td", i === 6 || i === 7 ? "compat-mark" : null, text);
        td.setAttribute("data-label", labels[i]);
        tr.appendChild(td);
      });
      const notes = el("td", "compat-notes");
      notes.setAttribute("data-label", labels[8]);
      notes.appendChild(el("div", null, row.auto));
      const input = el("input", "st-input");
      input.type = "text";
      input.value = row.note;
      input.placeholder = "Your notes (kept for this tab)";
      input.setAttribute("aria-label", "Your notes for " + row.card);
      input.addEventListener("input", function () { saveCompatNote(row.card, input.value.trim()); });
      notes.appendChild(input);
      tr.appendChild(notes);
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
  }

  function copyCompat(then) {
    if (!navigator.clipboard) {
      if ($("compat-result")) $("compat-result").textContent = "This browser cannot copy here: use Save.";
      return;
    }
    navigator.clipboard.writeText(compatMarkdown()).then(
      function () { if ($("compat-result")) $("compat-result").textContent = then; },
      function () { if ($("compat-result")) $("compat-result").textContent = "The table could not be copied: use Save."; }
    );
  }

  function renderStartup() {
    const box = $("startup-settings");
    const d = launcher.data;
    if (!box) return;
    box.hidden = !launcher.enabled || !d;
    if (box.hidden) return;
    const select = $("startup-card");
    if (!select || document.activeElement === select) return;
    const cards = cardsOf(d);
    let pinned = "";
    cards.forEach(function (card) { if (card.pinned === true) pinned = card.name; });
    clear(select);
    const none = el("option", "", "None: do not pin a startup model");
    none.value = "";
    select.appendChild(none);
    cards.forEach(function (card) {
      const option = el("option", "", card.name);
      option.value = card.name;
      select.appendChild(option);
    });
    select.value = pinned;
  }

  async function saveStartup() {
    const name = $("startup-card").value;
    const box = $("startup-error");
    if (box) box.hidden = true;
    const answer = await downloadsAnswer(api("/v1/strata/models/pin", jsonPost({ name: name === "" ? null : name })));
    if (answer.error) {
      if (box) {
        box.textContent = answer.error;
        box.hidden = false;
      }
      return;
    }
    toast("success", name === "" ? "Startup pin cleared" : name + " pinned for startup", "");
    await refreshLauncher();
  }

  function renderModels(rebuild) {
    const d = launcher.data;
    if (!d) return;
    const cards = cardsOf(d);
    const running = cards.filter(function (card) { return card.name === d.running; });
    const rest = cards.filter(function (card) { return card.name !== d.running; });
    const list = $("model-list");
    if (!list) return;
    clear(list);
    if ($("models-empty")) $("models-empty").hidden = cards.length > 0;
    running.concat(rest).forEach(function (card) {
      const row = el("button", "model-row");
      row.type = "button";
      row.setAttribute("aria-pressed", card.name === launcher.selected ? "true" : "false");
      const text = el("span", "model-row__text");
      text.appendChild(el("span", "model-row__name", card.display_name && card.display_name !== card.name ? card.display_name + " (" + card.name + ")" : card.name));
      text.appendChild(el("span", "muted small", profileText(card.profile) + (card.pinned === true ? DOT + "pinned" : "")));
      row.appendChild(text);
      row.appendChild(stateBadge(card.state));
      row.addEventListener("click", function () {
        const changed = launcher.selected !== card.name;
        if (changed) showStartError("");
        launcher.selected = card.name;
        renderModels(changed);
      });
      list.appendChild(row);
    });
    renderDetail(findCard(launcher.selected), rebuild || launcher.formFor !== launcher.selected);
    renderStartup();
  }

  function setLauncherEnabled(on) {
    launcher.enabled = on;
    if ($("local-models")) $("local-models").hidden = !on;
    if ($("models-subtab-download")) $("models-subtab-download").hidden = !on && !downloads.enabled;
    if (on) return;
    launcher.data = null;
    if ($("startup-settings")) $("startup-settings").hidden = true;
    stopLauncherPoll();
  }

  function applyLauncher(parsed) {
    const wasStarting = launcherStarting(launcher.data) || launcher.startedAt > 0;
    launcher.data = parsed;
    setLauncherEnabled(true);
    const starting = launcherStarting(parsed);
    if (starting && !launcher.startedAt) launcher.startedAt = Date.now();
    if (!findCard(launcher.selected)) {
      const cards = cardsOf(parsed);
      launcher.selected = parsed.running && findCard(parsed.running) ? parsed.running : (cards.length ? cards[0].name : "");
    }
    renderModels(false);
    if (starting) {
      if (!launcher.timer) launcher.timer = window.setTimeout(pollLauncher, 2000);
      return;
    }
    if (!wasStarting) return;
    launcher.startedAt = 0;
    launcher.vram = "";
    const failed = cardsOf(parsed).filter(function (card) { return card.state === "failed"; });
    if (parsed.state === "running" && parsed.running) {
      toast("success", parsed.running + " is running");
      syncHostApp();
    } else if (parsed.state === "failed" || failed.length) {
      toast("error", "The model did not start", (failed.length && failed[0].error) || parsed.error || "");
      syncHostApp();
    }
  }

  async function refreshLauncher() {
    let response, text;
    try {
      response = await api("/v1/strata/models");
      text = await response.text();
    } catch (e) {
      return;
    }
    if (response.status === 404) { setLauncherEnabled(false); return; }
    if (!response.ok) return;
    let parsed;
    try { parsed = JSON.parse(text); } catch (e) { return; }
    if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.data)) return;
    applyLauncher(parsed);
  }

  async function sampleVram() {
    if (launcher.metricsOff) return;
    try {
      const response = await api("/metrics");
      const text = await response.text();
      if (response.status === 404) { launcher.metricsOff = true; return; }
      if (!response.ok) return;
      const hw = (JSON.parse(text) || {}).hardware || {};
      launcher.vram = hw.gpu_mem_total ? "GPU memory " + gb(hw.gpu_mem_used) + " / " + gb(hw.gpu_mem_total, 0) + " GB" : "";
    } catch (e) {
      /* optional metric */
    }
  }

  async function pollLauncher() {
    launcher.timer = null;
    if (launcherStarting(launcher.data)) await sampleVram();
    await refreshLauncher();
    if (launcher.enabled && launcherStarting(launcher.data) && !launcher.timer) {
      launcher.timer = window.setTimeout(pollLauncher, 2000);
    }
  }
  function stopLauncherPoll() {
    if (launcher.timer) {
      window.clearTimeout(launcher.timer);
      launcher.timer = null;
    }
  }

  function showStartError(text) {
    const box = $("model-start-error");
    if (!box) return;
    box.textContent = text;
    box.hidden = !text;
  }

  function refusal(status, body) {
    let parsed = null;
    try { parsed = JSON.parse(body); } catch (e) { parsed = null; }
    if (!parsed || !parsed.error) return { text: "HTTP " + status, param: "" };
    const param = typeof parsed.error.param === "string" ? parsed.error.param : "";
    const control = param ? findControl(param) : null;
    let text = parsed.error.message || "HTTP " + status;
    if (param) text += " (option: " + (control ? control.option.label || param : param) + ")";
    if (parsed.error.code) text += " [" + parsed.error.code + "]";
    return { text: text, param: param };
  }

  async function startModel() {
    const d = launcher.data;
    const card = findCard(launcher.selected);
    if (!d || !card || launcher.acting || launcherStarting(d)) return;
    showStartError("");
    const collected = collectOptions();
    if (collected.error) { showStartError(collected.error); return; }

    const running = d.running && d.state === "running" ? d.running : "";
    if (running) {
      const question = running === card.name
        ? "Restart " + card.name + " with these options? Active chat generation is interrupted."
        : "Stop " + running + " and start " + card.name + "?";
      if (!window.confirm(question)) return;
    }

    launcher.acting = true;
    renderDetail(card, false);
    let response, text;
    try {
      response = await api("/v1/strata/models/start", jsonPost({ name: card.name, options: collected.values }));
      text = await response.text();
    } catch (e) {
      launcher.acting = false;
      renderDetail(card, false);
      showStartError("Cannot reach the server: " + (e && e.message ? e.message : e));
      return;
    }
    launcher.acting = false;
    if (!response.ok) {
      const refused = refusal(response.status, text);
      const bad = refused.param ? findControl(refused.param) : null;
      if (bad) {
        bad.field.classList.add("invalid");
        revealModelOption(bad);
      }
      showStartError(refused.text);
      await refreshLauncher();
      return;
    }
    launcher.startedAt = Date.now();
    launcher.vram = "";
    launcher.formFor = "";
    stopLauncherPoll();
    await pollLauncher();
    syncHostApp();
  }

  async function stopModel() {
    const d = launcher.data;
    if (!d || !d.running || launcher.acting) return;
    showStartError("");
    launcher.acting = true;
    renderModels(false);
    let response, text;
    try {
      // KeeFerence's Handler._own_page requires Content-Type: application/json on every POST.
      response = await api("/v1/strata/models/stop", jsonPost({}));
      text = await response.text();
    } catch (e) {
      launcher.acting = false;
      renderModels(false);
      showStartError("Cannot reach the server: " + (e && e.message ? e.message : e));
      return;
    }
    launcher.acting = false;
    if (!response.ok) showStartError(refusal(response.status, text).text);
    else toast("info", "Model stopped");
    await refreshLauncher();
    syncHostApp();
  }

  // ---------------------------------------------------------------- Downloads
  const DL_FAMILIES = [
    ["qwen", "Qwen3.8-Flash-Next"],
    ["unsloth", "Qwen3.8-Flash-Next (Unsloth)"],
    ["gyro", "Qwen3.8-Flash-Next (Gyro)"],
    ["coder", "Qwen3.8-Flash-Next Coder"],
    ["qwen36", "Qwen3.6-35B-A3B"],
    ["swift", "Swift 1.5"],
    ["glm53", "GLM-5.3-Flash (Project Maya)"],
    ["deepseek", "DeepSeek-V4.1-Flash (Project Maya)"],
    ["minimax", "MiniMax-M3.1-Flash (Project Maya; MiniMax Community License)"],
    ["gemma4", "Gemma 4 (Google)"],
    ["flint", "flint (RecursiveSI)"],
    ["raon1", "Raon-1-mini (KRAFTON)"],
    ["inkling2", "Inkling 2 Mini"],
    ["inkling-xq", "Inkling 2 Mini XQ (Xolotl)"],
    ["custom", "Your downloads"],
  ];
  const DL_STATES = {
    available: ["", "Available"],
    queued: ["st-badge--queued", "Queued"],
    downloading: ["st-badge--reading", "Downloading"],
    verifying: ["st-badge--reading", "Verifying"],
    preparing: ["st-badge--reading", "Preparing"],
    ready: ["st-badge--generating", "Ready"],
    installed: ["st-badge--generating", "Downloaded"],
    failed: ["st-badge--error", "Failed"],
    cancelled: ["st-badge--queued", "Cancelled"],
    paused: ["st-badge--queued", "Paused"],
  };
  const DL_ACTIVE = ["queued", "downloading", "verifying", "preparing"];
  const DL_STARTABLE = ["available", "failed", "cancelled"];
  const DL_CANCELLABLE = ["queued", "downloading", "paused"];
  const DL_HAVE = {
    downloaded: ["st-badge--generating", "Downloaded"],
    local: ["st-badge--reading", "Locally provided"],
    other: ["st-badge--queued", "Other version on this PC"],
  };
  const DL_OPEN_SLOT = "strata.downloads.open";
  const HF_LINK = /^(?:https:\/\/huggingface\.co\/|(?:hf\s+download\s+)?hf:\/\/)/;
  const GGUF_FILE = /\.gguf$/i;

  function readOpenGroups() {
    const open = Object.create(null);
    const saved = load(DL_OPEN_SLOT, null);
    if (saved && typeof saved === "object" && !Array.isArray(saved)) {
      Object.keys(saved).forEach(function (key) { if (saved[key] === true) open[key] = true; });
    }
    return open;
  }

  const downloads = {
    enabled: false,
    data: null,
    timer: null,
    acting: false,
    errors: Object.create(null),
    states: Object.create(null),
    confirm: null,
    folder: "",
    folderFree: null,
    folderTotal: null,
    folderVolume: "",
    vision: Object.create(null),
    mtp: Object.create(null),
    engine: Object.create(null),
    variant: Object.create(null),
    makeCard: Object.create(null),
    open: readOpenGroups(),
    closedHere: Object.create(null),
    openHere: Object.create(null),
    wanted: Object.create(null),
    justAdded: "",
  };

  function oneOf(list, value) { return list.indexOf(value) >= 0; }
  function dlCards(d) {
    return d && Array.isArray(d.data)
      ? d.data.filter(function (card) { return card && typeof card.id === "string" && typeof card.name === "string"; })
      : [];
  }
  function downloadsActive(d) {
    return dlCards(d).some(function (card) { return oneOf(DL_ACTIVE, card.state); });
  }
  function freeBytes() {
    if (downloads.folder) return typeof downloads.folderFree === "number" ? downloads.folderFree : null;
    const disk = downloads.data && downloads.data.disk;
    return disk && typeof disk.free_bytes === "number" && Number(disk.total_bytes) > 0 ? disk.free_bytes : null;
  }
  function withFolder(payload) {
    if (downloads.folder) payload.folder = downloads.folder;
    return payload;
  }
  function lacksRoom(card) {
    if (card.state === "installed") return false;
    if (!downloads.folder) return card.fits === false;
    const free = freeBytes();
    return free !== null && typeof card.needed_bytes === "number" && card.needed_bytes > free;
  }
  function haveOf(card) {
    if (card.have === "downloaded" || card.have === "local") return card.have;
    if (card.have !== undefined && card.have !== "") return null;
    if (card.have === "") return null;
    return card.state === "ready" || card.state === "installed" ? "downloaded" : null;
  }
  function onThisPc(card) {
    const have = haveOf(card);
    return have !== null && !oneOf(DL_ACTIVE, card.state) && card.state !== "paused" ? have : null;
  }
  function otherVersion(card) {
    return card.have === "other" && !oneOf(DL_ACTIVE, card.state) && card.state !== "paused";
  }
  function haveBadge(have) {
    const badge = DL_HAVE[have];
    return el("span", "st-badge " + badge[0], badge[1]);
  }
  function folderKey(path) {
    let text = String(path || "");
    if (/^[A-Za-z]:/.test(text)) text = text.replace(/\//g, "\\").toLowerCase();
    while (text.length > 1 && /[\\/]$/.test(text) && !/^[a-z]:\\$/.test(text)) text = text.slice(0, -1);
    return text;
  }
  function sameFolder(a, b) { return folderKey(a) === folderKey(b); }
  function under(path, root) {
    const p = folderKey(path);
    const r = folderKey(root);
    if (p.indexOf(r) !== 0) return false;
    const rest = p.slice(r.length);
    return rest === "" || /[\\/]$/.test(r) || rest.charAt(0) === "/" || rest.charAt(0) === "\\";
  }

  async function lookupVolume(folder) {
    const answer = await downloadsAnswer(api("/v1/strata/folders", jsonPost({})));
    if (answer.error || downloads.folder !== folder) return;
    const volumes = answer.body && Array.isArray(answer.body.volumes) ? answer.body.volumes : [];
    let best = null;
    volumes.forEach(function (v) {
      if (v && typeof v.path === "string" && v.path && under(folder, v.path) && (!best || v.path.length > best.path.length)) {
        best = v;
      }
    });
    if (!best) return;
    downloads.folderVolume = best.path + (best.label ? " (" + String(best.label) + ")" : "");
    downloads.folderTotal = typeof best.total_bytes === "number" ? best.total_bytes : null;
    renderDownloads();
  }

  async function chooseDestination() {
    const picked = await pickFolder(
      "Where downloads go",
      "Pick a drive and a folder for the model files, or make a new folder there. Free space is checked before anything downloads.",
      "folder",
      downloads.folder
    );
    if (!picked || !picked.folder) return;
    downloads.folder = picked.folder;
    downloads.folderFree = typeof picked.free === "number" ? picked.free : null;
    downloads.folderTotal = null;
    downloads.folderVolume = "";
    renderDownloads();
    lookupVolume(picked.folder);
  }
  function useDefaultDestination() {
    downloads.folder = "";
    downloads.folderFree = null;
    downloads.folderTotal = null;
    downloads.folderVolume = "";
    renderDownloads();
    if ($("downloads-dest-change")) $("downloads-dest-change").focus();
  }

  function middleChip(node, path) {
    clear(node);
    let end = path.length;
    while (end > 1 && /[\\/]/.test(path.charAt(end - 1))) end -= 1;
    const cut = Math.max(path.lastIndexOf("\\", end - 1), path.lastIndexOf("/", end - 1));
    const tail = cut > 0 && cut < end - 1 ? path.slice(cut) : "";
    node.appendChild(el("span", "dl-dest__path-head", tail ? path.slice(0, cut) : path));
    if (tail) node.appendChild(el("span", "dl-dest__path-tail", tail));
    node.title = path;
  }
  function destinationDrive() {
    const disk = downloads.data && downloads.data.disk;
    if (!downloads.folder) return disk && disk.root ? String(disk.root) : "-";
    if (downloads.folderVolume) return downloads.folderVolume;
    const letter = /^([A-Za-z]:)/.exec(downloads.folder);
    return letter ? letter[1].toUpperCase() : "This PC";
  }
  function destinationShort() {
    const free = freeBytes();
    if (free === null) return null;
    const disk = downloads.data && downloads.data.disk;
    const here = downloads.folder || (disk && typeof disk.folder === "string" ? disk.folder : "");
    const pending = dlCards(downloads.data).filter(function (card) {
      return oneOf(DL_CANCELLABLE, card.state) && sameFolder(card.folder, here);
    }).map(function (card) { return { name: card.name, bytes: Number(card.needed_bytes) || 0 }; });
    const offer = downloads.confirm && downloads.confirm.data;
    if (offer) pending.push({ name: offer.name ? String(offer.name) : "the pasted link", bytes: Number(offer.needed_bytes) || 0 });
    let largest = null;
    pending.forEach(function (item) { if (!largest || item.bytes > largest.bytes) largest = item; });
    return largest && largest.bytes > free ? largest : null;
  }

  function renderDestination() {
    const d = downloads.data;
    if (!d || !$("downloads-dest")) return;
    const disk = d.disk || null;
    const box = $("downloads-dest");
    const picked = downloads.folder !== "";
    const path = picked ? downloads.folder : (disk && typeof disk.folder === "string" ? disk.folder : "");
    $("downloads-dest-drive").textContent = destinationDrive();
    middleChip($("downloads-dest-path"), path || "the server's downloads folder");
    $("downloads-dest-default").textContent = picked
      ? "Picked on this page (the server's own downloads folder is the default)"
      : "The server's downloads folder (default)";
    $("downloads-dest-reset").hidden = !picked;

    const line = $("downloads-disk");
    const free = freeBytes();
    const total = picked ? downloads.folderTotal : (disk && typeof disk.total_bytes === "number" ? disk.total_bytes : null);
    if (picked) {
      line.textContent = "Free space there: " + (typeof downloads.folderFree === "number" ? dgb(downloads.folderFree) + " GB" : "-") +
                         (typeof total === "number" && total > 0 ? " of " + dgb(total) + " GB" : "");
      line.hidden = false;
    } else if (disk && typeof disk.free_bytes === "number" && typeof disk.total_bytes === "number") {
      const root = String(disk.root || "the downloads drive");
      line.textContent = "Free space on " + root + (/:$/.test(root) ? " " : ": ") + dgb(disk.free_bytes) + " GB of " + dgb(disk.total_bytes) + " GB";
      line.hidden = false;
    } else {
      line.hidden = true;
    }

    const short = destinationShort();
    const gauge = $("downloads-dest-gauge");
    const known = free !== null && typeof total === "number" && total > 0;
    gauge.hidden = !known;
    if (known) {
      const used = Math.max(0, Math.min(100, Math.round((100 * (total - free)) / total)));
      $("downloads-dest-gauge-bar").style.width = used + "%";
      gauge.setAttribute("aria-valuenow", String(used));
      gauge.setAttribute("aria-valuetext", dgb(total - free) + " GB used, " + dgb(free) + " GB free of " + dgb(total) + " GB");
      const tone = short ? "danger" : used >= 90 ? "warn" : "";
      if (tone) gauge.setAttribute("data-tone", tone); else gauge.removeAttribute("data-tone");
    }
    const warn = $("downloads-dest-warn");
    warn.textContent = short ? "Not enough room for " + short.name + ": " + dgb(short.bytes) + " GB needed, " + dgb(free) + " GB free" : "";
    warn.hidden = !short;
    box.setAttribute("data-short", short ? "true" : "false");
  }

  function saveOpenGroups() { save(DL_OPEN_SLOT, downloads.open); }
  function groupWantsOpen(members) {
    return members.some(function (card) {
      return oneOf(DL_ACTIVE, card.state) || card.state === "paused" || (card.state === "failed" && onThisPc(card) === null) ||
             card.id === downloads.justAdded;
    });
  }
  function groupOpen(key, members) {
    const wants = groupWantsOpen(members);
    const added = members.some(function (card) { return card.id === downloads.justAdded; });
    if (wants && (!downloads.wanted[key] || added)) {
      delete downloads.closedHere[key];
      downloads.openHere[key] = true;
    }
    if (added) downloads.justAdded = "";
    downloads.wanted[key] = wants;
    if (downloads.closedHere[key]) return false;
    return downloads.open[key] === true || downloads.openHere[key] === true;
  }
  function setGroupOpen(key, open) {
    if (open) {
      downloads.open[key] = true;
      delete downloads.closedHere[key];
    } else {
      delete downloads.open[key];
      delete downloads.openHere[key];
      downloads.closedHere[key] = true;
    }
    saveOpenGroups();
  }
  function groupSummary(members) {
    const count = function (test) { return members.filter(test).length; };
    const parts = [fmt(members.length) + (members.length === 1 ? " model" : " models")];
    const running = count(function (card) { return card.state === "downloading" || card.state === "verifying" || card.state === "preparing"; });
    const queued = count(function (card) { return card.state === "queued"; });
    const paused = count(function (card) { return card.state === "paused"; });
    const failed = count(function (card) { return card.state === "failed"; });
    const here = count(function (card) { return onThisPc(card) !== null; });
    if (running) parts.push(fmt(running) + " downloading");
    if (queued) parts.push(fmt(queued) + " queued");
    if (paused) parts.push(fmt(paused) + " paused");
    if (failed) parts.push(fmt(failed) + " failed");
    if (here) parts.push(fmt(here) + " on this PC");
    return parts.join(DOT);
  }

  function noRoomText(needed) {
    const free = freeBytes();
    return "Insufficient disk space: " + dgb(needed) + " GB needed, " + (free === null ? "-" : dgb(free)) + " GB free";
  }
  function dlBadge(name) {
    const badge = Object.prototype.hasOwnProperty.call(DL_STATES, name) ? DL_STATES[name] : ["", String(name || "-")];
    return el("span", "st-badge " + badge[0], badge[1]);
  }
  function transferFigures(card, active) {
    if (typeof card.total === "number" && card.total > 0) return { done: Number(card.bytes) || 0, total: card.total };
    if (active && typeof active.total === "number" && active.total > 0) return { done: Number(active.bytes) || 0, total: active.total };
    return { done: 0, total: Number(card.size_bytes) || 0 };
  }
  function transferText(figures, active) {
    const pct = figures.total > 0 ? Math.min(100, Math.floor((100 * figures.done) / figures.total)) : 0;
    const parts = [dgb(figures.done) + " of " + dgb(figures.total) + " GB (" + pct + "%)"];
    if (active && typeof active.rate_bps === "number" && active.rate_bps > 0) parts.push(fmt(active.rate_bps / 1e6, 1) + " MB/s");
    if (active && typeof active.eta_s === "number" && isFinite(active.eta_s) && active.eta_s >= 0) parts.push("ETA " + clock(active.eta_s));
    return parts.join(DOT);
  }
  function wantsVision(card) {
    if (Object.prototype.hasOwnProperty.call(downloads.vision, card.id)) return downloads.vision[card.id] === true;
    return card.vision === true;
  }

  function wantsMtp(card) {
    if (Object.prototype.hasOwnProperty.call(downloads.mtp, card.id)) return downloads.mtp[card.id] === true;
    return card.mtp === true;
  }

  function wantsCard(card) {
    if (!card.runnable) return false;
    if (Object.prototype.hasOwnProperty.call(downloads.makeCard, card.id)) return downloads.makeCard[card.id] === true;
    return card.make_card !== false;
  }

  // A model several engines run (Inkling 2 Mini): one card, the chosen engine x quantization is what it shows and downloads.
  function variantView(row) {
    if (!Array.isArray(row.variants) || !row.variants.length) return row;
    const pick = function (id) { return row.variants.find(function (v) { return v && v.id === id; }); };
    const v = pick(downloads.variant[row.id]) || pick(row.variant) || row.variants[0];
    return Object.assign({}, row, v, { row: row.id, name: row.name, about: row.about, variants: row.variants });
  }

  function variantPickers(card) {
    const wrap = el("div", "dl-card__variant");
    const engineLabel = el("label", "option-auto dl-card__vision");
    engineLabel.appendChild(document.createTextNode("Engine "));
    const engineSel = el("select", "st-input");
    engineSel.id = "dl-engine-" + card.row;
    (card.engines || []).forEach(function (e) {
      const option = el("option", null, String(e.label || e.id) + (e.available ? "" : " (not set up on this PC)"));
      option.value = e.id;
      engineSel.appendChild(option);
    });
    engineSel.value = card.engine;
    engineSel.disabled = downloads.acting;
    engineSel.addEventListener("change", function () {
      const same = card.variants.find(function (v) { return v.engine === engineSel.value && v.quant === card.quant; });
      const next = same || card.variants.find(function (v) { return v.engine === engineSel.value && v.verified; }) ||
        card.variants.find(function (v) { return v.engine === engineSel.value; });
      if (next) downloads.variant[card.row] = next.id;
      renderDownloads();
    });
    engineLabel.appendChild(engineSel);
    wrap.appendChild(engineLabel);

    const quantLabel = el("label", "option-auto dl-card__vision");
    quantLabel.appendChild(document.createTextNode("Quantization "));
    const quantSel = el("select", "st-input");
    quantSel.id = "dl-quant-" + card.row;
    const mine = card.variants.filter(function (v) { return v.engine === card.engine; });
    mine.forEach(function (v) {
      const bits = [String(v.quant), dgb(v.size_bytes) + " GB"];
      if (v.have_card) bits.push("its card: " + v.have_card);
      else if (v.state === "installed") bits.push("on this PC");
      if (!v.verified) bits.push("untested here");
      const option = el("option", null, bits.join(DOT));
      option.value = v.id;
      quantSel.appendChild(option);
    });
    quantSel.value = card.id;
    quantSel.disabled = downloads.acting || mine.length < 2;
    if (mine.length < 2) quantSel.title = "This engine reads only this quantization";
    quantSel.addEventListener("change", function () { downloads.variant[card.row] = quantSel.value; renderDownloads(); });
    quantLabel.appendChild(quantSel);
    wrap.appendChild(quantLabel);
    return wrap;
  }

  function downloadCard(row, d) {
    const card = variantView(row);
    const active = d.active && d.active.id === card.id ? d.active : null;
    const have = onThisPc(card);
    const onPc = have !== null;
    const other = !onPc && otherVersion(card);
    const setUp = !onPc && card.state === "installed" && (!card.row || card.runnable === true);

    const box = el("div", "dl-card");
    box.setAttribute("data-state", String(card.state));
    if (onPc) box.setAttribute("data-have", have);
    if (other) box.setAttribute("data-have", "other");

    const head = el("div", "dl-card__head");
    head.appendChild(el("span", "dl-card__name", card.name));
    head.appendChild(onPc ? haveBadge(have) : other ? haveBadge("other") : dlBadge(card.state));
    box.appendChild(head);
    if (card.about) box.appendChild(el("p", "muted small", String(card.about)));
    if (card.row) box.appendChild(variantPickers(card));

    const facts = [
      card.size_known === false ? "size read from Hugging Face at the start" : dgb(card.size_bytes) + " GB",
      fmt(card.files) + (card.files === 1 ? " file" : " files"),
    ];
    if (card.repo) facts.push(String(card.repo));
    box.appendChild(el("p", "dl-card__facts", facts.join(DOT)));

    const visionBytes = Number(card.vision_bytes) || 0;
    const addonOffer = !card.row && have === "downloaded" && Boolean(card.have_card) &&
      ["downloading", "verifying", "preparing", "queued"].indexOf(card.state) < 0;
    const offerVision = visionBytes > 0 && (addonOffer || (!onPc && (oneOf(DL_STARTABLE, card.state) || card.state === "paused")));
    if (offerVision) {
      const visionLabel = el("label", "option-auto dl-card__vision");
      const visionBox = el("input");
      visionBox.type = "checkbox";
      visionBox.checked = wantsVision(card);
      visionBox.disabled = downloads.acting;
      visionBox.addEventListener("change", function () { downloads.vision[card.id] = visionBox.checked; });
      visionLabel.appendChild(visionBox);
      visionLabel.appendChild(document.createTextNode("Vision files (+" + dgb(visionBytes) + " GB): read pictures with this model"));
      box.appendChild(visionLabel);
    } else if (card.vision === true) {
      box.appendChild(el("p", "muted small", "With its vision files: the model reads pictures"));
    }

    const mtpBytes = Number(card.mtp_bytes) || 0;
    if (mtpBytes > 0 && (addonOffer || (!onPc && (oneOf(DL_STARTABLE, card.state) || card.state === "paused")))) {
      const label = el("label", "option-auto dl-card__vision");
      const boxMtp = el("input");
      boxMtp.type = "checkbox";
      boxMtp.checked = wantsMtp(card);
      boxMtp.disabled = downloads.acting;
      boxMtp.addEventListener("change", function () { downloads.mtp[card.id] = boxMtp.checked; });
      label.appendChild(boxMtp);
      label.appendChild(document.createTextNode(card.mtp_label
        ? card.mtp_label + " (+" + dgb(mtpBytes) + " GB): guesses tokens ahead, faster code and long answers"
        : "MTP draft layer (+" + dgb(mtpBytes) + " GB download; extra disk needed for preparation)"));
      box.appendChild(label);
    } else if (card.mtp === true && (!card.row || onPc)) {
      box.appendChild(el("p", "muted small", "With " + (card.mtp_label || "MTP draft layer")));
    }

    if (setUp) {
      box.appendChild(el("p", "dl-card__here", "Its files are on this PC, but its card was not made: Set up makes it (nothing is downloaded again)"));
    }
    if (other) {
      box.appendChild(el(
        "p",
        "dl-card__here",
        "Another version of this file is on this PC" + (card.have_card ? " (its card: " + String(card.have_card) + ")" : "") + "; a download brings the catalog's"
      ));
    }
    if (onPc) {
      box.appendChild(el("p", "dl-card__here", "Already on this PC" + (card.have_card ? "; its card: " + String(card.have_card) : "")));
      if (!card.have_card && card.note) box.appendChild(el("p", "muted small", String(card.note)));
    } else if (card.runnable === false && card.note) {
      box.appendChild(el("p", "dl-card__note", String(card.note)));
    } else if (card.note) {
      box.appendChild(el("p", "muted small", String(card.note)));
    }

    const startable = !onPc && (oneOf(DL_STARTABLE, card.state) || setUp);
    if (card.row && (startable || card.state === "paused")) {
      const cardLabel = el("label", "option-auto dl-card__vision");
      const cardBox = el("input");
      cardBox.type = "checkbox";
      cardBox.checked = wantsCard(card);
      cardBox.disabled = downloads.acting || !card.runnable;
      cardBox.addEventListener("change", function () { downloads.makeCard[card.id] = cardBox.checked; });
      cardLabel.appendChild(cardBox);
      cardLabel.appendChild(document.createTextNode(card.runnable
        ? "Make its model card (" + card.id + ")" : "Make its model card: this engine is not set up on this PC"));
      box.appendChild(cardLabel);
    }
    if (card.internal_only && (startable || card.state === "paused")) {
      box.appendChild(el("p", "muted small", "Downloader: built-in (pinned commit, SHA-256 checked, resumable)"));
    } else if (startable || addonOffer || card.state === "paused") {
      const label = el("label", "option-auto dl-card__vision");
      label.appendChild(document.createTextNode("Downloader "));
      const select = el("select", "st-input");
      select.setAttribute("aria-label", "Downloader for " + card.name);
      [["hfdownloader", "hfdownloader"], ["internal", "Built-in (Xolotl)"]].forEach(function (entry) {
        const option = el("option", null, entry[1]);
        option.value = entry[0];
        if (entry[0] === "internal" && !card.internal_available) option.disabled = true;
        select.appendChild(option);
      });
      select.value = downloads.engine[card.id] || card.download_engine || "hfdownloader";
      select.disabled = downloads.acting;
      select.addEventListener("change", function () { downloads.engine[card.id] = select.value; });
      label.appendChild(select);
      box.appendChild(label);
    }
    const noRoom = startable && lacksRoom(card);
    if (noRoom) box.appendChild(el("p", "msg-warn", noRoomText(card.needed_bytes)));
    if (card.state === "paused" && lacksRoom(card)) box.appendChild(el("p", "msg-warn", noRoomText(card.needed_bytes)));

    if (card.state === "downloading" || card.state === "paused") {
      const paused = card.state === "paused";
      const figures = transferFigures(card, paused ? null : active);
      const bar = el("div", "st-progress");
      const fill = el("div", "st-progress__bar");
      fill.style.width = (figures.total > 0 ? Math.min(100, (100 * figures.done) / figures.total) : 0) + "%";
      bar.appendChild(fill);
      box.appendChild(bar);
      box.appendChild(el("p", "dl-card__progress", paused
        ? "Paused at " + transferText(figures, null) + "; Resume continues from there"
        : transferText(figures, active)));
      if (!paused && active && typeof active.file === "string" && active.file && (card.files > 1 || active.phase === "vision" || active.phase === "mtp")) {
        box.appendChild(el("p", "muted small", "Now: " + active.file));
      }
    } else if (card.state === "verifying" || card.state === "preparing") {
      const wait = el("div", "st-progress model-loading");
      wait.appendChild(el("div", "st-progress__bar"));
      box.appendChild(wait);
      box.appendChild(el("p", "dl-card__progress", card.state === "verifying"
        ? "Verifying: checking each file's size and SHA-256"
        : "Preparing: building the model's card"));
    } else if (card.state === "queued") {
      box.appendChild(el("p", "dl-card__progress", "Queued: starts when the download before it ends"));
    }

    if (card.state === "failed") {
      box.appendChild(el("p", "msg-error", "Download failed: " + (card.error ? String(card.error) : "no reason given")));
    }
    const refused = downloads.errors[card.id];
    if (refused) box.appendChild(el("p", "msg-error", refused));

    const actions = el("div", "dl-card__actions");
    if (addonOffer && (visionBytes > 0 || mtpBytes > 0) && card.state !== "paused") {
      const companions = el("button", "st-btn st-btn--secondary st-btn--sm", mtpBytes > 0 ? "Download selected Vision / MTP" : "Download Vision");
      companions.type = "button";
      companions.disabled = downloads.acting;
      companions.addEventListener("click", function () { startDownload(card, true); });
      actions.appendChild(companions);
    }
    if (startable) {
      const download = el("button", "st-btn st-btn--primary st-btn--sm", setUp ? "Set up" : "Download");
      download.type = "button";
      download.disabled = noRoom || downloads.acting;
      if (noRoom) download.title = "Not enough free space on the downloads drive";
      download.addEventListener("click", function () { startDownload(card); });
      actions.appendChild(download);
    }
    if (card.state === "paused") {
      const resume = el("button", "st-btn st-btn--primary st-btn--sm", "Resume");
      resume.type = "button";
      resume.disabled = lacksRoom(card) || downloads.acting;
      if (lacksRoom(card)) resume.title = "Not enough free space on the downloads drive";
      resume.addEventListener("click", function () { startDownload(card); });
      actions.appendChild(resume);
    }
    if (card.state === "queued" || card.state === "downloading") {
      const pause = el("button", "st-btn st-btn--secondary st-btn--sm", "Pause");
      pause.type = "button";
      pause.disabled = downloads.acting;
      pause.title = "Stop for now and keep what is downloaded; Resume continues from there";
      pause.addEventListener("click", function () { pauseDownload(card); });
      actions.appendChild(pause);
    }
    if (oneOf(DL_CANCELLABLE, card.state)) {
      const cancel = el("button", "st-btn st-btn--secondary st-btn--sm", "Cancel");
      cancel.type = "button";
      cancel.disabled = downloads.acting;
      cancel.addEventListener("click", function () { cancelDownload(card); });
      actions.appendChild(cancel);
    }
    if (actions.firstChild) box.appendChild(actions);
    return box;
  }

  function renderDownloads() {
    const d = downloads.data;
    if (!d) return;
    renderDestination();
    const list = $("downloads-list");
    if (!list) return;
    const focused = document.activeElement && list.contains(document.activeElement) ? document.activeElement.id : "";
    clear(list);
    const cards = dlCards(d);
    const known = DL_FAMILIES.map(function (group) { return group[0]; });
    DL_FAMILIES.concat([["", "Other models"]]).forEach(function (group) {
      const members = cards.filter(function (card) {
        const key = card.group || card.family;
        return group[0] ? key === group[0] : !oneOf(known, key);
      });
      if (!members.length) return;
      const key = group[0] || "other";
      const open = groupOpen(key, members);
      const section = el("div", "dl-group");
      section.setAttribute("data-family", key);
      const panel = el("div", "dl-cards");
      panel.id = "dl-panel-" + key;
      const toggle = el("button", "dl-group__head");
      toggle.type = "button";
      toggle.id = "dl-head-" + key;
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
      toggle.setAttribute("aria-controls", panel.id);
      const chevron = icon("i-chevron", true);
      chevron.setAttribute("class", "st-icon st-icon--sm dl-group__chevron");
      chevron.setAttribute("aria-hidden", "true");
      toggle.appendChild(chevron);
      const words = el("span", "dl-group__words");
      words.appendChild(el("span", "dl-group__title", group[1]));
      words.appendChild(el("span", "dl-group__summary", groupSummary(members)));
      toggle.appendChild(words);
      toggle.addEventListener("click", function () {
        const now = toggle.getAttribute("aria-expanded") !== "true";
        setGroupOpen(key, now);
        toggle.setAttribute("aria-expanded", now ? "true" : "false");
        panel.hidden = !now;
      });
      section.appendChild(toggle);
      panel.setAttribute("role", "region");
      panel.setAttribute("aria-labelledby", toggle.id);
      panel.hidden = !open;
      members.forEach(function (card) { panel.appendChild(downloadCard(card, d)); });
      section.appendChild(panel);
      list.appendChild(section);
    });
    if (focused && $(focused)) $(focused).focus();
  }

  function setDownloadsShown(on) {
    downloads.enabled = on;
    if ($("downloads")) $("downloads").hidden = !on;
    if ($("downloads-body")) $("downloads-body").hidden = !on;
    if ($("models-subtab-download")) $("models-subtab-download").hidden = !on && !launcher.enabled;
    if (on) return;
    if (modelsSubtab === "download" && !launcher.enabled) showModelsSubtab("start");
    downloads.data = null;
    stopDownloadsPoll();
  }

  function applyDownloads(parsed) {
    const before = downloads.states;
    const after = Object.create(null);
    const readyNow = [];
    dlCards(parsed).forEach(function (card) {
      const was = before[card.id];
      after[card.id] = card.state;
      if (!was || was === card.state) return;
      if (card.state === "ready") readyNow.push(card);
      else if (card.state === "installed") toast("success", card.name + " is downloaded", card.note ? String(card.note) : "");
      else if (card.state === "failed") toast("error", card.name + " did not download", card.error ? String(card.error) : "");
    });
    downloads.states = after;
    downloads.data = parsed;
    setDownloadsShown(true);
    populateProfiles();
    renderDownloads();
    if (readyNow.length) {
      refreshLauncher();
      syncHostApp();
      toast("success", readyNow[0].name + " is ready", "Its card is in the model list.");
    }
    if (!downloadsActive(parsed)) { stopDownloadsPoll(); return; }
    if (!downloads.timer) downloads.timer = window.setTimeout(pollDownloads, 2000);
  }

  async function refreshDownloads() {
    let response, text;
    try {
      response = await api("/v1/strata/downloads");
      text = await response.text();
    } catch (e) {
      return;
    }
    if (response.status === 404) { setDownloadsShown(false); return; }
    if (!response.ok) return;
    let parsed;
    try { parsed = JSON.parse(text); } catch (e) { return; }
    if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.data)) return;
    applyDownloads(parsed);
  }

  async function pollDownloads() {
    downloads.timer = null;
    await refreshDownloads();
    if (downloads.enabled && downloadsActive(downloads.data) && !downloads.timer) {
      downloads.timer = window.setTimeout(pollDownloads, 2000);
    }
  }
  function stopDownloadsPoll() {
    if (downloads.timer) {
      window.clearTimeout(downloads.timer);
      downloads.timer = null;
    }
  }

  async function startDownload(card, companionsOnly) {
    if (downloads.acting) return;
    const addons = companionsOnly === true || card.companions_only === true;
    if (addons && !wantsVision(card) && !wantsMtp(card)) {
      downloads.errors[card.id] = "Select Vision and/or MTP first.";
      renderDownloads();
      return;
    }
    downloads.errors[card.id] = "";
    downloads.acting = true;
    renderDownloads();
    const request = { id: card.id, engine: card.internal_only ? "internal" : downloads.engine[card.id] || card.download_engine || "hfdownloader" };
    if (addons) request.companions_only = true;
    if (card.row) request.create_card = wantsCard(card);
    if ((Number(card.vision_bytes) || 0) > 0) request.vision = wantsVision(card);
    if ((Number(card.mtp_bytes) || 0) > 0) request.mtp = wantsMtp(card);
    const answer = await downloadsAnswer(api("/v1/strata/downloads/start", jsonPost(withFolder(request))));
    downloads.acting = false;
    if (answer.error) downloads.errors[card.id] = answer.error;
    renderDownloads();
    await refreshDownloads();
  }

  async function pauseDownload(card) {
    if (downloads.acting) return;
    downloads.errors[card.id] = "";
    downloads.acting = true;
    renderDownloads();
    const answer = await downloadsAnswer(api("/v1/strata/downloads/pause", jsonPost({ id: card.id })));
    downloads.acting = false;
    if (answer.error) downloads.errors[card.id] = answer.error;
    else toast("info", "Download paused", card.name + ": Resume continues from where it stopped");
    renderDownloads();
    await refreshDownloads();
  }

  async function cancelDownload(card) {
    if (downloads.acting || !window.confirm("Cancel the download of " + card.name + "? The part downloaded so far is deleted.")) return;
    downloads.errors[card.id] = "";
    downloads.acting = true;
    renderDownloads();
    const answer = await downloadsAnswer(api("/v1/strata/downloads/cancel", jsonPost({ id: card.id })));
    downloads.acting = false;
    if (answer.error) downloads.errors[card.id] = answer.error;
    else toast("info", "Download cancelled", card.name);
    renderDownloads();
    await refreshDownloads();
  }

  // ---------------------------------------------------------------- Custom HF link
  function linkProblem(url) {
    if (!url) return "Paste the address of a .gguf file on Hugging Face.";
    if (!HF_LINK.test(url)) return "Paste a huggingface.co file link, an hf:// link, or the hf download hf://… command.";
    if (!GGUF_FILE.test(url.split(/[?#]/)[0])) return "Only .gguf files can be downloaded: the address must name a file ending in .gguf.";
    return "";
  }
  function showLinkError(text) {
    const box = $("downloads-link-error");
    if (!box) return;
    box.textContent = text;
    box.hidden = !text;
  }
  function hideConfirm() {
    downloads.confirm = null;
    clear($("downloads-confirm"));
    if ($("downloads-confirm")) $("downloads-confirm").hidden = true;
    renderDestination();
  }
  function populateProfiles() {
    const sel = $("downloads-profile");
    if (!sel) return;
    const list = downloads.data && Array.isArray(downloads.data.profiles) ? downloads.data.profiles : [];
    const current = sel.value;
    clear(sel);
    const none = el("option", null, "Download only (no card made)");
    none.value = "";
    sel.appendChild(none);
    list.forEach(function (p) {
      if (!p || typeof p.key !== "string") return;
      const opt = el("option", null, String(p.display || p.key) + (p.runnable === false ? " (download only)" : ""));
      opt.value = p.key;
      sel.appendChild(opt);
    });
    sel.value = current;
    if (sel.selectedIndex < 0) sel.selectedIndex = 0;
  }
  function gatherParts() {
    const box = $("downloads-parts");
    if (!box || box.hidden) return [];
    const inputs = box.querySelectorAll("input");
    const out = [];
    for (let i = 0; i < inputs.length; i += 1) {
      const v = inputs[i].value.trim();
      if (v) out.push(v);
    }
    return out;
  }
  function renderParts(mp) {
    const box = $("downloads-parts");
    if (!box) return;
    clear(box);
    const missing = Array.isArray(mp.missing) ? mp.missing.slice(0, 5) : [];
    box.appendChild(el("p", "st-label", "Paste the link to each remaining part (same model, same revision):"));
    missing.forEach(function (name) {
      const row = el("div", "downloads-link__row");
      const inp = el("input", "st-input");
      inp.type = "text";
      inp.spellcheck = false;
      inp.placeholder = String(name);
      inp.setAttribute("aria-label", "Link for " + String(name));
      row.appendChild(inp);
      box.appendChild(row);
    });
    if (Array.isArray(mp.missing) && mp.missing.length > 5) {
      box.appendChild(el("p", "msg-warn", "This model has more than six parts, which is more than can be added here."));
    }
    const recheck = el("button", "st-btn st-btn--secondary st-btn--sm", "Add parts and re-check");
    recheck.type = "button";
    recheck.addEventListener("click", recheckLink);
    box.appendChild(recheck);
    box.hidden = false;
  }
  function renderConfirm() {
    const box = $("downloads-confirm");
    if (!box) return;
    clear(box);
    const offer = downloads.confirm && downloads.confirm.data;
    if (!offer) { box.hidden = true; return; }

    box.appendChild(el("span", "dl-card__name", offer.name ? String(offer.name) : "This file"));
    const rows = el("dl", "facts");
    const row = function (label, value, title) {
      rows.appendChild(el("dt", null, label));
      const dd = el("dd");
      const code = el("code", null, value);
      if (title) code.title = title;
      dd.appendChild(code);
      rows.appendChild(dd);
    };
    row("Repository", offer.repo ? String(offer.repo) : "-");
    const commit = typeof offer.commit === "string" ? offer.commit : "";
    row("Commit", commit ? commit.slice(0, 7) : "-", commit);
    box.appendChild(rows);

    const files = Array.isArray(offer.files)
      ? offer.files.filter(function (file) { return file && typeof file.path === "string"; })
      : [];
    const list = el("ul", "dl-confirm__files");
    files.forEach(function (file) { list.appendChild(el("li", null, file.path + DOT + dgb(file.size) + " GB")); });
    box.appendChild(list);
    box.appendChild(el("p", "dl-card__facts", "Total " + dgb(offer.size_bytes) + " GB" + DOT + files.length + (files.length === 1 ? " file" : " files")));

    const visionBytes = Number(offer.vision_bytes) || 0;
    if (visionBytes) {
      const label = el("label", "option-auto dl-card__vision");
      const check = el("input", "form-check-input");
      check.type = "checkbox";
      check.checked = downloads.confirm.vision === true;
      check.disabled = downloads.acting;
      check.addEventListener("change", function () {
        downloads.confirm.vision = check.checked;
        renderConfirm();
        const current = $("downloads-add-vision");
        if (current) current.focus();
      });
      check.id = "downloads-add-vision";
      label.appendChild(check);
      label.appendChild(document.createTextNode(" Include Vision (mmproj, " + dgb(visionBytes) + " GB)"));
      box.appendChild(label);
    }
    const needed = offer.needed_bytes + (downloads.confirm.vision ? visionBytes : 0);
    const free = freeBytes();
    const fits = offer.fits !== false && (free === null || free <= 0 || needed <= free);
    box.appendChild(fits
      ? el("p", "muted small", "Fits: " + dgb(needed) + " GB needed" + (free === null ? "" : ", " + dgb(free) + " GB free"))
      : el("p", "msg-warn", noRoomText(needed)));

    const mp = offer.multipart && typeof offer.multipart === "object" ? offer.multipart : null;
    const complete = !mp || mp.complete !== false;
    if (mp && Number(mp.parts) > 1) {
      box.appendChild(el("p", "muted small", "Split model: " + (Number(mp.have) || 0) + " of " + Number(mp.parts) + " parts pasted."));
    }
    if (mp && Number(mp.parts) > 1 && !complete) {
      renderParts(mp);
    } else if ($("downloads-parts")) {
      $("downloads-parts").hidden = true;
      clear($("downloads-parts"));
    }

    const chosenProfile = downloads.confirm ? downloads.confirm.profile : "";
    if (chosenProfile || (offer.family && offer.family !== "custom")) {
      box.appendChild(el("p", "muted small", offer.runnable === false
        ? "Runs as " + String(chosenProfile || offer.family) + " - download only for now."
        : "Runs as " + String(chosenProfile || offer.family) + " - a card is made in Models after the download."));
    } else {
      box.appendChild(el("p", "muted small", "No family chosen: the files download without creating a card."));
    }

    const actions = el("div", "dl-card__actions");
    const go = el("button", "st-btn st-btn--primary st-btn--sm", "Download");
    go.type = "button";
    go.disabled = !fits || !complete || downloads.acting;
    go.addEventListener("click", startLink);
    actions.appendChild(go);
    const later = el("button", "st-btn st-btn--secondary st-btn--sm", "Not now");
    later.type = "button";
    later.addEventListener("click", hideConfirm);
    actions.appendChild(later);
    box.appendChild(actions);
    box.hidden = false;
    renderDestination();
  }

  async function doCheck(extra) {
    const url = $("downloads-url").value.trim();
    const problem = linkProblem(url);
    if (problem) { hideConfirm(); showLinkError(problem); return; }
    showLinkError("");
    const profile = $("downloads-profile") ? $("downloads-profile").value : "";
    $("downloads-check").disabled = true;
    const body = { url: url };
    if (profile) body.profile = profile;
    if (extra && extra.length) body.extra_urls = extra;
    const answer = await downloadsAnswer(api("/v1/strata/downloads/link", jsonPost(withFolder(body))));
    $("downloads-check").disabled = false;
    if (answer.error) { showLinkError(answer.error); return; }
    const offer = answer.body && answer.body.confirm;
    if (!offer || typeof offer !== "object") {
      showLinkError("The server's answer did not describe the file.");
      return;
    }
    downloads.confirm = { url: url, profile: profile, data: offer, extraUrls: extra || [] };
    renderConfirm();
  }
  function checkLink() {
    clear($("downloads-parts"));
    if ($("downloads-parts")) $("downloads-parts").hidden = true;
    hideConfirm();
    doCheck([]);
  }
  function recheckLink() {
    const extra = gatherParts();
    hideConfirm();
    doCheck(extra);
  }
  async function startLink() {
    const offer = downloads.confirm;
    if (!offer || downloads.acting) return;
    showLinkError("");
    downloads.acting = true;
    renderConfirm();
    const payload = { url: offer.url, confirm: true };
    if (offer.profile) payload.profile = offer.profile;
    if (offer.vision) payload.vision = true;
    if (offer.extraUrls && offer.extraUrls.length) payload.extra_urls = offer.extraUrls;
    const answer = await downloadsAnswer(api("/v1/strata/downloads/start", jsonPost(withFolder(payload))));
    downloads.acting = false;
    if (answer.error) {
      renderConfirm();
      showLinkError(answer.error);
      return;
    }
    hideConfirm();
    $("downloads-url").value = "";
    downloads.justAdded = answer.body && typeof answer.body.id === "string" ? answer.body.id : "";
    toast("success", "Download queued", offer.data.name ? String(offer.data.name) : "");
    await refreshDownloads();
  }

  // ---------------------------------------------------------------- Folder picker & local cards
  const picker = { resolve: null, mode: "folder", listing: null, volumes: null, accept: null };
  function pickerAccepts(name) {
    if (!picker.accept) return true;
    const low = String(name).toLowerCase();
    return picker.accept.some(function (suffix) { return low.slice(-suffix.length) === suffix; });
  }
  function showPickerError(text) {
    const box = $("folder-picker-error");
    if (!box) return;
    box.textContent = text;
    box.hidden = !text;
  }
  function pathJoin(base, name) {
    const sep = /^[A-Za-z]:/.test(base) || base.indexOf("\\") >= 0 ? "\\" : "/";
    return base.charAt(base.length - 1) === sep ? base + name : base + sep + name;
  }
  function pickerRow(label, detail, onClick) {
    const row = el("button", "folder-row");
    row.type = "button";
    row.appendChild(el("span", "folder-row__name", label));
    if (detail) row.appendChild(el("span", "muted small", detail));
    if (onClick) row.addEventListener("click", onClick);
    else row.disabled = true;
    return row;
  }
  function renderPicker() {
    const list = $("folder-picker-list");
    clear(list);
    const listing = picker.listing;
    const folderMode = picker.mode === "folder";
    $("folder-picker-path").textContent = listing ? String(listing.path) : "This PC";
    $("folder-picker-up").disabled = !listing;
    $("folder-picker-free").textContent = listing && typeof listing.free_bytes === "number"
      ? "Free space here: " + dgb(listing.free_bytes) + " GB" : "";
    $("folder-picker-use").hidden = !folderMode;
    $("folder-picker-use").disabled = !listing;
    $("folder-picker-new").hidden = !folderMode || !listing;

    if (!listing) {
      (picker.volumes || []).forEach(function (v) {
        if (!v || typeof v.path !== "string") return;
        list.appendChild(pickerRow(
          v.path + (v.label ? " (" + v.label + ")" : ""),
          dgb(v.free_bytes) + " GB free of " + dgb(v.total_bytes) + " GB",
          function () { pickerOpen(v.path); }
        ));
      });
      if (!list.firstChild) list.appendChild(el("p", "muted small", "No local drive was found."));
      return;
    }

    const entries = Array.isArray(listing.entries)
      ? listing.entries.filter(function (e) { return e && typeof e.name === "string"; })
      : [];
    entries.forEach(function (entry) {
      if (entry.folder) {
        list.appendChild(pickerRow(entry.name, "folder", function () { pickerOpen(pathJoin(String(listing.path), entry.name)); }));
      } else {
        list.appendChild(pickerRow(
          entry.name,
          dgb(entry.bytes) + " GB",
          folderMode || !pickerAccepts(entry.name) ? null : function () { closePicker({ folder: String(listing.path), file: entry.name }); }
        ));
      }
    });
    if (listing.truncated) list.appendChild(el("p", "muted small", "Only the first entries are shown."));
    if (!entries.length) {
      list.appendChild(el("p", "muted small", folderMode ? "No folders here."
        : "No folders or " + (picker.accept || [".gguf"]).join(" / ") + " files here."));
    }
  }
  async function pickerOpen(path) {
    showPickerError("");
    const answer = await downloadsAnswer(api("/v1/strata/folders", jsonPost(path ? { path: path } : {})));
    if (answer.error) { showPickerError(answer.error); return; }
    const body = answer.body || {};
    picker.volumes = Array.isArray(body.volumes) ? body.volumes : null;
    picker.listing = picker.volumes ? null : body;
    renderPicker();
  }
  function pickerUp() {
    if (picker.listing) pickerOpen(picker.listing.parent ? String(picker.listing.parent) : "");
  }
  function closePicker(result) {
    const dlg = $("folder-picker");
    if (dlg && dlg.open) dlg.close();
    const resolve = picker.resolve;
    picker.resolve = null;
    if (resolve) resolve(result);
  }
  function pickFolder(title, help, mode, start, accept) {
    if (picker.resolve) closePicker(null);
    picker.mode = mode;
    picker.accept = Array.isArray(accept) && accept.length ? accept : (mode === "file" ? [".gguf"] : null);
    picker.listing = null;
    picker.volumes = null;
    $("folder-picker-title").textContent = title;
    $("folder-picker-help").textContent = help;
    $("folder-picker-typed").value = "";
    $("folder-picker-new-name").value = "";
    clear($("folder-picker-list"));
    showPickerError("");
    const promise = new Promise(function (resolve) { picker.resolve = resolve; });
    $("folder-picker").showModal();
    pickerOpen(start || "");
    return promise;
  }
  async function pickerNewFolder() {
    const listing = picker.listing;
    const name = $("folder-picker-new-name").value.trim();
    if (!listing || !name) { showPickerError("Type a name for the new folder."); return; }
    const answer = await downloadsAnswer(api("/v1/strata/folders/new", jsonPost({ parent: String(listing.path), name: name })));
    if (answer.error) { showPickerError(answer.error); return; }
    $("folder-picker-new-name").value = "";
    if (answer.body && typeof answer.body.path === "string") pickerOpen(answer.body.path);
  }

  async function offerPrivate(folder) {
    const question = "Other users of this PC can change files in this folder:\n" + folder +
      "\n\nMake it private (chmod 700), so only you can change it?" +
      "\n\n(To use shared model folders as they are, turn on \"Use model folders as they are\" in Settings.)";
    if (!window.confirm(question)) return false;
    const made = await downloadsAnswer(api("/v1/strata/folders/private", jsonPost({ path: folder })));
    if (made.error) {
      toast("error", "The folder was not made private", made.error);
      return false;
    }
    return true;
  }

  function showLocalError(text) {
    const box = $("local-models-error");
    if (!box) return;
    box.textContent = text;
    box.hidden = !text;
  }
  async function addCard(folder, file) {
    toast("info", "Adding " + file, "Creating KeeFerence model card...");
    const answer = await downloadsAnswer(api("/v1/strata/cards/add", jsonPost({ folder: folder, file: file })));
    if (answer.code === "folder_not_private") {
      if (await offerPrivate(folder)) await addCard(folder, file);
      return;
    }
    if (answer.error) { showLocalError(answer.error); return; }
    const name = answer.body && typeof answer.body.name === "string" ? answer.body.name : file;
    toast("success", name + " was added", "Its card is in Start a model.");
    launcher.selected = name;
    await refreshLauncher();
    if (downloads.enabled) await refreshDownloads();
    syncHostApp();
    showModelsSubtab("start");
    const draft = answer.body && answer.body.draft;
    if (draft && draft.kind !== "inside" && draft.path === null &&
        window.confirm(name + " can guess tokens ahead with an MTP draft layer.\n\nPoint to its draft layer now?")) {
      await pointDraft(findCard(name));
    }
  }
  async function addLocalModel() {
    showLocalError("");
    const startPath = serverConfig.data && Array.isArray(serverConfig.data.settings)
      ? ((serverConfig.data.settings.find(function (s) { return s && s.key === "models.default_root"; }) || {}).value || "")
      : "";
    const picked = await pickFolder(
      "Choose a model file",
      "Open the folder that holds the model and pick its .gguf file. The files stay where they are.",
      "file",
      startPath
    );
    if (picked && picked.file) await addCard(picked.folder, picked.file);
  }

  async function repointCard(card, folder) {
    const answer = await downloadsAnswer(api("/v1/strata/cards/folder", jsonPost({ name: card.name, folder: folder })));
    if (answer.code === "folder_not_private") {
      if (await offerPrivate(folder)) await repointCard(card, folder);
      return;
    }
    if (answer.error) { showStartError(answer.error); return; }
    toast(
      "success",
      card.name + " reads its files from the new folder",
      card.state === "running" ? "The running model keeps going; the new folder applies at its next start." : ""
    );
    await refreshLauncher();
    if (downloads.enabled) await refreshDownloads();
  }
  async function changeCardFolder() {
    const card = findCard(launcher.selected);
    if (!card || card.page_card !== true) return;
    showStartError("");
    const picked = await pickFolder(
      "Move " + card.name,
      "Pick the folder that holds " + (card.file ? card.file + ".gguf" : "the model's file") + " now.",
      "folder",
      card.folder || ""
    );
    if (picked && picked.folder) await repointCard(card, picked.folder);
  }

  async function pointDraft(card) {
    if (!card || !card.draft) return;
    showStartError("");
    const folderMode = card.draft.kind === "folder";
    const dspark = typeof card.draft.label === "string";
    const accept = dspark && Array.isArray(card.draft.suffixes) ? card.draft.suffixes : (folderMode ? null : [".gguf"]);
    const picked = await pickFolder(
      (dspark ? card.draft.label : "MTP draft layer") + " for " + card.name,
      folderMode
        ? "Open the draft layer's folder (e.g. mtp/rt) or a folder holding it, then click Use this folder."
        : dspark
          ? "Open the folder that holds the drafter and pick its file (" + accept.map(function (s) { return "*" + s; }).join(", ") + ")."
          : "Open the folder that holds the model's MTP draft file and pick mtp-*.gguf.",
      folderMode ? "folder" : "file",
      card.draft.path ? card.draft.path.replace(/[\\/][^\\/]*$/, "") : (card.folder || ""),
      accept
    );
    if (picked && picked.folder) await sendDraft(card, picked.folder, folderMode ? null : picked.file);
  }
  async function sendDraft(card, folder, file) {
    const body = { name: card.name, folder: folder };
    if (file) body.file = file;
    const answer = await downloadsAnswer(api("/v1/strata/cards/mtp", jsonPost(body)));
    if (answer.code === "folder_not_private") {
      if (await offerPrivate(folder)) await sendDraft(card, folder, file);
      return;
    }
    if (answer.error) { showStartError(answer.error); return; }
    toast("success", card.name + (typeof card.draft.label === "string" ? " drafts with " + file : " drafts with its MTP layer"),
          card.state === "running" ? "Applied from the next start." : "");
    await refreshLauncher();
  }

  async function pinCard() {
    const card = findCard(launcher.selected);
    if (!card) return;
    showStartError("");
    const pin = card.pinned !== true;
    launcher.acting = true;
    renderDetail(card, false);
    const answer = await downloadsAnswer(api("/v1/strata/models/pin", jsonPost({ name: pin ? card.name : null })));
    launcher.acting = false;
    if (answer.error) {
      showStartError(answer.error);
      await refreshLauncher();
      return;
    }
    toast("success", pin ? card.name + " pinned for startup" : "Startup pin cleared", pin ? "Pinning another model moves the pin." : "");
    await refreshLauncher();
  }

  async function removeCard() {
    const card = findCard(launcher.selected);
    if (!card || card.page_card !== true) return;
    showStartError("");
    const runs = launcher.data && launcher.data.running === card.name;
    const question = "Remove the card " + card.name + "? Its model files stay on this PC; you can add it again later." +
      (runs ? " The running model is stopped first." : "");
    if (!window.confirm(question)) return;
    launcher.acting = true;
    renderDetail(card, false);
    const answer = await downloadsAnswer(api("/v1/strata/cards/remove", jsonPost({ name: card.name })));
    launcher.acting = false;
    if (answer.error) {
      showStartError(answer.error);
      await refreshLauncher();
      return;
    }
    const stopping = answer.body && answer.body.stopping === true;
    toast("success", stopping ? card.name + " is stopping..." : card.name + "'s card was removed", "Its model files stay on this PC.");
    launcher.selected = "";
    await refreshLauncher();
    if (downloads.enabled) await refreshDownloads();
    syncHostApp();
  }

  // One question, then the server's confirmation code is fetched and sent back here: the request is already
  // authorized by the page's API key, and the code still keeps a stray API call from deleting files.
  async function beginDelete() {
    const card = findCard(launcher.selected);
    if (!card || card.page_card !== true) return;
    showStartError("");
    const folder = typeof card.folder === "string" && card.folder ? " from " + card.folder : "";
    if (!window.confirm("Delete " + card.name + "? This removes its model files" + folder +
                        " and its card permanently.")) return;
    launcher.acting = true;
    renderDetail(card, false);
    let answer = await downloadsAnswer(api("/v1/strata/cards/delete/begin", jsonPost({ name: card.name })));
    const code = answer.body && typeof answer.body.code === "string" ? answer.body.code : "";
    if (!answer.error && !code) answer = { error: "The server gave no confirmation code." };
    if (!answer.error) {
      answer = await downloadsAnswer(api("/v1/strata/cards/delete", jsonPost({
        name: card.name, code: code, permanent: true,
      })));
    }
    launcher.acting = false;
    if (answer.error) {
      showStartError(answer.error);
      await refreshLauncher();
      return;
    }
    const done = answer.body || {};
    toast(
      "success",
      card.name + " was deleted",
      done.download_removed
        ? fmt(Number(done.files) || 0) + (done.files === 1 ? " file" : " files") + DOT + dgb(done.bytes) + " GB freed"
        : "Only the card was removed: its files are outside the KeeFerence downloads folder and were kept."
    );
    launcher.selected = "";
    await refreshLauncher();
    if (downloads.enabled) await refreshDownloads();
    syncHostApp();
  }

  // ---------------------------------------------------------------- Settings tab
  const serverConfig = { built: false, data: null };
  const CONFIG_GROUPS = {
    server: ["listener.host", "listener.port"],
    limits: ["pull.connections"],
    paths: ["models.downloads_root", "models.default_root"],
    logs: ["logging.engine_output"],
  };
  const CONFIG_FOLDERS = ["models.downloads_root", "models.default_root"];
  const CONFIG_LABELS = {
    "listener.host": "Listen on (address)",
    "listener.port": "Port",
    "pull.connections": "Connections per download",
    "models.downloads_root": "Downloads folder",
    "models.default_root": "Folder Add a model opens",
    "logging.engine_output": "Write the engine's own output to the server log",
  };
  const configFields = Object.create(null);

  function configSetting(key) {
    const list = serverConfig.data && Array.isArray(serverConfig.data.settings) ? serverConfig.data.settings : [];
    for (let i = 0; i < list.length; i += 1) {
      if (list[i] && list[i].key === key) return list[i];
    }
    return null;
  }

  function configField(setting) {
    const field = el("div", "config-field");
    const id = "cfg-" + setting.key.replace(/\./g, "-");
    const label = CONFIG_LABELS[setting.key] || setting.key;
    let input;
    if (setting.type === "boolean") {
      const check = el("label", "option-auto");
      input = el("input");
      input.type = "checkbox";
      input.id = id;
      input.checked = setting.value === null ? setting["default"] === true : setting.value === true;
      check.appendChild(input);
      check.appendChild(document.createTextNode(label));
      field.appendChild(check);
    } else {
      field.appendChild(el("label", "st-label", label)).htmlFor = id;
      input = el("input", "st-input");
      input.type = setting.type === "integer" ? "number" : "text";
      if (setting.type === "integer") {
        input.step = "1";
        if (typeof setting.min === "number") input.min = String(setting.min);
        if (typeof setting.max === "number") input.max = String(setting.max);
      }
      input.value = setting.value === null || setting.value === undefined ? "" : String(setting.value);
      input.placeholder = setting["default"] === null || setting["default"] === undefined ? "Not set" : "Default: " + String(setting["default"]);
      input.spellcheck = false;
      input.autocapitalize = "off";
      input.id = id;
      if (CONFIG_FOLDERS.indexOf(setting.key) >= 0) {
        const row = el("div", "config-folder");
        row.appendChild(input);
        const choose = el("button", "st-btn st-btn--secondary st-btn--sm", "Choose");
        choose.type = "button";
        choose.addEventListener("click", async function () {
          const picked = await pickFolder(
            label,
            "Pick a drive and a folder, or make a new folder there. Then Save.",
            "folder",
            input.value.trim()
          );
          if (picked && picked.folder) input.value = String(picked.folder);
        });
        row.appendChild(choose);
        field.appendChild(row);
      } else {
        field.appendChild(input);
      }
    }
    if (setting.help) field.appendChild(el("span", "muted small", String(setting.help)));
    return { node: field, input: input, setting: setting };
  }

  function renderServerConfig() {
    Object.keys(CONFIG_GROUPS).forEach(function (group) {
      const grid = document.querySelector('#view-settings .config-grid[data-group="' + group + '"]');
      if (!grid) return;
      clear(grid);
      configFields[group] = [];
      CONFIG_GROUPS[group].forEach(function (key) {
        const setting = configSetting(key);
        if (!setting) return;
        const made = configField(setting);
        grid.appendChild(made.node);
        configFields[group].push(made);
      });
    });
    const editable = !(serverConfig.data && serverConfig.data.editable === false);
    document.querySelectorAll("#view-settings [data-save]").forEach(function (button) {
      button.disabled = !editable;
    });
  }

  function renderBoot() {
    const boot = serverConfig.data && serverConfig.data.boot;
    const known = Boolean(boot && typeof boot.says === "string" && typeof boot.change === "string");
    if ($("boot-settings")) $("boot-settings").hidden = !known;
    if (!known) return;
    if ($("boot-says")) $("boot-says").textContent = boot.says;
    if ($("boot-change")) $("boot-change").textContent = boot.change;
  }

  async function refreshServerConfig() {
    let response, text;
    try {
      response = await api("/v1/strata/config", jsonPost({}));
      text = await response.text();
    } catch (e) {
      return;
    }
    if (!response.ok) {
      serverConfig.built = false;
      ["server-settings", "limits-settings", "paths-settings", "logs-settings", "boot-settings"].forEach(function (id) {
        if ($(id)) $(id).hidden = true;
      });
      return;
    }
    try { serverConfig.data = JSON.parse(text); } catch (e) { return; }
    serverConfig.built = true;
    ["server-settings", "limits-settings", "paths-settings"].forEach(function (id) {
      if ($(id)) $(id).hidden = false;
    });
    if ($("logs-settings")) $("logs-settings").hidden = !configSetting("logging.engine_output");
    renderServerConfig();
    renderBoot();
  }

  async function saveServerConfig(group) {
    const box = document.querySelector('#view-settings [data-error="' + group + '"]');
    if (box) box.hidden = true;
    const values = {};
    let problem = "";
    (configFields[group] || []).forEach(function (f) {
      const key = f.setting.key;
      if (f.setting.type === "boolean") {
        values[key] = f.input.checked;
        return;
      }
      const raw = f.input.value.trim();
      if (!raw) { values[key] = null; return; }
      if (f.setting.type === "integer") {
        const n = Number(raw);
        if (!isFinite(n) || Math.floor(n) !== n) {
          problem = problem || (CONFIG_LABELS[key] || key) + ": enter a whole number";
          return;
        }
        values[key] = n;
        return;
      }
      values[key] = raw;
    });
    if (problem) {
      if (box) { box.textContent = problem; box.hidden = false; }
      return;
    }
    const button = document.querySelector('#view-settings [data-save="' + group + '"]');
    if (button) button.disabled = true;
    const answer = await downloadsAnswer(api("/v1/strata/config/settings", jsonPost({ values: values })));
    if (button) button.disabled = false;
    if (answer.error) {
      if (box) { box.textContent = answer.error; box.hidden = false; }
      return;
    }
    if ($("settings-restart-note")) $("settings-restart-note").hidden = false;
    toast("success", "Settings saved", "Restart KeeFerence for listener changes to apply.");
    await refreshServerConfig();
    if (downloads.enabled) await refreshDownloads();
  }

  const folders = { built: false, data: null };
  function showFoldersError(text) {
    if (!$("folders-error")) return;
    $("folders-error").textContent = text;
    $("folders-error").hidden = !text;
  }
  function fillFolders(d) {
    $("folders-shared").checked = d.shared === true;
    $("folders-network").checked = d.network === true;
    $("folders-network-state").textContent = d.network_running === true
      ? "Model folders on network shares are allowed."
      : "Only local drives are allowed.";
    $("folders-state").textContent = d.running === true
      ? "Model folders are used as they are."
      : "Only private model folders (chmod 700) are used.";
    const editable = d.editable !== false;
    ["folders-save", "folders-shared", "folders-network"].forEach(function (id) {
      if ($(id)) $(id).disabled = !editable;
    });
  }
  async function refreshFolders() {
    let response, text;
    try {
      response = await api("/v1/strata/folders/sharing", jsonPost({}));
      text = await response.text();
    } catch (e) {
      return;
    }
    folders.built = response.ok;
    if ($("folders-settings")) $("folders-settings").hidden = !folders.built;
    if (!folders.built) return;
    try { folders.data = JSON.parse(text); } catch (e) { folders.data = null; }
    if (folders.data) fillFolders(folders.data);
  }
  async function saveFolders() {
    showFoldersError("");
    const answer = await downloadsAnswer(api("/v1/strata/folders/sharing", jsonPost({
      shared: $("folders-shared").checked,
      network: $("folders-network").checked,
    })));
    if (answer.error) { showFoldersError(answer.error); return; }
    if ($("folders-result")) $("folders-result").textContent = "Saved.";
    await refreshFolders();
  }

  // ---------------------------------------------------------------- Event wiring
  function bindEvents() {
    if ($("models-subtab-start")) $("models-subtab-start").addEventListener("click", function () { showModelsSubtab("start"); });
    if ($("models-subtab-download")) $("models-subtab-download").addEventListener("click", function () { showModelsSubtab("download"); });
    if ($("models-subtab-compat")) $("models-subtab-compat").addEventListener("click", function () { showModelsSubtab("compat"); });
    if ($("compat-refresh")) $("compat-refresh").addEventListener("click", refreshCompat);
    if ($("compat-copy")) $("compat-copy").addEventListener("click", function () { copyCompat("Copied: paste it into an issue on the project's GitHub page."); });
    if ($("compat-save")) $("compat-save").addEventListener("click", function () { saveText(compatMarkdown(), "m-strata-compatibility.md"); });
    if ($("models-refresh")) $("models-refresh").addEventListener("click", refreshLauncher);
    if ($("models-empty-add")) $("models-empty-add").addEventListener("click", function () {
      showModelsSubtab("download");
      addLocalModel();
    });

    initCardTabs();

    if ($("model-start")) $("model-start").addEventListener("click", startModel);
    if ($("model-stop")) $("model-stop").addEventListener("click", stopModel);
    if ($("model-defaults")) $("model-defaults").addEventListener("click", resetOptions);
    if ($("model-calibrate")) $("model-calibrate").addEventListener("click", calibrateModel);
    if ($("model-calibrate-cancel")) $("model-calibrate-cancel").addEventListener("click", cancelCalibration);
    if ($("model-calibration-auto")) $("model-calibration-auto").addEventListener("change", setAutoRecalibrate);
    if ($("calibration-manual-enabled")) $("calibration-manual-enabled").addEventListener("change", updateCalibrationControls);
    if ($("calibration-workload")) $("calibration-workload").addEventListener("change", updateCalibrationControls);
    if ($("model-calibration-report-show")) $("model-calibration-report-show").addEventListener("click", showCalibrationReport);

    if ($("model-template-mode")) $("model-template-mode").addEventListener("change", changeTemplateMode);
    if ($("model-template-ack")) $("model-template-ack").addEventListener("change", updateTemplateSave);
    if ($("model-template-inspect")) $("model-template-inspect").addEventListener("click", function () {
      templateReview.viewing = !templateReview.viewing;
      $("model-template-inspect").textContent = templateReview.viewing ? "Hide GGUF chat template" : "View GGUF chat template";
      updateTemplateSave();
    });
    if ($("model-template-save")) $("model-template-save").addEventListener("click", function () { saveCardTemplate(); });
    if ($("model-template-frontend")) $("model-template-frontend").addEventListener("click", function () { saveCardTemplate("frontend"); });

    if ($("model-folder-change")) $("model-folder-change").addEventListener("click", changeCardFolder);
    if ($("model-draft-change")) $("model-draft-change").addEventListener("click", function () { pointDraft(findCard(launcher.selected)); });
    if ($("model-pin")) $("model-pin").addEventListener("click", pinCard);
    if ($("model-remove")) $("model-remove").addEventListener("click", removeCard);
    if ($("model-delete")) $("model-delete").addEventListener("click", beginDelete);

    if ($("local-models-pick")) $("local-models-pick").addEventListener("click", addLocalModel);
    if ($("downloads-refresh")) $("downloads-refresh").addEventListener("click", refreshDownloads);
    if ($("downloads-dest-change")) $("downloads-dest-change").addEventListener("click", chooseDestination);
    if ($("downloads-dest-reset")) $("downloads-dest-reset").addEventListener("click", useDefaultDestination);
    if ($("downloads-link-form")) {
      $("downloads-link-form").addEventListener("submit", function (e) {
        e.preventDefault();
        checkLink();
      });
    }

    if ($("folder-picker-up")) $("folder-picker-up").addEventListener("click", pickerUp);
    if ($("folder-picker-typed-form")) {
      $("folder-picker-typed-form").addEventListener("submit", function (e) {
        e.preventDefault();
        const typed = $("folder-picker-typed").value.trim();
        if (typed) pickerOpen(typed);
      });
    }
    if ($("folder-picker-new")) {
      $("folder-picker-new").addEventListener("submit", function (e) {
        e.preventDefault();
        pickerNewFolder();
      });
    }
    if ($("folder-picker-cancel")) $("folder-picker-cancel").addEventListener("click", function () { closePicker(null); });
    if ($("folder-picker-use")) $("folder-picker-use").addEventListener("click", function () {
      if (picker.listing) closePicker({ folder: String(picker.listing.path), free: picker.listing.free_bytes });
    });
    if ($("folder-picker")) $("folder-picker").addEventListener("close", function () {
      const resolve = picker.resolve;
      picker.resolve = null;
      if (resolve) resolve(null);
    });


    if ($("startup-save")) $("startup-save").addEventListener("click", saveStartup);
    if ($("folders-save")) $("folders-save").addEventListener("click", saveFolders);
    document.querySelectorAll("#view-settings [data-save]").forEach(function (button) {
      button.addEventListener("click", function () { saveServerConfig(button.getAttribute("data-save")); });
    });
  }

  function refresh() {
    refreshLauncher();
    refreshDownloads();
    refreshServerConfig();
    refreshFolders();
  }

  function onTab(tabName) {
    if (tabName === "models") {
      refreshLauncher();
      refreshDownloads();
    } else if (tabName === "settings") {
      refreshLauncher();
      refreshServerConfig();
      refreshFolders();
    }
  }

  window.KeeFerenceModelsUI = { onTab: onTab, refresh: refresh };

  bindEvents();
  refreshLauncher();
  refreshDownloads();
  if (location.hash === "#models" || location.hash === "#settings") {
    const a = app();
    if (a && typeof a.showTab === "function") a.showTab(location.hash.slice(1));
  }
})();
