/* setup.mjs — First-Run Setup Wizard + Settings & Whisper Models Modal.
 * Displays `/api/doctor` hardware & auto-detected CLI subscriptions (codex, agy,
 * claude, gemini), 1-click Whisper GGML download with server-side progress,
 * live Test Provider connection check, and atomic config save. */

import {
  getDoctor,
  getConfig,
  putConfig,
  testLlm,
  getModels,
  startModelDownload,
  deleteModel,
  withAdvice,
} from "./api.mjs";

function fmtBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "";
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  return `${Math.round(bytes / 1e6)} MB`;
}

export function bindSetup(bus) {
  const { state } = bus;
  const $ = (id) => document.getElementById(id);

  let doctor = null;
  let config = null;
  let models = [];
  const pending = new Set();
  let timer, revision = 0, serial = 0;
  let editingProviderId = null;
  let wizardDismissed = false;

  const selectedId = () => $("opt-whisper-model").value || config?.whisper?.default_model || "large-v3-turbo-q5_0";
  const selected = () => models.find(m => m.id === selectedId());
  const ready = () => selected()?.installed || (config?.whisper?.default_model === selectedId() &&
    selectedId().endsWith(".bin") && doctor?.selected_model_ready);
  const busy = m => pending.has(m.id) || m.downloading;

  function downloadControls(m, info, actions) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "go compact-go";
    const note = document.createElement("small");
    if (busy(m)) {
      button.disabled = true;
      const bar = document.createElement("progress");
      bar.className = "wizard-download-bar";
      bar.max = 1;
      bar.value = m.progress || 0;
      button.textContent = bar.value >= 1 ? "Verifying…" : `Downloading ${Math.floor(bar.value * 100)}%`;
      note.textContent = `${fmtBytes(m.partial_bytes) || "0 MB"} / ${fmtBytes(m.size_bytes)} · Keep the server running.`;
      info.append(bar);
    } else {
      note.textContent = m.download_error || (m.corrupt ? "File failed verification." :
        m.partial_bytes ? `Interrupted · ${fmtBytes(m.partial_bytes)} saved` : "");
      button.textContent = m.partial_bytes ? "Resume" : m.corrupt ? "Repair" : m.download_error ? "Retry" : "Download";
      button.addEventListener("click", () => download(m.id).catch(err => bus.notify?.(withAdvice(err), "err")));
    }
    info.append(note);
    actions.append(button);
  }

  async function setDefault(id) {
    try {
      await putConfig({ whisper: { default_model: id } });
      $("opt-whisper-model").value = "";
      await refresh();
      bus.notify?.(`Default Whisper model set to ${id}.`);
    } catch (err) {
      bus.notify?.(withAdvice(err), "err");
    }
  }

  function syncTopbarPill() {
    const pill = $("btn-status-pill");
    const txt = $("status-pill-text");
    if (!doctor) {
      pill.dataset.state = "err";
      txt.textContent = "Server offline";
      return;
    }
    const hasModel = ready();
    const configured = config?.translation?.default_provider_id || "auto";
    const hasProvider = doctor.providers.some((p) => p.authenticated && (configured === "auto" || p.id === configured));
    if (doctor.ffmpeg_ok && doctor.ffprobe_ok && hasModel && hasProvider) {
      pill.dataset.state = "ready";
      txt.textContent = `${doctor.gpu_backend || "Local"} · ${configured}`;
    } else if (!doctor.ffmpeg_ok || !doctor.ffprobe_ok) {
      pill.dataset.state = "err";
      txt.textContent = doctor.ffmpeg_ok ? "ffprobe missing" : "FFmpeg missing";
    } else {
      pill.dataset.state = "warn";
      txt.textContent = !hasModel ? (selected() && busy(selected()) ? "Downloading Whisper…" : "Set up Whisper") : "Set up AI engine";
    }
  }

  function renderWizard() {
    const wrap = $("setup-wizard");
    if (!doctor || wizardDismissed) {
      wrap.hidden = true;
      return;
    }
    const hasModel = ready();
    const configured = config?.translation?.default_provider_id || "auto";
    const hasProvider = doctor.providers.some((p) => p.authenticated && (configured === "auto" || p.id === configured));
    if (hasModel && hasProvider && doctor.ffmpeg_ok && doctor.ffprobe_ok) {
      wrap.hidden = true;
      return;
    }
    wrap.hidden = false;

    const hwParts = [
      doctor.cpu_brand || doctor.arch,
      doctor.gpu_backend ? `${doctor.gpu_backend} accel` : null,
      doctor.ram_gb ? `${doctor.ram_gb.toFixed(0)} GB RAM` : null,
      !doctor.ffmpeg_ok ? "FFmpeg missing!" : doctor.ffprobe_ok ? "FFmpeg ✓" : "ffprobe missing!",
    ].filter(Boolean);
    $("wizard-hardware").textContent = `Detected: ${hwParts.join(" · ")}`;

    /* Step 1: Whisper model card */
    const wBox = $("wizard-whisper-box");
    wBox.textContent = "";
    const m = selected();
    const row = document.createElement("div");
    row.className = "wizard-item-row" + (hasModel ? " is-ready" : "");
    const info = document.createElement("div");
    info.className = "wizard-item-info";
    const title = document.createElement("strong");
    title.textContent = selectedId();
    const sm = document.createElement("small");
    sm.textContent = hasModel ? (m?.bundled ? "Bundled · verified" : "Installed") :
      m ? `Selected · ${fmtBytes(m.size_bytes)}` : "Check the model path or select a model in Settings.";
    info.append(title, sm);
    row.append(info);
    if (m && !hasModel) downloadControls(m, info, row);
    wBox.append(row);
    if (!hasModel) {
      for (const other of models.filter(it => it.installed)) {
        const use = document.createElement("button");
        use.type = "button";
        use.className = "ghost compact";
        use.textContent = `Use installed ${other.id} as default`;
        use.onclick = () => setDefault(other.id);
        wBox.append(use);
      }
    }

    /* Step 2: AI provider auto-detection */
    const pBox = $("wizard-provider-box");
    pBox.textContent = "";
    const authed = doctor.providers.filter((p) => p.authenticated);
    if (authed.length) {
      for (const p of authed.slice(0, 3)) {
        const row = document.createElement("div");
        row.className = "wizard-item-row is-ready";
        const info = document.createElement("div");
        info.className = "wizard-item-info";
        const strong = document.createElement("strong");
        strong.textContent = `✓ ${p.display_name}`;
        const sm = document.createElement("small");
        sm.textContent = p.detail || "Authenticated locally and ready to translate";
        info.append(strong, sm);

        const useBtn = document.createElement("button");
        useBtn.type = "button";
        useBtn.className = "ghost compact";
        const isDefault = config?.translation?.default_provider_id === p.id;
        useBtn.textContent = isDefault ? "Active" : "Use this";
        useBtn.disabled = isDefault;
        useBtn.addEventListener("click", async () => {
          await saveDefaultProvider(p.id);
        });
        row.append(info, useBtn);
        pBox.appendChild(row);
      }
    } else {
      const row = document.createElement("div");
      row.className = "wizard-item-row";
      const info = document.createElement("div");
      info.className = "wizard-item-info";
      const strong = document.createElement("strong");
      strong.textContent = "No AI engine detected yet";
      const sm = document.createElement("small");
      sm.textContent = "Authenticate codex / claude / agy / gemini CLI locally, or add an API key or Ollama URL.";
      info.append(strong, sm);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "go compact-go";
      btn.textContent = "Configure";
      btn.addEventListener("click", () => {
        openSettings("providers");
      });
      row.append(info, btn);
      pBox.appendChild(row);
    }
  }

  function redraw() {
    if (doctor) doctor.installed_whisper_models = models.filter(m => m.installed).map(m => m.id);
    syncTopbarPill();
    renderWizard();
    renderModelsCatalog();
    const summary = $("doctor-models");
    if (summary) summary.textContent = doctor?.installed_whisper_models.join(", ") || "None downloaded";
    bus.create?.syncDropdowns?.(config, doctor, models);
  }

  // The server owns downloads. Refreshes and reopened tabs attach to the same state.
  async function poll(force = false) {
    const request = ++serial;
    clearTimeout(timer);
    try {
      const data = await getModels();
      if (request < revision) return;
      revision = request;
      const next = Array.isArray(data) ? data : data.models;
      bus.setOffline(!doctor && !config);
      if (force || JSON.stringify(next) !== JSON.stringify(models)) {
        for (const m of next) {
          if (m.installed && models.some(old => old.id === m.id && old.downloading)) {
            bus.notify?.(`${m.id} verified and ready.`);
          }
        }
        models = next;
        redraw();
      }
    } finally {
      if (request === serial) timer = setTimeout(() => poll().catch(() => bus.setOffline(true)),
        models.some(busy) ? 650 : 5000);
    }
  }

  async function download(id) {
    if (pending.has(id)) return;
    pending.add(id);
    redraw();
    try {
      await startModelDownload(id);
    } finally {
      pending.delete(id);
      revision = ++serial;
      await poll(true);
    }
  }

  async function ensureModel(id, report) {
    await poll();
    const current = () => models.find(m => m.id === id);
    const m = current();
    if (!m) return false;
    if (!m.installed && !busy(m)) {
      (report || bus.notify)?.(`Downloading ${id} (${fmtBytes(m.size_bytes)})… Keep this tab open to continue automatically.`);
      await download(id);
    }
    while (current() && busy(current())) {
      const pct = Math.floor((current().progress || 0) * 100);
      report?.(pct >= 100 ? `Verifying ${id}…` : `Downloading ${id} · ${pct}% of ${fmtBytes(m.size_bytes)}. Keep this tab open.`);
      await new Promise(resolve => setTimeout(resolve, 900));
      await poll();
    }
    if (!current()?.installed) throw new Error(current()?.download_error || "Download interrupted. Resume from Models & Settings.");
    return true;
  }

  async function saveDefaultProvider(providerId) {
    try {
      await putConfig({
        translation: { ...(config?.translation || {}), default_provider_id: providerId },
      });
      bus.notify?.(`Active AI provider set to “${providerId}”.`);
      await refresh();
    } catch (err) {
      bus.notify?.(`Could not update provider: ${withAdvice(err)}`, "err");
    }
  }

  /* ---------- Settings Modal Renderers ---------- */
  function renderModelsCatalog() {
    const banner = $("models-hardware-banner");
    if (doctor) {
      banner.textContent = `Hardware: ${doctor.cpu_brand || doctor.arch} · ${doctor.ram_gb.toFixed(0)} GB RAM · ${doctor.gpu_backend} · RAM suggestion: ${doctor.recommended_whisper_model}`;
    }
    const ul = $("models-catalog");
    ul.textContent = "";
    const defaultModel = config?.whisper?.default_model || "large-v3-turbo-q5_0";

    for (const m of models) {
      const li = document.createElement("li");
      li.className = "model-row";
      if (m.recommended) li.classList.add("is-recommended");

      const info = document.createElement("div");
      info.className = "model-info";
      const strong = document.createElement("strong");
      strong.textContent = m.display_name || m.id;
      if (m.recommended) {
        const badge = document.createElement("span");
        badge.className = "pill-badge";
        badge.textContent = "RAM suggestion";
        strong.appendChild(badge);
      }
      if (m.installed) {
        const ok = document.createElement("span");
        ok.className = "pill-badge ok";
        ok.textContent = m.bundled ? "Bundled · verified" : "Installed · verified";
        strong.appendChild(ok);
      }
      const sm = document.createElement("small");
      sm.textContent = `${m.filename} · ${fmtBytes(m.size_bytes)} · requires ${m.min_ram_gb || 4}+ GB RAM`;
      info.append(strong, sm);

      const actions = document.createElement("div");
      actions.className = "model-actions";

      if (m.installed) {
        const defBtn = document.createElement("button");
        defBtn.type = "button";
        defBtn.className = "ghost compact";
        const isDef = defaultModel === m.id;
        defBtn.textContent = isDef ? "✓ Default" : "Set default";
        defBtn.disabled = isDef;
        defBtn.addEventListener("click", () => setDefault(m.id));

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "ghost compact danger-ghost";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", async () => {
          if (!delBtn.dataset.armed) {
            delBtn.dataset.armed = "1";
            delBtn.textContent = "Confirm delete?";
            setTimeout(() => { delete delBtn.dataset.armed; delBtn.textContent = "Delete"; }, 4000);
            return;
          }
          try {
            await deleteModel(m.id);
            bus.notify?.(`Removed ${m.id}.`);
            await refresh();
          } catch (err) {
            bus.notify?.(withAdvice(err), "err");
          }
        });
        actions.append(defBtn);
        if (!m.bundled) actions.append(delBtn);
      } else {
        if (defaultModel === m.id) sm.textContent += " · Default";
        downloadControls(m, info, actions);
      }

      li.append(info, actions);
      ul.appendChild(li);
    }
  }

  function renderProvidersList() {
    const defSel = $("cfg-default-provider");
    defSel.textContent = "";
    const autoOpt = document.createElement("option");
    autoOpt.value = "auto";
    autoOpt.textContent = "Auto (first authenticated CLI or API)";
    defSel.appendChild(autoOpt);

    const providers = config?.providers || [];
    const healthMap = new Map((doctor?.providers || []).map((p) => [p.id, p]));
    for (const p of providers) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.display_name || p.id;
      defSel.appendChild(opt);
    }
    defSel.value = config?.translation?.default_provider_id || "auto";

    const ul = $("providers-list");
    ul.textContent = "";
    for (const p of providers) {
      const h = healthMap.get(p.id);
      const li = document.createElement("li");
      li.className = "provider-row";

      const info = document.createElement("div");
      info.className = "provider-info";
      const strong = document.createElement("strong");
      strong.textContent = p.display_name || p.id;

      const isCliKind = ["codex_cli", "agy_cli", "claude_cli", "gemini_cli"].includes(p.kind);
      const isApiKind = ["open_ai_api", "anthropic_api", "gemini_api"].includes(p.kind);
      const kindBadge = document.createElement("span");
      kindBadge.className = "pill-badge";
      kindBadge.textContent = isCliKind ? "Subscription CLI" : isApiKind ? "API Key" : "Local";
      strong.appendChild(kindBadge);

      const badge = document.createElement("span");
      badge.className = `pill-badge ${h?.authenticated ? "ok" : h?.available ? "warn" : ""}`;
      badge.textContent = h?.authenticated ? "Ready ✓" : h?.available ? "Needs key / auth" : "Not detected";
      strong.appendChild(badge);

      const sm = document.createElement("small");
      sm.textContent = [p.model ? `Model: ${p.model}` : null, h?.detail || p.base_url || null].filter(Boolean).join(" · ");
      info.append(strong, sm);

      const actions = document.createElement("div");
      actions.className = "provider-actions";
      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "ghost compact";
      editBtn.textContent = "Configure";
      editBtn.addEventListener("click", () => openProviderEditor(p));
      actions.appendChild(editBtn);

      li.append(info, actions);
      ul.appendChild(li);
    }
  }

  function openProviderEditor(provider) {
    editingProviderId = provider.id;
    const isCli = ["codex_cli", "agy_cli", "claude_cli", "gemini_cli"].includes(provider.kind);
    const health = (doctor?.providers || []).find((p) => p.id === provider.id);
    const detectedModels = Array.isArray(health?.models) ? health.models : [];
    const currentModel = provider.model || "";

    $("provider-editor").hidden = false;
    $("pe-title").textContent = `Configure ${provider.display_name || provider.id}`;

    const sel = $("pe-model-select");
    const dl = $("pe-model-list");
    if (sel) {
      sel.textContent = "";
      const defOpt = document.createElement("option");
      defOpt.value = "";
      defOpt.textContent = provider.id === "codex" ? "Account default (recommended)" : "Custom / provider default";
      sel.appendChild(defOpt);
      for (const m of detectedModels) {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m;
        sel.appendChild(opt);
      }
      if (currentModel && !detectedModels.includes(currentModel)) {
        const customOpt = document.createElement("option");
        customOpt.value = currentModel;
        customOpt.textContent = `${currentModel} (configured)`;
        sel.appendChild(customOpt);
      }
      sel.value = currentModel;
    }
    if (dl) {
      dl.textContent = "";
      for (const m of detectedModels) {
        const opt = document.createElement("option");
        opt.value = m;
        dl.appendChild(opt);
      }
    }

    $("pe-model").value = currentModel;
    $("pe-effort").value = provider.effort || "";
    $("pe-effort-wrap").hidden = !["codex_cli", "agy_cli"].includes(provider.kind);
    $("pe-baseurl").value = provider.base_url || "";
    $("pe-baseurl-wrap").hidden = isCli;
    $("pe-apikey").value = "";
    $("pe-apikey-wrap").hidden = isCli;
    $("pe-apikey-hint").textContent = provider.api_key_env
      ? `· env ${provider.api_key_env} or local override`
      : "· optional for local Ollama";
    $("pe-test-result").textContent = "";
    $("provider-editor").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function renderDefaultsAndDoctor() {
    if (config?.translation) {
      $("cfg-def-target").value = config.translation.default_target_lang || "en";
      $("cfg-def-layout").value = config.translation.default_layout || "aligned";
      $("cfg-batch-size").value = String(config.translation.batch_size || 25);
      $("cfg-context-win").value = String(config.translation.context_window ?? 6);
      $("cfg-show-bible").checked = config.translation.enable_show_bible !== false;
      $("cfg-two-pass").checked = Boolean(config.translation.two_pass_mode || config.llm?.two_pass_mode);
    }
    const grid = $("doctor-details");
    grid.textContent = "";
    if (!doctor) return;
    const cells = [
      ["OS / Arch", `${doctor.os} ${doctor.arch}`],
      ["CPU / RAM", `${doctor.cpu_brand || "Unknown"} · ${doctor.ram_gb.toFixed(1)} GB`],
      ["GPU Accel", doctor.gpu_backend],
      ["FFmpeg", doctor.ffmpeg_ok ? `OK (${doctor.ffmpeg_version || "present"})` : "Missing"],
      ["Whisper Models", doctor.installed_whisper_models.join(", ") || "None downloaded"],
      ["Data Folder", doctor.data_dir || "~/.glossub"],
    ];
    for (const [k, v] of cells) {
      const div = document.createElement("div");
      div.className = "doctor-cell";
      const st = document.createElement("strong");
      st.textContent = k;
      const sp = document.createElement("span");
      if (k === "Whisper Models") sp.id = "doctor-models";
      sp.textContent = v;
      div.append(st, sp);
      grid.appendChild(div);
    }
  }

  function switchSettingsTab(tabName) {
    for (const btn of document.querySelectorAll(".modal-tab[data-settings-tab]")) {
      const active = btn.dataset.settingsTab === tabName;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    }
    for (const name of ["models", "providers", "defaults"]) {
      $(`pane-${name}`).hidden = name !== tabName;
    }
  }

  function openSettings(initialTab = "models") {
    switchSettingsTab(initialTab);
    bus.openModal("modal-settings");
    void refresh();
  }

  async function refresh() {
    try {
      const [docRes, cfgRes] = await Promise.all([
        getDoctor().catch(() => null),
        getConfig().catch(() => null),
      ]);
      doctor = docRes;
      config = cfgRes;
      state.doctor = doctor;
      state.config = config;
      if (Array.isArray(config?.render_palette) && config.render_palette.length) {
        state.palette = config.render_palette;
      }
      bus.setOffline(!doctor && !config);

      await poll(true);
      renderProvidersList();
      renderDefaultsAndDoctor();
    } catch {
      bus.setOffline(true);
    }
  }

  /* ---------- Event Wiring ---------- */
  $("btn-open-settings").addEventListener("click", () => openSettings("models"));
  $("btn-status-pill").addEventListener("click", () => openSettings(ready() ? "providers" : "models"));
  $("btn-wizard-dismiss").addEventListener("click", () => {
    wizardDismissed = true;
    $("setup-wizard").hidden = true;
  });

  for (const btn of document.querySelectorAll(".modal-tab[data-settings-tab]")) {
    btn.addEventListener("click", () => switchSettingsTab(btn.dataset.settingsTab));
  }

  $("cfg-default-provider").addEventListener("change", (ev) => {
    void saveDefaultProvider(ev.target.value);
  });

  $("pe-model-select")?.addEventListener("change", (ev) => {
    $("pe-model").value = ev.target.value;
  });

  $("btn-test-provider").addEventListener("click", async () => {
    if (!editingProviderId) return;
    const btn = $("btn-test-provider");
    const resEl = $("pe-test-result");
    btn.disabled = true;
    resEl.textContent = "Testing structured JSON round-trip…";
    try {
      const out = await testLlm({
        provider: editingProviderId,
        model: $("pe-model").value.trim() || undefined,
        base_url: $("pe-baseurl").value.trim() || undefined,
        api_key: $("pe-apikey").value.trim() || undefined,
      });
      const latency = out?.latency_ms ? `, ${out.latency_ms} ms` : "";
      if (out?.model_verified) {
        resEl.textContent = `✓ Connected · served: ${out.model}${latency}`;
      } else {
        const reqLabel = out?.model_requested || out?.model || editingProviderId;
        resEl.textContent = `✓ Connected · requested: ${reqLabel} (provider did not report served model${latency})`;
      }
    } catch (err) {
      resEl.textContent = `✗ Test failed: ${withAdvice(err)}`;
    } finally {
      btn.disabled = false;
    }
  });

  $("btn-save-provider").addEventListener("click", async () => {
    if (!editingProviderId || !config) return;
    const rawModel = $("pe-model").value.trim();
    const updatedProviders = (config.providers || []).map((p) => {
      if (p.id !== editingProviderId) return p;
      return {
        ...p,
        model: rawModel || null,
        effort: $("pe-effort").value || null,
        base_url: $("pe-baseurl").value.trim() || p.base_url,
      };
    });
    const patch = { providers: updatedProviders };
    const keyVal = $("pe-apikey").value.trim();
    if (keyVal) patch.api_key_override = { provider_id: editingProviderId, api_key: keyVal };

    try {
      await putConfig(patch);
      $("pe-apikey").value = "";
      bus.notify?.(`Saved settings for ${editingProviderId}.`);
      await refresh();
    } catch (err) {
      bus.notify?.(`Could not save provider: ${withAdvice(err)}`, "err");
    }
  });

  $("btn-save-defaults").addEventListener("click", async () => {
    try {
      await putConfig({
        translation: {
          ...(config?.translation || {}),
          default_target_lang: $("cfg-def-target").value,
          default_layout: $("cfg-def-layout").value,
          batch_size: Number.parseInt($("cfg-batch-size").value, 10) || 25,
          context_window: Number.parseInt($("cfg-context-win").value, 10) || 6,
          enable_show_bible: $("cfg-show-bible").checked,
          two_pass_mode: $("cfg-two-pass").checked,
        },
      });
      bus.notify?.("Default settings saved.");
      await refresh();
    } catch (err) {
      bus.notify?.(`Could not save defaults: ${withAdvice(err)}`, "err");
    }
  });

  $("opt-whisper-model").addEventListener("change", () => { syncTopbarPill(); renderWizard(); });

  async function withModel(run, report) {
    try {
      return await run();
    } catch (err) {
      if (!err.requiredModel || !await ensureModel(err.requiredModel, report)) throw err;
      return run(err.requiredModel);
    }
  }

  bus.setup = { refresh, openSettings, withModel };
}
