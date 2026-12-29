/* library.mjs — Local SQLite job library, Continue Watching banner,
 * search & status filter pills, Open, Retry, and 2-click safe Delete. */

import { listJobs, retryJob, deleteJob, withAdvice } from "./api.mjs";
import { languageName } from "./cues.mjs";

const STATUS_TEXT = {
  pending: "Queued",
  running: "Processing",
  completed: "Ready",
  failed: "Failed",
  cancelled: "Cancelled",
};

export function bindLibrary(bus) {
  const { state } = bus;
  const $ = (id) => document.getElementById(id);

  let allJobs = [];
  let activeFilter = "all";

  function latestReadyJob() {
    const savedId = (() => {
      try { return localStorage.getItem("glosSub.lastReadyJob"); } catch { return null; }
    })();
    if (savedId) {
      const exact = allJobs.find((j) => j.id === savedId && j.status === "completed");
      if (exact) return exact;
    }
    return allJobs.find((j) => j.status === "completed") || null;
  }

  function syncResumeBanner(phase = "select") {
    const ready = latestReadyJob();
    const watchTab = $("nav-watch");
    if (watchTab) {
      watchTab.hidden = !ready;
      watchTab.disabled = Boolean(state.workflowBusy);
    }
    const banner = $("resume-banner");
    if (banner) {
      banner.hidden = !ready || phase !== "select";
      if (ready) $("resume-name").textContent = `“${ready.title || ready.media_name}”`;
    }
  }

  function buildJobCard(job) {
    const li = document.createElement("li");
    li.className = "job";
    li.dataset.s = job.status;

    const top = document.createElement("div");
    top.className = "job-top";

    const titleBtn = document.createElement("button");
    titleBtn.type = "button";
    titleBtn.className = "job-name";
    titleBtn.textContent = `${job.title || job.media_name} · ${languageName(job.source_lang)} → ${languageName(job.target_lang)}`;
    titleBtn.addEventListener("click", () => openJob(job));

    const pill = document.createElement("span");
    pill.className = "job-state";
    pill.dataset.s = job.status;
    pill.textContent = STATUS_TEXT[job.status] || job.status;
    top.append(titleBtn, pill);

    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = `${Math.round((job.progress || 0) * 100)}%`;
    track.appendChild(fill);

    const msg = document.createElement("p");
    msg.className = "job-msg";
    const metaBits = [
      job.error ? `Error: ${job.error}` : (job.message || (job.cues_count ? `${job.cues_count} cues` : "")),
      job.provider_id ? `Engine: ${job.provider_id}` : null,
      job.created_at ? new Date(job.created_at).toLocaleString() : null,
    ].filter(Boolean);
    msg.textContent = metaBits.join(" · ");

    const actions = document.createElement("div");
    actions.className = "job-actions";

    if (job.status === "completed") {
      const watchBtn = document.createElement("button");
      watchBtn.type = "button";
      watchBtn.className = "go";
      watchBtn.textContent = "▷ Watch with subtitles";
      watchBtn.addEventListener("click", () => openJob(job));
      actions.appendChild(watchBtn);
    } else if (job.status === "running" || job.status === "pending") {
      const progBtn = document.createElement("button");
      progBtn.type = "button";
      progBtn.className = "ghost compact";
      progBtn.textContent = "View live progress";
      progBtn.addEventListener("click", () => openJob(job));
      actions.appendChild(progBtn);
    }

    if (job.status === "failed" || job.status === "cancelled") {
      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "ghost compact";
      retryBtn.textContent = "Retry";
      retryBtn.addEventListener("click", async () => {
        retryBtn.disabled = true;
        try {
          const { job: next } = await bus.setup.withModel(() => retryJob(job.id));
          bus.showView("create");
          bus.create.watchJobProgress(next);
          void refresh();
        } catch (err) {
          bus.notify?.(`Retry failed: ${withAdvice(err)}`, "err");
          retryBtn.disabled = false;
        }
      });
      actions.appendChild(retryBtn);
    }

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
      delBtn.disabled = true;
      try {
        await deleteJob(job.id);
        if (state.jobId === job.id) {
          state.jobId = null;
          state.activeJob = null;
        }
        bus.notify?.("Removed project from library (original media untouched).");
        await refresh();
      } catch (err) {
        bus.notify?.(`Could not delete: ${withAdvice(err)}`, "err");
        delBtn.disabled = false;
      }
    });
    actions.appendChild(delBtn);

    li.append(top, track, msg, actions);
    return li;
  }

  function openJob(job, { seekToSec = null } = {}) {
    if (state.workflowBusy && state.jobId !== job.id) {
      bus.notify?.("Wait for the active job to finish or cancel it first.", "err");
      return;
    }
    if (bus.editor && !bus.editor.confirmDiscard(`open-${job.id}`)) return;
    bus.showView("create");
    if (job.status === "completed") {
      void bus.create.openCompletedJob(job.id, job, { seekToSec });
    } else if (job.status === "running" || job.status === "pending") {
      bus.create.watchJobProgress(job);
    } else {
      bus.create.watchJobProgress(job);
    }
  }

  function render() {
    const q = $("library-search").value.trim().toLowerCase();
    const ul = $("jobs");
    ul.textContent = "";

    const filtered = allJobs.filter((j) => {
      if (activeFilter === "completed" && j.status !== "completed") return false;
      if (activeFilter === "running" && !["running", "pending"].includes(j.status)) return false;
      if (activeFilter === "failed" && !["failed", "cancelled"].includes(j.status)) return false;
      if (!q) return true;
      const hay = `${j.title} ${j.media_name} ${j.source_lang} ${j.target_lang} ${j.provider_id}`.toLowerCase();
      return hay.includes(q);
    });

    if (!filtered.length) {
      $("jobs-state").textContent = "";
      const empty = document.createElement("li");
      empty.className = "empty";
      empty.textContent = allJobs.length
        ? "No library items match that filter."
        : "No subtitle projects yet. Drop a video on the Create tab to get started.";
      ul.appendChild(empty);
      return;
    }

    $("jobs-state").textContent = `${filtered.length} ${filtered.length === 1 ? "project" : "projects"}`;
    for (const j of filtered) ul.appendChild(buildJobCard(j));
  }

  async function refresh() {
    try {
      allJobs = await listJobs();
      state.jobs = allJobs;
      render();
      syncResumeBanner(bus.create?.phase?.() || "select");
    } catch (err) {
      $("jobs-state").textContent = `Could not load library: ${withAdvice(err)}`;
    }
  }

  /* ---------- Event Wiring ---------- */
  $("btn-library-refresh").addEventListener("click", refresh);
  $("library-search").addEventListener("input", render);
  $("library-filter-pills").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-filter]");
    if (!btn) return;
    activeFilter = btn.dataset.filter;
    for (const p of document.querySelectorAll("#library-filter-pills .filter-pill")) {
      p.classList.toggle("is-active", p === btn);
    }
    render();
  });

  const resumeLatest = () => {
    const job = latestReadyJob();
    if (job) openJob(job);
  };
  $("btn-resume").addEventListener("click", resumeLatest);
  $("nav-watch").addEventListener("click", resumeLatest);

  bus.library = {
    refresh,
    openJob,
    syncResumeBanner,
    findById: (id) => allJobs.find((j) => j.id === id) || null,
  };
}
