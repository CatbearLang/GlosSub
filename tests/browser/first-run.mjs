import assert from "node:assert/strict";

// Exercise the real UI without requiring a network download or account in CI.
export async function firstRun(browser, url, clip) {
  const page = await browser.newPage();
  page.setDefaultTimeout(12000);
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  const id = "large-v3-turbo-q5_0";
  const model = { id, filename: `ggml-${id}.bin`, size_bytes: 574041195 };
  const suggestion = { id: "large-v3-turbo", filename: "ggml-large-v3-turbo.bin",
    recommended: true, size_bytes: 1620000000 };
  let downloads = 0;
  try {
    await page.route("**/api/doctor", route => route.fulfill({ json: {
      ram_gb: 32, recommended_whisper_model: suggestion.id, ffmpeg_ok: true, ffprobe_ok: true,
    } }));
    await page.route("**/api/config", route => route.fulfill({ json: {
      whisper: { default_model: id }, translation: {}, providers: [],
    } }));
    await page.route("**/api/models", route => route.fulfill({ json: { models: [suggestion, model] } }));
    await page.route(`**/api/models/${id}/download`, route => {
      downloads++;
      Object.assign(model, { downloading: true, progress: 0.5, partial_bytes: 287020598 });
      return route.fulfill({ status: 202, json: { id } });
    });
    await page.goto(url);
    const box = page.locator("#wizard-whisper-box");
    await box.getByText(id, { exact: true }).waitFor();
    await box.getByRole("button", { name: "Download", exact: true }).click();
    const active = box.getByRole("button", { name: "Downloading 50%" });
    await active.waitFor();
    await page.reload();
    await active.waitFor();
    assert(await active.isDisabled());
    model.downloading = false;
    await box.getByRole("button", { name: "Resume" }).click();
    await active.waitFor();
    model.progress = 1;
    await box.getByText("Verifying…").waitFor();
    Object.assign(model, { downloading: false, installed: true, partial_bytes: 0 });
    await box.getByText("Installed", { exact: true }).waitFor();
    assert.equal(downloads, 2);
    assert.match(await page.locator("#opt-whisper-model option").first().textContent(), /q5_0 · installed/);
    // A missing model starts a download immediately and replays the requested job once.
    model.installed = false;
    model.progress = 0;
    await page.reload();
    await box.getByRole("button", { name: "Download", exact: true }).waitFor();
    assert.equal(downloads, 2);
    let posts = 0;
    await page.route("**/api/jobs", route => {
      if (route.request().method() !== "POST") return route.continue();
      posts++;
      if (posts === 1) return route.fulfill({ status: 422, json: { code: "model_required", model_id: id } });
      assert.equal(route.request().postDataJSON().whisper_model, id);
      return route.fulfill({ status: 422, json: { error: "Test job resumed" } });
    });
    await page.locator("#upload-files").setInputFiles(clip);
    await page.locator('#setup-file[data-file-state="ready"]').waitFor();
    await page.locator("#btn-run").click();
    await active.waitFor();
    Object.assign(model, { downloading: false, installed: true, partial_bytes: 0 });
    await page.locator("#run-err").filter({ hasText: "Test job resumed" }).waitFor();
    assert.equal(posts, 2);
    assert.equal(downloads, 3);
    assert.deepEqual(errors, []);
  } finally {
    await page.close();
  }
}
