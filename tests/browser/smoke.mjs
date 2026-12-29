// End-to-end contract test. Only the two inference engines are replaced.
import assert from "node:assert/strict";
import { firstRun } from "./first-run.mjs";
import { execFileSync, spawn } from "node:child_process";
import { once } from "node:events";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { chromium } from "playwright";

const dir = mkdtempSync(join(tmpdir(), "glossub-web-"));
const bin = resolve(process.env.GLOSSUB_BIN || join(import.meta.dirname, "../../target/debug/glossub"));
const ja = "おはようございます。";
const es = "Buenos días.";
let glossCalls = 0;
let refuseFirst = true;
const translationCalls = [];
const provider = createServer(async (req, res) => {
  res.setHeader("Content-Type", "application/json");
  const reply = data => res.end(JSON.stringify(data));
  if (req.url === "/v1/models") return reply({ data: [{ id: "test" }] });
  if (req.url !== "/v1/chat/completions") return res.writeHead(404).end();
  let body = "";
  for await (const chunk of req) body += chunk;
  const { messages, response_format } = JSON.parse(body);
  const prompt = messages.at(-1).content;
  let answer;
  if (!response_format?.json_schema) return res.writeHead(400).end("Missing schema");
  if (response_format.json_schema.name === "translation_subtitle_batch") {
    const ids = JSON.parse(prompt.match(/TARGET_CUES ids: (\[.*?\])/)[1]);
    translationCalls.push(ids);
    if (refuseFirst && ids.includes(0)) {
      res.statusCode = 422;
      return reply({ error: { message: "Local provider refused cue 0" } });
    }
    answer = { items: ids.map(i => ({ i, t: "Frase " + i, n: null })) };
  } else if (response_format.json_schema.name === "gloss_explanation") {
    glossCalls++;
    answer = {
      surface: prompt.match(/CLICKED_EXPRESSION: (.+)/)[1], lemma: "おはよう",
      reading: "ohayō gozaimasu", pos: "saludo", register: "polite",
      contextual_meaning: "Buenos días", literal_meaning: "Saludo de la mañana",
      grammar_note: "ございます le da un tono cortés.", example_src: ja, example_tgt: es,
    };
  } else if (response_format.json_schema.name === "combined_subtitle_batch") {
    const tokens = [...prompt.matchAll(/(\d+):[^\s]/g)].map(m => Number(m[1]));
    answer = { items: [{ i: 0, t: es, g: [{ s: tokens, t: es }], n: null }] };
  } else {
    return res.writeHead(400).end("Unexpected request");
  }
  reply({ model: "test", choices: [{ message: { content: JSON.stringify(answer) } }] });
});

function makeClip(name, tracks) {
  const args = ["-v", "error", "-f", "lavfi", "-i", "color=s=320x180:r=10:d=2",
    "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
    "-f", "lavfi", "-i", "anullsrc=d=2", "-map", "0:v"];
  for (const [i, input] of tracks.entries()) {
    args.push("-map", input + ":a", "-metadata:s:a:" + i, "language=" + (input === 1 ? "jpn" : "eng"),
      "-disposition:a:" + i, i === 1 ? "default" : "0");
  }
  execFileSync("ffmpeg", [...args, "-c:v", "libx264", "-c:a", "aac", join(dir, name)]);
}

function checkAudio(path) {
  const pcm = execFileSync("ffmpeg", ["-v", "error", "-i", path, "-ar", "8000", "-ac", "1", "-f", "s16le", "-"]);
  assert(pcm.length > 8000 && pcm.some((_, i) => i % 2 === 0 && pcm.readInt16LE(i) > 500),
    "Playback/export selected a silent track");
}

let server, browser, page;
try {
  provider.listen(0, "127.0.0.1");
  await once(provider, "listening");
  mkdirSync(join(dir, "models"));
  writeFileSync(join(dir, "models/ggml-tiny.bin"), "stub");
  writeFileSync(join(dir, "config.toml"), `
[server]
allowed_roots = [${JSON.stringify(dir)}]
[whisper]
backend = "cli"
default_model = ${JSON.stringify(join(dir, "models/ggml-tiny.bin"))}
cli_binary_path = ${JSON.stringify(join(import.meta.dirname, "whisper-stub.mjs"))}
[translation]
default_provider_id = "fixture"
default_source_lang = "ja"
default_target_lang = "es"
default_layout = "aligned"
batch_size = 3
enable_show_bible = false
concurrency = 1
[[providers]]
id = "fixture"
kind = "open_ai_compat"
display_name = "Local test provider"
model = "test"
base_url = "http://127.0.0.1:${provider.address().port}/v1"
`);
  makeClip("single.mp4", [1]);
  makeClip("double.mp4", [1, 2]);
  makeClip("alternate.mp4", [2, 1]);
  makeClip("silent.mp4", []);
  writeFileSync(join(dir, "silent.srt"), "1\n00:00:00,000 --> 00:00:01,800\n" + ja + "\n");

  server = spawn(bin, ["serve", "--port", "0"], {
    env: { HOME: dir, GLOSSUB_HOME: dir, PATH: process.env.PATH },
    stdio: ["ignore", "pipe", "inherit"],
  });
  const lines = createInterface({ input: server.stdout });
  let url;
  for await (const line of lines) {
    url = line.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0];
    if (url) break;
  }
  assert(url, "GlosSub failed to start");
  browser = await chromium.launch({ channel: "chrome" });
  await firstRun(browser, url, join(dir, "single.mp4"));
  page = await browser.newPage({ viewport: { width: 1280, height: 900 }, reducedMotion: "reduce" });
  page.setDefaultTimeout(12000);
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  const el = sel => page.locator(sel);
  await page.goto(url);
  await el('#opt-provider option[value="fixture"]').waitFor({ state: "attached" });
  assert.equal(await el("#source-lang").inputValue(), "ja");
  assert.equal(await el("#target-lang").inputValue(), "es");
  await el("#more-options summary").click();

  async function generate(file, ordinal, upload = false) {
    if (await el("#results-panel").isVisible()) await el("#btn-new-video").click();
    if (upload) {
      await el("#upload-files").setInputFiles(join(dir, file));
    } else {
      await el("#quick-path-input").fill(join(dir, file));
      await el("#btn-use-path").click();
    }
    // The initial "Main audio" placeholder also has value="0". Wait until the
    // upload and both probes have settled before checking the selected file.
    await page.waitForFunction(name => document.querySelector("#chosen").textContent === name
      && document.querySelector("#setup-file").dataset.fileState === "ready"
      && document.querySelector("#audio-track").options.length > 0, file);
    if (ordinal == null) {
      await el("#audio-track").getByText("No audio tracks").waitFor({ state: "attached" });
      assert(await el("#btn-run").isDisabled());
      await el('input[name="source-mode"][value="sidecar"]').check();
      await el("#subtitle-source").selectOption({ index: 1 });
    } else {
      await el('#audio-track option[value="' + ordinal + '"]').waitFor({ state: "attached" });
      const label = await el("#audio-track option").nth(ordinal).textContent();
      assert.match(label, new RegExp("^Audio " + (ordinal + 1) + " · Japanese"));
      await el("#audio-track").selectOption(String(ordinal));
    }
    const created = page.waitForResponse(r => r.url() === url + "/api/jobs" && r.request().method() === "POST");
    await el("#btn-run").click();
    const response = await created;
    assert.equal(response.status(), 202);
    const { job } = await response.json();
    assert.equal(job.audio_track, ordinal ?? 0);
    await page.waitForSelector('#main-content:is([data-phase="ready"], [data-phase="error"])');
    assert.equal(await el("#main-content").getAttribute("data-phase"), "ready",
      await el("#processing-stage").textContent());
    await page.waitForFunction(() => document.querySelector("#preview").readyState >= 1);
    assert.match(await el("#transcript-list").innerText(), /Buenos días/);
    console.log("PASS", file, ordinal == null ? "sidecar" : "audio " + ordinal);
    return job;
  }

  await generate("single.mp4", 0, true);
  const job = await generate("double.mp4", 0);
  const preview = new URL(await el("#preview").getAttribute("src"), url);
  checkAudio(preview.searchParams.get("path"));
  const range = await page.request.get(preview.href, { headers: { Range: "bytes=100-199" } });
  assert.equal(range.status(), 206);
  assert.deepEqual(await range.body(), readFileSync(preview.searchParams.get("path")).subarray(100, 200));
  const burn = page.waitForEvent("download");
  await el("#btn-burn-mp4").click();
  checkAudio(await (await burn).path());
  console.log("PASS range and burned MP4");

  const token = el("#cue-preview .gloss-token").first();
  for (const cached of [false, true]) {
    const gloss = page.waitForResponse(r => r.url().endsWith("/gloss"));
    await token.click();
    const result = await gloss;
    assert.equal(result.status(), 200);
    assert.equal((await result.json()).cached, cached);
    await el("#gloss-body").waitFor();
    assert.equal(await el("#gloss-cached").isVisible(), cached);
    if (!cached) {
      const shell = await el("#player-shell").boundingBox();
      const card = await el("#gloss-popover").boundingBox();
      assert(card.y >= shell.y && card.y + card.height <= shell.y + shell.height);
      await el("#btn-gloss-close").click();
      await page.setViewportSize({ width: 390, height: 844 });
    }
  }
  assert.equal(glossCalls, 1);
  const saved = page.waitForResponse(r => r.url().endsWith("/vocab") && r.request().method() === "POST");
  await el("#btn-gloss-save").click();
  assert.equal((await saved).status(), 201);
  await el("#btn-gloss-close").click();
  await page.setViewportSize({ width: 1280, height: 900 });
  await el("#nav-vocab").click();
  await el("#vocab-list li").first().waitFor();
  const exported = page.waitForEvent("download");
  await el("#btn-vocab-export").click();
  const rows = readFileSync(await (await exported).path(), "utf8").trim().split("\n").filter(s => !s.startsWith("#"));
  assert.equal(rows.length, 1);
  const fields = rows[0].split("\t");
  assert.equal(fields.length, 8);
  assert.equal(fields[2], "Buenos días");
  assert.equal(fields[6], es);
  console.log("PASS gloss, cache, vocabulary and Anki");

  await el("#nav-watch").click();
  await el("#results-panel").waitFor();
  await el("#editor-panel summary").click();
  const translation = el(".cue-tgt-input").first();
  await translation.fill("¡Buenos días!");
  await el("#btn-undo").click();
  assert.equal(await translation.inputValue(), es);
  await el("#btn-redo").click();
  assert.equal(await translation.inputValue(), "¡Buenos días!");
  const edited = page.waitForResponse(r => r.request().method() === "PUT" && r.url().endsWith("/cues"));
  await el("#cue-save").click();
  assert.equal((await edited).status(), 200);
  for (const fmt of ["ass", "srt", "vtt", "json"]) {
    const response = await page.request.get(url + "/api/jobs/" + job.id + "/export/" + fmt);
    assert.equal(response.status(), 200);
    assert.match(await response.text(), /¡Buenos días!/);
  }
  console.log("PASS editor, undo, redo, save and four exports");
  await generate("alternate.mp4", 1);
  checkAudio(new URL(await el("#preview").getAttribute("src"), url).searchParams.get("path"));
  // Select silence deliberately and ensure the job explains what happened.
  await el("#btn-new-video").click();
  await el("#audio-track").selectOption("0");
  await el("#btn-run").click();
  await el('#main-content[data-phase="error"]').waitFor();
  assert.match(await el("#processing-stage").innerText(), /no spoken dialogue on audio track 1/);
  assert.doesNotMatch(await el("#processing-detail").innerText(), /Install FFmpeg/);
  await el("#flow-new-file").click();
  await generate("silent.mp4", null);
  // A 422 on one cue used to drop the JSON schema for all seven batches.
  // Use synthetic subtitles so CI never needs a private recording or Apple models.
  const cueLines = Array.from({ length: 21 }, (_, i) => {
    const ss = String(i * 2).padStart(2, "0");
    return (i + 1) + "\n00:00:" + ss + ",000 --> 00:00:" + ss + ",900\n" + ja + i + "\n";
  });
  const fixture = join(dir, "seven-batches.srt");
  writeFileSync(fixture, cueLines.join("\n"));
  await el("#btn-new-video").click();
  await el("#quick-path-input").fill(fixture);
  await el("#btn-use-path").click();
  await page.waitForFunction(() => document.querySelector("#chosen").textContent === "seven-batches.srt"
    && document.querySelector("#setup-file").dataset.fileState === "ready");
  await el("#opt-align").uncheck();
  await el("#btn-run").click();
  await el('#main-content[data-phase="error"]').waitFor();
  assert.match(await el("#processing-stage").innerText(), /Local provider refused cue 0/);
  assert.deepEqual(translationCalls.at(-1), [18, 19, 20]);
  refuseFirst = false;
  translationCalls.length = 0;
  const retried = page.waitForResponse(r => r.url().endsWith("/retry"));
  await el("#flow-retry").click();
  const retryId = (await (await retried).json()).job_id;
  await el('#main-content[data-phase="ready"]').waitFor();
  assert.deepEqual(translationCalls, [[0]], "Retry must reuse the 20 successful translations");
  const retryExport = await page.request.get(url + "/api/jobs/" + retryId + "/export/json");
  assert.equal(retryExport.status(), 200);
  assert.deepEqual((await retryExport.json()).cues.map(c => c.translation),
    cueLines.map((_, i) => "Frase " + i));
  console.log("PASS seven batches, isolated 422, checkpoint retry and complete JSON");
  assert.deepEqual(errors, []);
} catch (error) {
  if (page) console.error((await page.locator("body").innerText()).slice(-1200));
  throw error;
} finally {
  await browser?.close();
  if (server?.exitCode === null && server.kill("SIGTERM")) await once(server, "exit");
  provider.close();
  rmSync(dir, { recursive: true, force: true });
}
