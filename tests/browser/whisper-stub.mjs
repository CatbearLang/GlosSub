#!/usr/bin/env node
// Read the actual PCM produced by GlosSub. The fixtures pair a tone with silence.
// Returning a transcript for silence would hide a wrong FFmpeg track mapping.
import { readFileSync, writeFileSync } from "node:fs";

const arg = flag => process.argv[process.argv.indexOf(flag) + 1];
const wav = readFileSync(arg("-f"));
let peak = 0;
for (let i = 44; i + 1 < wav.length; i += 2) peak = Math.max(peak, Math.abs(wav.readInt16LE(i)));
const offsets = { from: 0, to: 1800 };
const text = "おはようございます。";
const segment = { text, offsets, tokens: [{ text, offsets, p: 1 }] };
writeFileSync(arg("-of") + ".json", JSON.stringify({
  result: { language: "ja" },
  transcription: peak > 500 ? [segment] : [],
}));
