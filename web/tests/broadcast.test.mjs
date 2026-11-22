import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import ts from "typescript";

const source = await readFile(new URL("../src/lib/broadcast.ts", import.meta.url), "utf8");
const { outputText } = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ES2022, target: ts.ScriptTarget.ES2022 },
});
const { getBroadcastInfo, broadcastVideoSec, formatBroadcastTime } = await import(
  `data:text/javascript;base64,${Buffer.from(outputText).toString("base64")}`,
);

test("360-m1 R11 at 00:41.3 resolves to Bilibili P1 ~20:07 with verified anchor and YouTube backup", () => {
  assert.equal(broadcastVideoSec("360-m1", 11, 41_300), 1207);
  assert.equal(formatBroadcastTime(1207), "20:07");
  const info = getBroadcastInfo("360-m1", 11, 41_300);
  assert.ok(info);
  assert.equal(info.anchored, true);
  assert.equal(info.page, 1);
  assert.equal(info.formattedTime, "20:07");
  assert.match(info.embedUrl, /bvid=BV1EvME66EYt&cid=39789726209&page=1&t=1207&autoplay=0/);
  assert.match(info.externalUrl, /BV1EvME66EYt\/\?p=1&t=1207$/);
  assert.equal(info.youtubeUrl, "https://www.youtube.com/watch?v=_m70tneb5_k");
});

test("360-m1 R02 resolves to anchor 01:11; unanchored rounds and 360-m2 fall back to map-level entry", () => {
  const r2 = getBroadcastInfo("360-m1", 2, 0);
  assert.equal(r2.anchored, true);
  assert.equal(r2.formattedTime, "01:11");

  const r3 = getBroadcastInfo("360-m1", 3, 25_000);
  assert.equal(r3.anchored, false);
  assert.equal(r3.videoSec, null);
  assert.equal(r3.page, 1);
  assert.doesNotMatch(r3.embedUrl, /&t=/);

  const m2 = getBroadcastInfo("360-m2", 1, 15_000);
  assert.equal(m2.anchored, false);
  assert.equal(m2.page, 2);
  assert.match(m2.embedUrl, /cid=39790513783&page=2&autoplay=0$/);
});

test("unregistered match returns null instead of faking a broadcast source", () => {
  assert.equal(getBroadcastInfo("999-m1", 1, 0), null);
  assert.equal(broadcastVideoSec("999-m1", 1, 15_000), null);
});
