import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import ts from "typescript";

async function loadTsModule(relPath, replacements = {}) {
  let source = await readFile(new URL(relPath, import.meta.url), "utf8");
  for (const [from, to] of Object.entries(replacements)) {
    source = source.replaceAll(from, to);
  }
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.ES2022, target: ts.ScriptTarget.ES2022 },
  });
  return `data:text/javascript;base64,${Buffer.from(outputText).toString("base64")}`;
}

const displayUrl = await loadTsModule("../src/lib/display.ts");
const telestratorUrl = await loadTsModule("../src/lib/telestrator.ts");
const studioStoreUrl = await loadTsModule("../src/lib/studioStore.ts", {
  '"./telestrator"': JSON.stringify(telestratorUrl),
});
const playbookUrl = await loadTsModule("../src/lib/playbookExport.ts", {
  '"./display"': JSON.stringify(displayUrl),
  '"./telestrator"': JSON.stringify(telestratorUrl),
});

const { computeMapLayout, canvasPointToUnit } = await import(telestratorUrl);
const { buildClipRef, clampClipWindow, clipRefId, expandWindowForMoment, noteMatchesClip } = await import(studioStoreUrl);
const { formatNoteMarkdown, formatAllNotesMarkdown, fitContainRect } = await import(playbookUrl);

test("canvasPointToUnit maps center and corners accurately at zoom 1x and 2x", () => {
  const layout1 = computeMapLayout(600, 600, "replay", { zoom: 1, panX: 0, panY: 0 });
  assert.deepEqual(canvasPointToUnit(300, 300, 600, 600, { zoom: 1, panX: 0, panY: 0 }), [0.5, 0.5]);
  const topLeft = canvasPointToUnit(layout1.ox, layout1.oy, 600, 600, { zoom: 1, panX: 0, panY: 0 });
  assert.deepEqual(topLeft, [0, 0]);

  const vp2 = { zoom: 2, panX: 40, panY: -20 };
  const layout2 = computeMapLayout(600, 600, "replay", vp2);
  const mid2 = canvasPointToUnit(layout2.ox + layout2.side * 0.25, layout2.oy + layout2.side * 0.75, 600, 600, vp2);
  assert.ok(Math.abs(mid2[0] - 0.25) < 0.002);
  assert.ok(Math.abs(mid2[1] - 0.75) < 0.002);
});

test("formatNoteMarkdown and formatAllNotesMarkdown produce structured briefs", () => {
  const sample = {
    id: "n1",
    title: "Sunset A点夹击",
    note: "双烟封锁后快速清点",
    created: "2026-12-19T12:00:00Z",
    snapshot: { title: "首杀转化率", hit: 7, den: 10, scopeLabel: "WOL · Sunset" },
    clips: [
      {
        mapId: "360-m1",
        mapName: "sunset",
        roundNum: 11,
        tMs: 15000,
        startMs: 10000,
        endMs: 23000,
        kind: "kill",
        label: "首杀失利",
      },
    ],
    at: { mapId: "360-m1", mapName: "sunset", roundNum: 11, ms: 15200 },
  };
  const md = formatNoteMarkdown(sample);
  assert.ok(md.includes("## Sunset A点夹击"));
  assert.ok(md.includes("`7 / 10`"));
  assert.ok(md.includes("R11"));
  assert.ok(md.includes("首杀失利"));

  const all = formatAllNotesMarkdown([sample]);
  assert.ok(all.includes("共 1 条记录"));
  assert.ok(formatAllNotesMarkdown([]).includes("暂无笔记"));
});

test("formatNoteMarkdown escapes HTML/pipes/newlines and fitContainRect preserves aspect ratio", () => {
  const note = {
    id: "n2",
    title: "Test <script>alert(1)</script>",
    note: "Line 1\n**bold** `code`",
    created: "2026-12-19T12:00:00Z",
    snapshot: { title: "M | A", hit: 1, den: 2, scopeLabel: "S <x>" },
    clips: [
      {
        mapId: "360-m1",
        mapName: "sunset",
        roundNum: 2,
        tMs: 1000,
        startMs: 0,
        endMs: 5000,
        kind: "kill",
        label: "A | B\n<img onerror=1>",
      },
    ],
  };
  const md = formatNoteMarkdown(note);
  assert.ok(!md.includes("<script>"));
  assert.ok(!md.includes("<img "));
  assert.ok(md.includes("A \\| B &lt;img"));

  const sq = fitContainRect(800, 800, 768, 420);
  assert.equal(sq.width, 420);
  assert.equal(sq.height, 420);
  assert.equal(sq.x, Math.round((768 - 420) / 2));

  const nonSq = canvasPointToUnit(400, 200, 800, 400, { zoom: 1, panX: 0, panY: 0 });
  assert.deepEqual(nonSq, [0.5, 0.5]);
});

test("buildClipRef clamps late-round deaths and noteMatchesClip distinguishes same-round clips", () => {
  const late = buildClipRef({
    mapId: "360-m1",
    mapName: "sunset",
    roundNum: 8,
    tMs: 65920,
    durationMs: 72231,
    kind: "kill",
    actorId: "e1",
    targetId: "p1",
  });
  assert.ok(late.endMs <= 72231);
  assert.ok(late.startMs < late.endMs);

  const clamped = clampClipWindow(72200, 80000, 72231);
  assert.ok(clamped.startMs < clamped.endMs && clamped.endMs <= 72231);

  const clipA = buildClipRef({
    mapId: "360-m1",
    roundNum: 8,
    tMs: 12000,
    durationMs: 72231,
    kind: "kill",
    actorId: "e1",
    targetId: "p1",
  });
  const clipB = buildClipRef({
    mapId: "360-m1",
    roundNum: 8,
    tMs: 52000,
    durationMs: 72231,
    kind: "kill",
    actorId: "e2",
    targetId: "p2",
  });
  assert.notEqual(clipRefId(clipA), clipRefId(clipB));

  const noteWithId = {
    at: { mapId: "360-m1", roundNum: 8, ms: 12500, clipId: clipRefId(clipA) },
  };
  assert.deepEqual(noteMatchesClip(noteWithId, clipA), { matched: true, restoreMs: 12500 });
  assert.deepEqual(noteMatchesClip(noteWithId, clipB), { matched: false, restoreMs: clipB.startMs });

  const legacyNote = { at: { mapId: "360-m1", roundNum: 8, ms: 12500 } };
  assert.equal(noteMatchesClip(legacyNote, clipA).matched, true);
  assert.equal(noteMatchesClip(legacyNote, clipB).matched, false);

  // Round-3 P1 regression: 360-m1 R8 death clip (28.373s -> [23373, 36373]), seek to plant 50.526s
  const deathClip = buildClipRef({
    mapId: "360-m1",
    roundNum: 8,
    tMs: 28373,
    durationMs: 72231,
    kind: "kill",
    actorId: "e1",
    targetId: "p1",
  });
  assert.deepEqual([deathClip.startMs, deathClip.endMs], [23373, 36373]);
  // Unexpanded window with out-of-window note.at.ms MUST NOT match or inject drawings
  const outOfWindowNote = {
    at: { mapId: "360-m1", roundNum: 8, ms: 50526, clipId: clipRefId(deathClip) },
  };
  assert.deepEqual(noteMatchesClip(outOfWindowNote, deathClip), { matched: false, restoreMs: 23373 });
  // expandWindowForMoment expands to contain 50526ms, and noteMatchesClip restores exact 50526ms
  const expanded = expandWindowForMoment(deathClip.startMs, deathClip.endMs, 50526, 72231);
  assert.ok(expanded.startMs <= 50526 && expanded.endMs >= 50526 && expanded.endMs <= 72231);
  const expandedClip = { ...deathClip, startMs: expanded.startMs, endMs: expanded.endMs };
  assert.deepEqual(noteMatchesClip(outOfWindowNote, expandedClip), { matched: true, restoreMs: 50526 });
});
