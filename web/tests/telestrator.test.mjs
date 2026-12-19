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
const playbookUrl = await loadTsModule("../src/lib/playbookExport.ts", {
  '"./display"': JSON.stringify(displayUrl),
  '"./telestrator"': JSON.stringify(telestratorUrl),
});

const { computeMapLayout, canvasPointToUnit } = await import(telestratorUrl);
const { formatNoteMarkdown, formatAllNotesMarkdown } = await import(playbookUrl);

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
