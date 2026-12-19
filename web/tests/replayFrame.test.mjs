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
const projectionUrl = await loadTsModule("../src/lib/projection.ts");
const replayFrameUrl = await loadTsModule("../src/lib/replayFrame.ts", {
  '"./display"': JSON.stringify(displayUrl),
  '"./projection"': JSON.stringify(projectionUrl),
});
const vlrApiStub = `data:text/javascript;base64,${Buffer.from("export const vlrApi = {};").toString("base64")}`;
const apiUrl = await loadTsModule("../src/api.ts", {
  '"./vlrApi"': JSON.stringify(vlrApiStub),
});

const { ribToUnit } = await import(projectionUrl);
const {
  interpolateHeading,
  posAt,
  stateAt,
  abilitiesAt,
  computeMapFrame,
  computeStoryboardFrame,
  findTurningPoints,
  hasDiscreteEventBetween,
  resolveEventWpAttribution,
  clampViewport,
  zoomViewportAt,
  findHitPlayer,
  DEFAULT_VIEWPORT,
} = await import(replayFrameUrl);

const { agentInitials, agentKey, agentPortraitUrl, agentTint, weaponName } = await import(displayUrl);
const { ApiError, isBackendStartingError } = await import(apiUrl);

const sampleReplay = {
  map_id: "360-m1",
  map_name: "haven",
  map_number: 1,
  series_id: 360,
  event_name: "VCT",
  match_name: "WOL vs TEC",
  start_date: "2026-07-09",
  teams: ["WOL", "TEC"],
  round_num: 1,
  attacker: "A",
  winner: "A",
  win_type: "opponentEliminated",
  score_before: [0, 0],
  freeze_ms: 28500,
  duration_ms: 45000,
  terminal_action_ms: 45000,
  geometry: {
    map_name: "haven",
    bounds: { min: { x: 0, y: 0 }, max: { x: 1000, y: 1000 } },
    sites: [],
  },
  players: {
    p1: { id: "p1", name: "Spring", team: "A", agent: "jett" },
    p2: { id: "p2", name: "Rb", team: "B", agent: "omen" },
  },
  tracks: {
    p1: {
      p: [
        [0, 100, 100, 1, 0],
        [1000, 200, 100, 1, 0],
        [2000, 300, 100, 1, 0],
      ],
      s: [[0, 1, 100, 50, "vandal", 800, 3900]],
    },
    p2: {
      p: [[0, 800, 800, -1, 0]],
      s: [
        [0, 1, 100, 50, "phantom", 400, 3900],
        [1500, 0, 0, 0, null, 400, 0],
      ],
    },
  },
  events: [
    { t_ms: 29500, action_ms: 1000, type: "ability", actor_id: "p1", target_id: "", weapon: null, ability: "tailwind", pos: [200, 100], target_pos: null },
    { t_ms: 30000, action_ms: 1500, type: "kill", actor_id: "p1", target_id: "p2", weapon: "vandal", ability: null, pos: [250, 100], target_pos: [800, 800] },
  ],
};

test("computeMapFrame interpolates positions, carries agent id, and filters cast marks", () => {
  const frame = computeMapFrame(sampleReplay, 1500, { showTrails: true, showCasts: false });
  assert.equal(frame.players.length, 2);
  const p1 = frame.players.find(p => p.id === "p1");
  const p2 = frame.players.find(p => p.id === "p2");
  assert.equal(p1.agent, "jett");
  assert.equal(p1.alive, true);
  const [expX, expY] = ribToUnit(250, 100, sampleReplay.geometry.bounds, "haven");
  assert.ok(Math.abs(p1.x - expX) < 1e-6);
  assert.ok(Math.abs(p1.y - expY) < 1e-6);
  assert.ok(p1.trail.length >= 3);
  assert.equal(p2.agent, "omen");
  assert.equal(p2.alive, false);

  assert.equal(frame.marks.length, 1);
  assert.equal(frame.marks[0].kind, "kill");
  assert.equal(frame.marks[0].age, 0);
  assert.ok(typeof frame.marks[0].fromX === "number" && typeof frame.marks[0].fromY === "number");

  const withCasts = computeMapFrame(sampleReplay, 1500, { showTrails: false, showCasts: true });
  assert.equal(withCasts.marks.length, 2);
  assert.equal(withCasts.players[0].trail, undefined);
});

test("hasDiscreteEventBetween flags kills/plants immediately while ignoring ability casts", () => {
  assert.equal(hasDiscreteEventBetween(sampleReplay.events, 900, 1100), false);
  assert.equal(hasDiscreteEventBetween(sampleReplay.events, 1400, 1500), true);
  assert.equal(hasDiscreteEventBetween(sampleReplay.events, 1500, 1600), false);
});

test("zoomViewportAt keeps cursor point anchored and resets cleanly at 1x", () => {
  const zoomed = zoomViewportAt(DEFAULT_VIEWPORT, 2, 300, 200, 600, 500);
  assert.equal(zoomed.zoom, 2);
  // Cursor at horizontal center (300 of 600) keeps panX == 0
  assert.equal(Math.round(zoomed.panX), 0);
  // Cursor above vertical center (200 of 500 -> dy = -50) shifts panY = +50
  assert.equal(Math.round(zoomed.panY), 50);

  const reset = zoomViewportAt(zoomed, 0.8, 300, 200, 600, 500);
  assert.deepEqual(reset, { zoom: 1, panX: 0, panY: 0 });

  const clamped = clampViewport({ zoom: 2, panX: 9999, panY: -9999 }, 600, 500);
  assert.ok(clamped.panX < 500);
  assert.ok(clamped.panY > -500);
});

test("findHitPlayer returns closest hit within hit radius", () => {
  const hits = [
    { id: "a", x: 100, y: 100, r: 16 },
    { id: "b", x: 110, y: 100, r: 16 },
  ];
  assert.equal(findHitPlayer(hits, 108, 100)?.id, "b");
  assert.equal(findHitPlayer(hits, 200, 200), null);
});

test("agentInitials and agentPortraitUrl normalize agent keys cleanly", () => {
  assert.equal(agentInitials("jett"), "捷");
  assert.equal(agentInitials("omen"), "幽");
  assert.equal(agentInitials("kayo"), "K");
  assert.equal(agentInitials("KAY/O"), "K");
  assert.equal(agentKey("KAY/O"), "kayo");
  assert.equal(agentPortraitUrl("KAY/O"), "/agents/kayo.png");
  assert.equal(agentPortraitUrl("Jett"), "/agents/jett.png");
  assert.equal(agentPortraitUrl(""), null);
  assert.ok(agentTint("viper").startsWith("#"));
  assert.equal(weaponName("bandit"), "经典");
  assert.equal(weaponName("Paint Shells"), "彩雷");
  assert.equal(weaponName("Shock Bolt"), "电击箭");
  assert.equal(weaponName("Hunter's Fury"), "狂猎之怒");
});

test("posAt skips interpolation across >2600ms gaps, stateAt clamps dead HP to 0, abilitiesAt returns empty before first snapshot", () => {
  const gapped = [
    [0, 100, 100, 1, 0],
    [4000, 900, 900, 1, 0],
  ];
  assert.deepEqual(posAt(gapped, 2000), { x: 100, y: 100, vx: 1, vy: 0 });

  const deadState = stateAt([[1000, 0, 50, 0, null, 0, 0]], 1500);
  assert.equal(deadState.alive, false);
  assert.equal(deadState.hp, 0);

  const ab = [[2000, [["dark-cover", 2]]]];
  assert.deepEqual(abilitiesAt(ab, 1500), []);
  assert.deepEqual(abilitiesAt(ab, 2000), [["dark-cover", 2]]);
});

test("isBackendStartingError identifies 5xx and network errors but not 4xx client errors", () => {
  assert.equal(isBackendStartingError(new ApiError("Internal Server Error", 500)), true);
  assert.equal(isBackendStartingError(new ApiError("Bad Gateway", 502)), true);
  assert.equal(isBackendStartingError(new TypeError("Failed to fetch")), true);
  assert.equal(isBackendStartingError(new ApiError("Not Found", 404)), false);
  assert.equal(isBackendStartingError(new ApiError("Bad Request", 400)), false);
});

test("computeMapFrame hides plant countdown mark once defuse or explode occurs", () => {
  const defusedReplay = {
    ...sampleReplay,
    events: [
      { t_ms: 40000, action_ms: 10000, type: "plant", actor_id: "p1", target_id: "", weapon: null, ability: null, pos: [250, 100], target_pos: null },
      { t_ms: 60000, action_ms: 30000, type: "defuse", actor_id: "p2", target_id: "", weapon: null, ability: null, pos: [250, 100], target_pos: null },
    ],
  };
  const midPlant = computeMapFrame(defusedReplay, 20000, { showTrails: false, showCasts: false });
  assert.deepEqual(
    midPlant.marks.map(m => m.kind),
    ["plant"],
  );
  assert.equal(midPlant.marks[0].elapsedMs, 10000);

  const afterDefuse = computeMapFrame(defusedReplay, 30000, { showTrails: false, showCasts: false });
  assert.deepEqual(
    afterDefuse.marks.map(m => m.kind),
    ["defuse"],
  );

  const explodedReplay = {
    ...sampleReplay,
    events: [
      { t_ms: 40000, action_ms: 10000, type: "plant", actor_id: "p1", target_id: "", weapon: null, ability: null, pos: [250, 100], target_pos: null },
      { t_ms: 85000, action_ms: 55000, type: "explode", actor_id: "p1", target_id: "", weapon: null, ability: null, pos: [250, 100], target_pos: null },
    ],
  };
  const afterExplode = computeMapFrame(explodedReplay, 55000, { showTrails: false, showCasts: false });
  assert.deepEqual(
    afterExplode.marks.map(m => m.kind),
    ["explode"],
  );
});

test("interpolateHeading uses shortest-arc slerp without collapsing on 180° turns", () => {
  const [vx, vy] = interpolateHeading(1, 0, -1, 0.01, 0.5);
  assert.ok(Math.abs(Math.hypot(vx, vy) - 1) < 1e-6);
  // Midpoint between east (1,0) and slightly north-of-west (-1,0.01) should point nearly north (0,1).
  assert.ok(vy > 0.99);
});

test("computeMapFrame emits kill tracer progress and ability labels", () => {
  const midTracer = computeMapFrame(sampleReplay, 1610, { showTrails: false, showCasts: false });
  const killMark = midTracer.marks.find(m => m.kind === "kill");
  assert.ok(killMark);
  assert.ok(killMark.progress > 0.45 && killMark.progress < 0.55);

  const castFrame = computeMapFrame(sampleReplay, 1100, { showTrails: false, showCasts: true });
  const ab = castFrame.marks.find(m => m.kind === "ability");
  assert.ok(ab);
  assert.equal(ab.abilityName, "逐风");
});

test("computeStoryboardFrame and findTurningPoints return clean tactical summaries", () => {
  const sb = computeStoryboardFrame(sampleReplay);
  assert.ok(sb.tracks.length >= 1);
  assert.equal(sb.marks.filter(m => m.kind === "kill").length, 1);

  const pts = [
    { t_ms: 29000, action_s: 0.5, p_atk: 0.5, is_terminal: false },
    { t_ms: 31000, action_s: 2.0, p_atk: 0.82, is_terminal: false },
  ];
  const tps = findTurningPoints(pts, sampleReplay.events, "atk", 2);
  assert.equal(tps.length, 1);
  assert.ok(Math.abs(tps[0].deltaView - 0.32) < 1e-6);

  const defTps = findTurningPoints(pts, sampleReplay.events, "def", 2);
  assert.ok(Math.abs(defTps[0].deltaView + 0.32) < 1e-6);

  // Reject cross-gap attribution (> 1500ms between bracketing snapshots)
  const gappedPts = [
    { t_ms: 29000, action_s: 0.2, p_atk: 0.2, is_terminal: false },
    { t_ms: 33000, action_s: 4.2, p_atk: 0.9, is_terminal: false },
  ];
  assert.equal(findTurningPoints(gappedPts, sampleReplay.events, "atk", 2).length, 0);

  // Storyboard splits tracks across gaps > 2600ms
  const gappedReplay = {
    ...sampleReplay,
    duration_ms: 10000,
    terminal_action_ms: 10000,
    tracks: {
      ...sampleReplay.tracks,
      p1: {
        ...sampleReplay.tracks.p1,
        s: [[0, 1, 100, 50, "vandal", 1000, 3900]],
        p: [
          [0, 0, 0, 1, 0],
          [1000, 100, 0, 1, 0],
          [6000, 500, 500, 1, 0],
          [7000, 600, 500, 1, 0],
        ],
      },
    },
  };
  const gappedSb = computeStoryboardFrame(gappedReplay);
  const tr1 = gappedSb.tracks.find(t => t.id === "p1");
  assert.ok(tr1 && tr1.segments.length === 2);

  // Zero-vector safety in interpolateHeading
  const [zx, zy] = interpolateHeading(0, 0, 0, 1, 0.5);
  assert.ok(Number.isFinite(zx) && Number.isFinite(zy));
});

test("resolveEventWpAttribution and findTurningPoints share gap guard and sharedCount", () => {
  const twoKills = [
    {
      t_ms: 29500,
      action_ms: 1000,
      type: "kill",
      actor_id: "p1",
      target_id: "p2",
      pos: [0, 0],
      target_pos: [100, 100],
      weapon: "vandal",
      ability: null,
    },
    {
      t_ms: 29900,
      action_ms: 1400,
      type: "kill",
      actor_id: "p1",
      target_id: "p3",
      pos: [0, 0],
      target_pos: [120, 120],
      weapon: "vandal",
      ability: null,
    },
  ];
  const pts = [
    { t_ms: 29000, action_s: 0.5, p_atk: 0.5, is_terminal: false },
    { t_ms: 30500, action_s: 2.0, p_atk: 0.9, is_terminal: false },
  ];
  const attrMap = resolveEventWpAttribution(pts, twoKills, "atk");
  assert.equal(attrMap.get(twoKills[0])?.sharedCount, 2);
  assert.equal(attrMap.get(twoKills[1])?.sharedCount, 2);
  const tps = findTurningPoints(pts, twoKills, "atk", 2);
  assert.equal(tps.length, 1);
  assert.equal(tps[0].sharedCount, 2);

  // Gap > 1500ms rejects attribution identically for both functions
  const gappedPts = [
    { t_ms: 29000, action_s: 0.5, p_atk: 0.5, is_terminal: false },
    { t_ms: 33000, action_s: 4.5, p_atk: 0.9, is_terminal: false },
  ];
  assert.equal(resolveEventWpAttribution(gappedPts, twoKills, "atk").size, 0);
  assert.equal(findTurningPoints(gappedPts, twoKills, "atk", 2).length, 0);
});
