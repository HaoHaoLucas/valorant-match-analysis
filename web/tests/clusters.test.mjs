import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import ts from "typescript";

async function loadTs(relPath) {
  const src = await readFile(new URL(relPath, import.meta.url), "utf8");
  return ts.transpileModule(src, {
    compilerOptions: { module: ts.ModuleKind.ES2022, target: ts.ScriptTarget.ES2022 },
  }).outputText;
}

const projectionJs = await loadTs("../src/lib/projection.ts");
const stanceModelJs = await loadTs("../src/views/stanceModel.ts");
const clustersRaw = await loadTs("../src/lib/clusters.ts");

const projUrl = `data:text/javascript;base64,${Buffer.from(projectionJs).toString("base64")}`;
const stanceUrl = `data:text/javascript;base64,${Buffer.from(stanceModelJs).toString("base64")}`;
const clustersPatched = clustersRaw
  .replace(/from\s+["']\.\/projection["']/, `from "${projUrl}"`)
  .replace(/from\s+["']\.\.\/views\/stanceModel["']/, `from "${stanceUrl}"`);
const { computeFormationClusters } = await import(
  `data:text/javascript;base64,${Buffer.from(clustersPatched).toString("base64")}`,
);

function makePayload() {
  const players = [0, 1, 2, 3, 4].map(i => ({ player_id: `p${i}`, name: `Player${i}`, agent: "viper" }));
  const lineup = { id: "L1", n_maps: 1, n_rounds: 6, player_ids: [0, 1, 2, 3, 4] };
  // Rounds 0,1 = DEF setup A; Rounds 2,3 = DEF setup B; Round 4 = DEF with 1 dead before 15s (excluded); Round 5 = ATK (separated)
  const rounds = [
    { key: "m1:1", map_id: "m1", round_num: 1, lineup_id: "L1", end_s: 50, side: "def", won: true },
    { key: "m1:2", map_id: "m1", round_num: 2, lineup_id: "L1", end_s: 50, side: "def", won: false },
    { key: "m1:3", map_id: "m1", round_num: 3, lineup_id: "L1", end_s: 50, side: "def", won: true },
    { key: "m1:4", map_id: "m1", round_num: 4, lineup_id: "L1", end_s: 50, side: "def", won: true },
    { key: "m1:5", map_id: "m1", round_num: 5, lineup_id: "L1", end_s: 50, side: "def", won: false },
    { key: "m1:13", map_id: "m1", round_num: 13, lineup_id: "L1", end_s: 50, side: "atk", won: true },
  ];
  const setupA = [
    [100, 100], [120, 140], [500, 500], [820, 820], [860, 840],
  ];
  const setupB = [
    [880, 150], [860, 200], [520, 480], [180, 820], [150, 850],
  ];
  const rows = [];
  const life_states = [];
  for (let rIdx = 0; rIdx < rounds.length; rIdx++) {
    const coords = rIdx <= 1 ? setupA : setupB;
    const jitter = rIdx % 2 === 0 ? 0 : 12;
    for (let p = 0; p < 5; p++) {
      life_states.push({ t: 0, round_idx: rIdx, player_idx: p, alive: true });
      if (rIdx === 4 && p === 2) {
        life_states.push({ t: 10, round_idx: rIdx, player_idx: p, alive: false });
      }
      rows.push({ t: 15, round_idx: rIdx, player_idx: p, x: coords[p][0] + jitter, y: coords[p][1] + jitter, z: 0 });
    }
  }
  return {
    players,
    lineups: [lineup],
    rounds,
    rows,
    kills: [],
    deaths: [],
    life_states,
    geometry: {
      map_name: "sunset",
      bounds: { min: { x: 0, y: 0 }, max: { x: 1000, y: 1000 } },
      sites: [],
      atk_spawn: null,
      def_spawn: null,
    },
    default_lineup_id: "L1",
    t_max: 60,
    note: "",
  };
}

test("computeFormationClusters excludes <5-alive rounds, separates ATK/DEF, and clusters setups deterministically", () => {
  const payload = makePayload();
  const res = computeFormationClusters(payload, { seconds: 15, k: 2 });
  assert.equal(res.total, 6);
  assert.equal(res.eligible, 5);
  assert.equal(res.excluded, 1);
  assert.equal(res.bySide.def.length, 2);
  assert.equal(res.bySide.atk.length, 1);

  const defMemberRounds = res.bySide.def.map(c => c.members.map(m => m.round_num).sort((a, b) => a - b));
  assert.deepEqual(defMemberRounds.sort((a, b) => a[0] - b[0]), [[1, 2], [3, 4]]);
  assert.deepEqual(res.bySide.atk[0].members.map(m => m.round_num), [13]);
  // Representative is always an actual member round with 5 points
  for (const c of res.items) {
    assert.ok(c.members.some(m => m.round_num === c.representative.round_num));
    assert.equal(c.points.length, 5);
  }
});

test("identity-aligned distance distinguishes swapped player positions", () => {
  const payload = makePayload();
  // Keep only 2 DEF rounds where player 0 and player 4 swap exact coordinates
  payload.rounds = payload.rounds.slice(0, 2);
  payload.rows = [];
  payload.life_states = [];
  const pos = [[100, 100], [300, 300], [500, 500], [700, 700], [900, 900]];
  for (let p = 0; p < 5; p++) {
    payload.life_states.push({ t: 0, round_idx: 0, player_idx: p, alive: true });
    payload.life_states.push({ t: 0, round_idx: 1, player_idx: p, alive: true });
    payload.rows.push({ t: 15, round_idx: 0, player_idx: p, x: pos[p][0], y: pos[p][1], z: 0 });
    const swapped = p === 0 ? 4 : p === 4 ? 0 : p;
    payload.rows.push({ t: 15, round_idx: 1, player_idx: p, x: pos[swapped][0], y: pos[swapped][1], z: 0 });
  }
  const res = computeFormationClusters(payload, { seconds: 15, k: 2 });
  assert.equal(res.bySide.def.length, 2);
});
