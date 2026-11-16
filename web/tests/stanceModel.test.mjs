import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import ts from "typescript";

// Exercise the production model without a browser or an additional test runner.
const source = await readFile(new URL("../src/views/stanceModel.ts", import.meta.url), "utf8");
const { outputText } = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ES2022, target: ts.ScriptTarget.ES2022 },
});
const { areaSignature, indexStances, sliceStances } = await import(
  `data:text/javascript;base64,${Buffer.from(outputText).toString("base64")}`
);

const lineup = { id: "starting-five", n_maps: 1, n_rounds: 1, player_ids: [0, 1, 2, 3, 4] };

function fixture(specs = [{}], times = [10]) {
  const rounds = [];
  const rows = [];
  const life_states = [];
  for (const [round_idx, spec] of specs.entries()) {
    rounds.push({
      key: `360-m1-r${round_idx + 1}`,
      map_id: "360-m1",
      round_num: round_idx + 1,
      lineup_id: spec.lineupId || lineup.id,
      end_s: spec.end ?? 90,
    });
    for (const player_idx of lineup.player_ids) {
      if (!(spec.unknown || []).includes(player_idx)) {
        life_states.push({ t: 0, round_idx, player_idx, alive: !(spec.dead || []).includes(player_idx) });
      }
      for (const t of times) {
        if ((spec.missing || []).includes(player_idx)) continue;
        rows.push({
          t, round_idx, player_idx,
          x: spec.x ?? 100 + player_idx * 20,
          y: 200 + player_idx * 20,
          z: 0,
          area: spec.areas?.[player_idx] ?? "A侧",
        });
      }
    }
    for (const transition of spec.transitions || []) life_states.push({ round_idx, ...transition });
  }
  return {
    players: lineup.player_ids.map((id) => ({ id, name: `Player ${id}` })),
    lineups: [lineup], rounds, rows, life_states,
    kills: [], deaths: [], geometry: {}, default_lineup_id: lineup.id, t_max: 90, note: "",
  };
}

function slice(payload, { selected = lineup.player_ids, t = 10, alive = null, requireAlive = false } = {}) {
  return sliceStances(payload, indexStances(payload), lineup, selected, t, alive, requireAlive);
}

test("a selected dead player stays in the cohort but never appears as a position", () => {
  // The old replay position is deliberately present for the dead player.
  const result = slice(fixture([{ dead: [1] }]), { selected: [0, 1] });
  assert.equal(result.samples.length, 1);
  assert.deepEqual(result.samples[0].slots.map((p) => p.player_idx), [0]);
  assert.equal(result.samples[0].dead, 1);
  assert.equal(result.samples[0].alive, 4);
  assert.equal(result.formations[0].label, "A侧 1");
  assert.equal(result.formations[0].dead, 1);
  assert.equal(result.missing, 0);
});

test("require all selected alive excludes only rounds with a selected casualty", () => {
  const result = slice(fixture([{ dead: [1] }, { dead: [4] }, {}]), {
    selected: [0, 1], requireAlive: true,
  });
  assert.deepEqual(result.samples.map((sample) => sample.roundIdx), [1, 2]);
  assert.ok(result.samples.every((sample) => sample.dead === 0));
  // Team survival distribution remains useful even when the selected cohort is narrower.
  assert.deepEqual(result.aliveCounts, [0, 0, 0, 0, 2, 1]);
});

test("team alive filter counts the entire lineup independently of how many players are selected", () => {
  const payload = fixture([{ dead: [1, 2, 3, 4] }, { dead: [2, 3, 4] }, {}]);
  const twoAlive = slice(payload, { selected: [0], alive: 2 });
  assert.deepEqual(twoAlive.samples.map((sample) => sample.roundIdx), [1]);
  assert.equal(twoAlive.samples[0].slots.length, 1);
  assert.equal(twoAlive.samples[0].alive, 2);
  const oneAlive = slice(payload, { selected: [0, 1, 2], alive: 1 });
  assert.deepEqual(oneAlive.samples.map((sample) => sample.roundIdx), [0]);
  assert.equal(oneAlive.samples[0].dead, 2);
  assert.deepEqual(oneAlive.aliveCounts, [0, 1, 1, 0, 0, 1]);
});

test("fractional death and revive timestamps are applied at their exact boundary", () => {
  const payload = fixture([{
    // Keep these out of order to reflect unordered API event collection.
    transitions: [
      { player_idx: 1, t: 12.25, alive: true },
      { player_idx: 1, t: 10.5, alive: false },
    ],
  }], [10.49, 10.5, 11, 12.24, 12.25, 13]);
  const index = indexStances(payload);
  for (const [time, isAlive] of [[10.49, true], [10.5, false], [11, false], [12.24, false], [12.25, true], [13, true]]) {
    const result = sliceStances(payload, index, lineup, [1], time, null, false);
    assert.equal(result.samples.length, 1, `cohort retained at ${time}s`);
    assert.equal(result.samples[0].slots.length, isAlive ? 1 : 0, `position at ${time}s`);
    assert.equal(result.samples[0].dead, isAlive ? 0 : 1, `death count at ${time}s`);
    assert.equal(result.samples[0].alive, isAlive ? 5 : 4, `team survival at ${time}s`);
  }
});

test("unknown life state, missing live position, and ended round are distinct exclusions", () => {
  const result = slice(fixture([
    {},
    { unknown: [4] },
    { missing: [0] },
    { end: 9.99 },
    { lineupId: "substitute-five" },
  ]), { selected: [0] });
  assert.deepEqual(result.samples.map((sample) => sample.roundIdx), [0]);
  assert.equal(result.ongoing, 3);
  assert.equal(result.ended, 1);
  assert.equal(result.unknown, 1);
  assert.equal(result.missing, 1);
  assert.equal(result.aliveCounts[5], 2);
  assert.equal(result.playerSurvival.get(0), 2);
});

test("a missing position for a known dead player is valid, while a nonfinite live coordinate is missing", () => {
  const payload = fixture([{ dead: [1], missing: [1] }, {}]);
  payload.rows.find((row) => row.round_idx === 1 && row.player_idx === 1).x = Number.NaN;
  const result = slice(payload, { selected: [1] });
  assert.deepEqual(result.samples.map((sample) => sample.roundIdx), [0]);
  assert.deepEqual(result.samples[0].slots, []);
  assert.equal(result.samples[0].dead, 1);
  assert.equal(result.formations[0].label, "所选选手均已阵亡");
  assert.equal(result.missing, 1);
  assert.equal(result.unknown, 0);
});

test("formation labels have stable site order, explicit counts, and an unknown-location bucket", () => {
  const zones = ["B侧", "A侧", "防守侧", "A侧", "进攻侧", "C侧", "中区", "B侧", "A侧"];
  assert.equal(areaSignature(zones), "A侧 3 · B侧 2 · C侧 1 · 中区 1 · 进攻侧 1 · 防守侧 1");
  assert.equal(areaSignature([...zones].reverse()), areaSignature(zones));
  assert.equal(areaSignature(["A侧", "", ""]), "A侧 1 · 位置未知 2");
});

test("all distributions retain the full denominator and do not implicitly select the most common formation", () => {
  const payload = fixture([
    { areas: ["A侧", "A侧", "A侧", "B侧", "B侧"] },
    { areas: ["A侧", "A侧", "A侧", "B侧", "B侧"] },
    { areas: ["B侧", "B侧", "A侧", "B侧", "B侧"] },
    { dead: [0, 1, 2, 3, 4], missing: [0, 1, 2, 3, 4] },
  ]);
  const result = slice(payload);
  assert.equal(result.samples.length, 4);
  assert.equal(result.formations.length, 3);
  assert.equal(result.formations.reduce((total, formation) => total + formation.samples.length, 0), 4);
  assert.equal(result.formations[0].label, "A侧 3 · B侧 2");
  assert.equal(result.formations[0].samples.length / result.samples.length, 0.5);
  assert.deepEqual(result.samples.map((sample) => sample.roundIdx), [0, 1, 2, 3]);
  assert.equal(result.aliveCounts[0], 1);
  assert.equal(result.aliveCounts[5], 3);
});

test("no selected players produces no formation while preserving the team survival denominator", () => {
  const result = slice(fixture([{}, { dead: [4] }]), { selected: [] });
  assert.deepEqual(result.samples, []);
  assert.deepEqual(result.formations, []);
  assert.equal(result.ongoing, 2);
  assert.deepEqual(result.aliveCounts, [0, 0, 0, 0, 1, 1]);
});

test("formation representative is a real central round rather than an averaged invented setup", () => {
  const result = slice(fixture([{ x: 0 }, { x: 10 }, { x: 100 }]), { selected: [0] });
  const formation = result.formations[0];
  assert.equal(formation.representative.roundIdx, 1);
  assert.equal(formation.representative.slots[0].x, 10);
  assert.ok(formation.samples.includes(formation.representative));
});
