import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import ts from "typescript";

const source = await readFile(new URL("../src/lib/workspace.ts", import.meta.url), "utf8");
const { outputText } = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ES2022, target: ts.ScriptTarget.ES2022 } });
const { readQuery, queryUrl, sourceFromUrl, parseTheme, readRecent, rememberResearch } = await import(`data:text/javascript;base64,${Buffer.from(outputText).toString("base64")}`);

test("old team and replay deep links retain map names and IDs without mixing them", () => {
  assert.equal(readQuery("").view, "home");
  assert.equal(readQuery("?team=Wolves&map=sunset").view, "team");
  assert.equal(readQuery("?view=team&map=sunset").map, "sunset");
  const replay = readQuery("?view=replay&map=360-m1&round=13&model=l1l2&perspective=def&event_t=20");
  assert.equal(replay.map, "360-m1");
  assert.deepEqual(readQuery(queryUrl(replay)), replay);
  assert.equal(readQuery('?view=replay&map=270-m1&event_t=-5').event_t,'-5');
  assert.equal(readQuery('?view=team&event_t=-5').event_t,'0');
});

test("space query preserves stable player IDs and explicit empty selection", () => {
  const q = readQuery("?view=team&panel=spatial&players=732,814&t=0&alive=0&require_alive=true&layer=dots");
  assert.equal(q.players, "732,814"); assert.equal(q.t, "0"); assert.equal(q.alive, "0");
  assert.equal(readQuery("?view=team&players=").players, "");
  assert.equal(readQuery(queryUrl({view:"team",players:""})).players, "");
  assert.equal(readQuery("?view=team&radius=90&alive=9&t=-5").radius, "5");
  assert.equal(readQuery("?view=team&radius=90&alive=9&t=-5").t, "0");
  assert.equal(readQuery("?view=team&alive=9").alive, undefined);
});

test("source return accepts only research queries, never external destinations or nested replay returns", () => {
  assert.equal(sourceFromUrl("https://example.com"), null);
  assert.equal(sourceFromUrl("//example.com"), null);
  assert.equal(sourceFromUrl("?view=replay&map=360-m1"), null);
  const source = sourceFromUrl("?view=team&panel=samples&source=metric&situation=5v4&won=false&return=bad");
  assert.equal(source.query.won, "false"); assert.equal(source.query.situation, "5v4");
  assert.equal(source.query.return, undefined);
});

test("theme defaults to dark (Tactical Studio) and accepts light and system preferences", () => {
  assert.equal(parseTheme(null), "dark"); assert.equal(parseTheme("bad"), "dark");
  assert.equal(parseTheme("light"), "light"); assert.equal(parseTheme("dark"), "dark");
  assert.equal(parseTheme("system"), "system");
});

test("clusters panel and player compare parameters preserve valid bounds and isolate sources", () => {
  const c = readQuery("?view=team&team=Wolves&map=sunset&panel=clusters&cluster_at=15&cluster_k=3");
  assert.equal(c.panel, "clusters");
  assert.equal(c.cluster_at, "15");
  assert.equal(c.cluster_k, "3");
  assert.equal(readQuery("?view=team&panel=clusters&cluster_at=999&cluster_k=9").cluster_at, "180");
  assert.equal(readQuery("?view=team&panel=clusters&cluster_k=9").cluster_k, undefined);
  const rib = readQuery("?view=player&source=rib&player=1&compare=2&compare_vlr=9");
  assert.equal(rib.compare, "2");
  assert.equal(rib.compare_vlr, undefined);
  const vlr = readQuery("?view=player&source=vlr&vlr_player=8&compare_vlr=9&compare=2");
  assert.equal(vlr.compare_vlr, "9");
  assert.equal(vlr.compare, undefined);
});

test("recent research records real visits, de-duplicates, and keeps at most three", () => {
  const data = new Map();
  globalThis.localStorage = { getItem: k => data.get(k) || null, setItem: (k,v) => data.set(k,v) };
  assert.deepEqual(readRecent(), []);
  rememberResearch({view:"home"}); assert.deepEqual(readRecent(), []);
  for (const team of ["a", "b", "c", "d", "c"]) rememberResearch({view:"team",team,map:"sunset"});
  assert.equal(readRecent().length, 3); assert.equal(readRecent()[0].query.team, "c");
  data.set("fieldwork.recent", "broken"); assert.deepEqual(readRecent(), []);
});
