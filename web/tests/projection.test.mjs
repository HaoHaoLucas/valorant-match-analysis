import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import ts from "typescript";

const source = await readFile(new URL("../src/lib/projection.ts", import.meta.url), "utf8");
const { outputText } = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ES2022, target: ts.ScriptTarget.ES2022 },
});
const { ribToPlot, ribToUnit, ribHeadingToPlotAngle } = await import(
  `data:text/javascript;base64,${Buffer.from(outputText).toString("base64")}`,
);

const squareBounds = { min: { x: 0, y: 0 }, max: { x: 1000, y: 1000 } };

test("ribToUnit returns normalized [0, 1] matching ribToPlot / 100", () => {
  const [px, py] = ribToPlot(500, 250, squareBounds.min, squareBounds.max, "sunset");
  const [ux, uy] = ribToUnit(500, 250, squareBounds, "sunset");
  assert.ok(Math.abs(ux - px / 100) < 1e-9);
  assert.ok(Math.abs(uy - py / 100) < 1e-9);
  assert.ok(ux > 0 && ux < 1 && uy > 0 && uy < 1);
});

test("ribHeadingToPlotAngle respects (u,v) maps like haven vs (v,1-u) rotated maps like sunset", () => {
  // On Haven (u, v): +X points right (0 rad), +Y points down (+PI/2 rad)
  const havenRight = ribHeadingToPlotAngle(1, 0, squareBounds, "haven");
  const havenDown = ribHeadingToPlotAngle(0, 1, squareBounds, "haven");
  assert.ok(Math.abs(havenRight - 0) < 1e-6);
  assert.ok(Math.abs(havenDown - Math.PI / 2) < 1e-6);

  // On Sunset (v, 1 - u): +X maps to -Y (up, -PI/2 rad), +Y maps to +X (right, 0 rad)
  const sunsetUp = ribHeadingToPlotAngle(1, 0, squareBounds, "sunset");
  const sunsetRight = ribHeadingToPlotAngle(0, 1, squareBounds, "sunset");
  assert.ok(Math.abs(sunsetUp - -Math.PI / 2) < 1e-6);
  assert.ok(Math.abs(sunsetRight - 0) < 1e-6);

  assert.equal(ribHeadingToPlotAngle(0, 0, squareBounds, "sunset"), null);
  assert.equal(ribHeadingToPlotAngle(null, 1, squareBounds, "sunset"), null);
});
