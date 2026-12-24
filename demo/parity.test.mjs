// Checks that the browser code and Python agree. Run: node --test demo/parity.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import "./model.js";
import "./predict.js";

const cases = JSON.parse(readFileSync(new URL("./parity.json", import.meta.url)));

test(`the browser matches Python on ${cases.length} made-up patients`, () => {
  for (const { record, probability } of cases)
    assert.ok(Math.abs(predictReadmission(record) - probability) < 1e-4);
});
