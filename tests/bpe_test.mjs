// node tests/bpe_test.mjs  (also run by tests/test_scripts.py)
import { createRequire } from "node:module";
import assert from "node:assert/strict";

const require = createRequire(import.meta.url);
const BPE = require("../dashboard/bpe.js");

const text = "the cat sat on the mat. the cat ate the rat. that is that. ".repeat(20);
const model = BPE.train(text, 60);

// 1. With zero merges, every byte is its own token.
const raw = BPE.stats(text, model, 0);
assert.equal(raw.tokens, raw.bytes, "0 merges should give one token per byte");

// 2. Round trip: decode(encode(x)) == x, on training text and on unseen text with emoji and accents.
for (const s of [text, "Unseen words, numbers 12345, café, and an emoji 🙂!"]) {
  assert.equal(BPE.decode(BPE.encode(s, model), model), s, "round trip failed for: " + s);
}

// 3. More merges never make the text longer.
let prev = Infinity;
for (let k = 0; k <= model.merges.length; k += 5) {
  const n = BPE.stats(text, model, k).tokens;
  assert.ok(n <= prev, `token count went up at ${k} merges`);
  prev = n;
}

// 4. The first merge is the most common pair. In this text that is "t" followed by "h" or " " + "t".
const [a, b] = model.merges[0];
const first = BPE.piece(a, model) + BPE.piece(b, model);
assert.ok(["th", " t", "at"].includes(first), "unexpected first merge: " + JSON.stringify(first));

// 5. Training is deterministic.
assert.deepEqual(BPE.train(text, 60).merges, model.merges);

// 6. The split regex keeps words apart: no merged token spans " the cat".
for (const id of BPE.encode(text, model)) {
  assert.ok(!/\w \w/.test(BPE.piece(id, model)), "a token crossed a word boundary");
}

// 7. Partial UTF-8 tokens are shown as hex, not as a broken symbol.
const emoji = BPE.train("🙂🙂🙂", 1);
assert.match(BPE.piece(emoji.merges[0][2], emoji), /^<[0-9a-f]{2}><[0-9a-f]{2}>$/);

console.log(`bpe ok: ${raw.bytes} bytes -> ${BPE.stats(text, model).tokens} tokens with ${model.merges.length} merges`);
