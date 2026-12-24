/*
 * A tiny byte-level BPE tokenizer, for teaching. Same idea as nanochat's rustbpe, much slower.
 *
 * 1. Split text into chunks with a GPT-4 style regex (words, numbers of 1-2 digits, punctuation,
 *    spaces), so merges never cross a word boundary. nanochat uses the same split pattern.
 * 2. Start with 256 tokens: one per byte. Any text can be written with these.
 * 3. Repeat: count every adjacent pair of tokens, merge the most frequent pair into a new token.
 *    Each merge adds one entry to the vocabulary. vocab size = 256 + number of merges.
 *
 * Works in the browser (window.BPE) and in Node (module.exports).
 */
(function (root) {
  "use strict";

  // JS has no possessive quantifiers, so this is nanochat's SPLIT_PATTERN without the "+" suffixes.
  var SPLIT = /'(?:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+/gu;
  var enc = new TextEncoder();
  var dec = new TextDecoder("utf-8", { fatal: false });

  function chunks(text) {
    return text.match(SPLIT) || [];
  }

  function pairKey(a, b) {
    return a * 1000003 + b; // unique for ids < 1,000,003
  }

  // Train: returns { merges: [[a, b, id], ...], vocab: [Uint8Array per id] }
  function train(text, numMerges) {
    // Count identical chunks once (weight = frequency): "the" appears often, store it once.
    var counts = new Map();
    chunks(text).forEach(function (c) {
      counts.set(c, (counts.get(c) || 0) + 1);
    });
    var words = [];
    counts.forEach(function (n, c) {
      words.push({ ids: Array.from(enc.encode(c)), n: n });
    });

    var vocab = [];
    for (var i = 0; i < 256; i++) vocab.push(new Uint8Array([i]));
    var merges = [];

    for (var m = 0; m < numMerges; m++) {
      var pairCounts = new Map();
      var pairs = new Map();
      for (var w = 0; w < words.length; w++) {
        var ids = words[w].ids;
        for (var j = 0; j + 1 < ids.length; j++) {
          var k = pairKey(ids[j], ids[j + 1]);
          pairCounts.set(k, (pairCounts.get(k) || 0) + words[w].n);
          if (!pairs.has(k)) pairs.set(k, [ids[j], ids[j + 1]]);
        }
      }
      if (pairCounts.size === 0) break; // every chunk is a single token: nothing left to merge

      // Most frequent pair; ties broken by the smaller pair, so training is deterministic.
      var best = null, bestN = -1;
      pairCounts.forEach(function (n, k) {
        if (n > bestN || (n === bestN && k < best)) {
          best = k;
          bestN = n;
        }
      });
      var a = pairs.get(best)[0], b = pairs.get(best)[1];
      var id = 256 + m;
      merges.push([a, b, id, bestN]);
      var bytes = new Uint8Array(vocab[a].length + vocab[b].length);
      bytes.set(vocab[a]);
      bytes.set(vocab[b], vocab[a].length);
      vocab.push(bytes);

      for (w = 0; w < words.length; w++) words[w].ids = mergePair(words[w].ids, a, b, id);
    }
    return { merges: merges, vocab: vocab };
  }

  function mergePair(ids, a, b, id) {
    var out = [];
    for (var i = 0; i < ids.length; i++) {
      if (i + 1 < ids.length && ids[i] === a && ids[i + 1] === b) {
        out.push(id);
        i++;
      } else {
        out.push(ids[i]);
      }
    }
    return out;
  }

  // Encode with the first `limit` merges (so one trained model can show every vocab size).
  function encode(text, model, limit) {
    var n = limit === undefined ? model.merges.length : Math.min(limit, model.merges.length);
    var rank = new Map();
    for (var r = 0; r < n; r++) rank.set(pairKey(model.merges[r][0], model.merges[r][1]), r);
    var out = [];
    chunks(text).forEach(function (c) {
      var ids = Array.from(enc.encode(c));
      while (ids.length > 1) {
        var bestR = Infinity, bestI = -1;
        for (var i = 0; i + 1 < ids.length; i++) {
          var rr = rank.get(pairKey(ids[i], ids[i + 1]));
          if (rr !== undefined && rr < bestR) {
            bestR = rr;
            bestI = i;
          }
        }
        if (bestI < 0) break;
        var m = model.merges[bestR];
        ids = mergePair(ids, m[0], m[1], m[2]);
      }
      out.push.apply(out, ids);
    });
    return out;
  }

  function decode(ids, model) {
    var total = 0;
    ids.forEach(function (id) { total += model.vocab[id].length; });
    var buf = new Uint8Array(total), off = 0;
    ids.forEach(function (id) {
      buf.set(model.vocab[id], off);
      off += model.vocab[id].length;
    });
    return dec.decode(buf);
  }

  // Readable text for one token. A token can hold part of a multi-byte character (an emoji is
  // 4 bytes); then we show its bytes in hex instead of a broken symbol.
  function piece(id, model) {
    var bytes = model.vocab[id];
    var s = dec.decode(bytes);
    if (s.indexOf("\uFFFD") >= 0) {
      return Array.from(bytes).map(function (x) { return "<" + x.toString(16).padStart(2, "0") + ">"; }).join("");
    }
    return s;
  }

  function stats(text, model, limit) {
    var ids = encode(text, model, limit);
    var bytes = enc.encode(text).length;
    return { tokens: ids.length, bytes: bytes, bytesPerToken: ids.length ? bytes / ids.length : 0, ids: ids };
  }

  var api = { chunks: chunks, train: train, encode: encode, decode: decode, piece: piece, stats: stats };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.BPE = api;
})(typeof window !== "undefined" ? window : this);
