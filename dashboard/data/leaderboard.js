// nanochat "Time-to-GPT-2" leaderboard, copied from karpathy/nanochat README.md at commit 92d63d4
// (2026-07-03). Time is training wall clock on one 8xH100 node, in hours.
// GPT-2 (OpenAI, 2019) took 168 hours on 32 TPU v3 chips and scores CORE 0.256525.
window.LEADERBOARD = {
  source: "https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/README.md",
  gpt2: { hours: 168, core: 0.256525 },
  entries: [
    { rank: 1, hours: 3.04, val_bpb: 0.74833, core: 0.2585, what: "d24 baseline, slightly overtrained", date: "2026-01-29" },
    { rank: 2, hours: 2.91, val_bpb: 0.74504, core: 0.2578, what: "d26 slightly undertrained + fp8", date: "2026-02-02" },
    { rank: 3, hours: 2.76, val_bpb: 0.74645, core: 0.2602, what: "total batch size to 1M tokens", date: "2026-02-05" },
    { rank: 4, hours: 2.02, val_bpb: 0.71854, core: 0.2571, what: "dataset changed to NVIDIA ClimbMix", date: "2026-03-04" },
    { rank: 5, hours: 1.80, val_bpb: 0.71808, core: 0.2690, what: "autoresearch round 1", date: "2026-03-09" },
    { rank: 6, hours: 1.65, val_bpb: 0.71800, core: 0.2626, what: "autoresearch round 2", date: "2026-03-14" }
  ]
};
