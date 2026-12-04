# Extra experiments: predictions vs measurements


## 4-bit model split over two GPUs (E7c) and pipeline parallelism (E7d)

**Prediction (written before the run):** 4-bit model split over 2 GPUs: per-token time ~ 10.6/2 + 2.8 (72 exchanges) + 0.49*users ms, so ~1.3-1.4x faster than one GPU at every load (efficiency ~0.65-0.70). Lower than the 16-bit split at low load (1.73x), because splitting halves the fixed cost and that cost is already small for 4-bit.

|   users |   fp16_1gpu |   fp16_tp2 |   fp16_pp2 |   fp16_replicas |   awq_1gpu |   awq_tp2 |   fp16_tp2_speedup |   fp16_pp2_speedup |   fp16_replicas_speedup |   awq_tp2_speedup |   fp16_1gpu_tpot_ms |   fp16_1gpu_ttft_p95_s |   fp16_tp2_tpot_ms |   fp16_tp2_ttft_p95_s |   fp16_pp2_tpot_ms |   fp16_pp2_ttft_p95_s |   awq_1gpu_tpot_ms |   awq_1gpu_ttft_p95_s |   awq_tp2_tpot_ms |   awq_tp2_ttft_p95_s |
|--------:|------------:|-----------:|-----------:|----------------:|-----------:|----------:|-------------------:|-------------------:|------------------------:|------------------:|--------------------:|-----------------------:|-------------------:|----------------------:|-------------------:|----------------------:|-------------------:|----------------------:|------------------:|---------------------:|
|       1 |      34.701 |     56.934 |     37.671 |          19.487 |     77.537 |   112.987 |              1.641 |              1.086 |                   0.562 |             1.457 |              28.61  |                  0.168 |             17.221 |                 0.12  |             26.216 |                 0.151 |             12.586 |                 0.142 |             8.494 |                0.112 |
|       8 |     235.148 |    387.047 |    218.445 |         249.029 |    474.354 |   646.259 |              1.646 |              0.929 |                   1.059 |             1.362 |              32.124 |                  0.516 |             19.526 |                 0.317 |             35.243 |                 0.474 |             14.672 |                 0.541 |            11.31  |                0.329 |
|      32 |     581.61  |    893.318 |    625.317 |         766.445 |    882.214 |  1235.15  |              1.536 |              1.075 |                   1.318 |             1.4   |              48.672 |                  1.544 |             32.594 |                 0.882 |             46.367 |                 1.109 |             29.768 |                 1.594 |            22.933 |                0.808 |
|      64 |     877.261 |   1268.85  |    976.746 |        1135.85  |   1044.44  |  1541.46  |              1.446 |              1.113 |                   1.295 |             1.476 |              63.342 |                  2.316 |             45.156 |                 1.494 |             58.085 |                 1.786 |             50.91  |                 2.748 |            35.764 |                1.49  |
|     128 |    1052.6   |   1562.86  |   1416.71  |        1638.05  |   1109.38  |  1740.76  |              1.485 |              1.346 |                   1.556 |             1.569 |             102.471 |                  4.318 |             72.58  |                 2.539 |             79.336 |                 2.817 |             98.666 |                 4.483 |            64.976 |                2.328 |

One-GPU references: C7_control_fp16 and C8_control_awq (same-session controls when available). Speed-up = throughput / one-GPU throughput at the same number of users (strong scaling); efficiency = speed-up / 2.


**E7d prediction:** Pipeline (half the layers per GPU): no faster than one GPU for 1 user (0.9-1.0x): the halves run one after the other, plus a PCIe hop. At 64-128 users: 1.6-1.9x, approaching two copies (2.0x), because only one small activation (~4 KB per token) crosses PCIe per step instead of 72 all-reduces. First-token wait worse than tensor parallel.


## Quantising the model myself (llm-compressor AWQ)

**Prediction (written before the run):** Self-quantised AWQ: perplexity within +-0.15 of Qwen's own AWQ (10.14 with the vLLM method), i.e. +5-8% over 16-bit; checkpoint ~2 GiB; speed within 5% of Qwen's AWQ IF vLLM can serve it on Turing. Risk: the compressed-tensors 4-bit kernels may need a newer GPU; then quality is still checked in HF.

_No measurements._


## How much prompt work goes into one step (long ~2k-token prompts)

**Prediction (written before the run):** Long 2k-token prompts: with a budget of 8192 tokens per step a whole prompt lands in one step (~0.6-0.8 s of prefill), so other users see pauses of that length (worst gap); with 256 the pause is near a normal step (<0.15 s) but the first token takes longer (prompt spread over ~8 steps). Throughput roughly flat.

|   max_batched_tokens |   users |   tok_s |   ttft_p50_s |   ttft_p95_s |   tpot_ms |   worst_gap_p95_ms |
|---------------------:|--------:|--------:|-------------:|-------------:|----------:|-------------------:|
|                  256 |       4 |  45.279 |        2.284 |        4.855 |    67.103 |            330.532 |
|                 1024 |       4 |  46.523 |        3.195 |        4.442 |    62.485 |            938.755 |
|                 8192 |       4 |  45.228 |        6.043 |        6.711 |    48.886 |           4919.12  |
|                  256 |      16 |  62.43  |        3.261 |       25.848 |   177.837 |            503.852 |
|                 1024 |      16 |  64.634 |        3.959 |       22.312 |   181.109 |           1238.55  |
|                 8192 |      16 |  62.059 |       14.999 |       25.02  |   144.202 |           6017.56  |
|                  256 |      32 |  63.506 |       33.825 |       55.645 |   192.22  |            551.075 |
|                 1024 |      32 |  65.009 |       23.333 |       48.129 |   278.113 |           1284.81  |
|                 8192 |      32 |  64.29  |       28.487 |       50.629 |   275.477 |           6436.18  |

worst_gap = the longest pause between two tokens of one answer (p95 over requests): the stall other users feel while a long prompt is processed.


## Expert parallelism vs tensor parallelism (OLMoE-1B-7B, 64 experts, 8 active)

**Prediction (written before the run):** OLMoE (7B total, ~1.3B active): expert parallel <= tensor parallel at 1-8 users (0.8-1.0x) because its token exchange over PCIe is also latency-bound; closer at 64 users. It may not run at all on Turing (MoE kernels); if so, that is the result.

|   users |   tp_tok_s |   ep_tok_s |   ep_vs_tp |   tp_tpot_ms |   ep_tpot_ms |
|--------:|-----------:|-----------:|-----------:|-------------:|-------------:|
|       1 |      7.369 |      5.989 |      0.813 |      124.131 |      156.643 |
|       8 |     11.802 |     11.001 |      0.932 |      610.836 |      657.66  |
|      32 |     25.447 |     24.805 |      0.975 |     1007.17  |     1030.41  |
|      64 |     35.061 |     34.509 |      0.984 |     1400.52  |     1415.2   |


## Speculative decoding (0.5B draft model, and n-gram lookup)

**Prediction (written before the run):** Draft model (0.5B, 4 guesses): 1.3-1.8x faster per token for 1 user (spare compute checks 4 guesses for one weight read), falling to <=1.0x by 32 users. n-gram: small gain on Dolly unless text repeated after the natural end of an answer (ignore_eos) inflates acceptance.

| method   |   users |   tok_s |   baseline_tok_s |   speedup |   tpot_ms |   baseline_tpot_ms |   acceptance_pct |   mean_accepted_len |
|:---------|--------:|--------:|-----------------:|----------:|----------:|-------------------:|-----------------:|--------------------:|
| draft    |       1 |  48.118 |           34.701 |     1.387 |    20.041 |             28.61  |           43.333 |               2.733 |
| draft    |       4 | 149.649 |          127.465 |     1.174 |    24.868 |             30.408 |           43.333 |               2.733 |
| draft    |       8 | 253.817 |          235.148 |     1.079 |    28.997 |             32.124 |           43.333 |               2.733 |
| draft    |      32 | 495.27  |          581.61  |     0.852 |    58.016 |             48.672 |           43.333 |               2.733 |
| ngram    |       1 |  36.343 |           34.701 |     1.047 |    27.216 |             28.61  |            2.677 |               1.107 |
| ngram    |       4 | 106.445 |          127.465 |     0.835 |    35.894 |             30.408 |            2.677 |               1.107 |
| ngram    |       8 | 187.125 |          235.148 |     0.796 |    40.58  |             32.124 |            2.677 |               1.107 |
| ngram    |      32 | 349.273 |          581.61  |     0.601 |    84.923 |             48.672 |            2.677 |               1.107 |

Baseline: C7_control_fp16. Caveat: requests use ignore_eos, so text after the natural end of an answer often repeats, which can inflate acceptance (especially for n-gram).


## Traced runs (PyTorch profiler / CUPTI)

**Prediction (written before the run):** Traces: at 1 user with CUDA graphs the GPU is busy only ~60-80% of the time (gaps = CPU scheduling between steps), lower in eager mode; matrix multiplies take >60% of GPU time at 1 user and attention grows at 32 users; under tensor parallel each NCCL kernel takes ~30-40 us and ~15-25% of GPU time at 1 user.

_No measurements._

gpu_busy_pct = union of GPU kernel time / wall time over the ~2 s window. comm_mean_us = mean duration of one NCCL kernel (includes waiting for the other GPU).


## Run status (every step, including failures)

- **C7**: ok (16 min). 
- **C8**: ok (13 min). 
- **E7c**: ok (25 min). 
- **E7d**: ok (25 min). 
- **F**: ok (0 min). 
- **E4s:quantise**: failed (2 min). RuntimeError: command failed (1): CUDA_VISIBLE_DEVICES=0 /tmp/venvq/bin/python scripts/quantize_awq_self.py --out /tmp/qwen3b-selfawq
- **E10:E10_mbt8192**: ok (9 min). 
- **E10:E10_mbt1024**: ok (9 min). 
- **E10:E10_mbt256**: ok (10 min). 
- **E11:E11a_olmoe_tp2**: ok (25 min). 
- **E11:E11b_olmoe_tp2_ep**: ok (24 min). 
- **E12:E12a_spec_draft**: ok (12 min). 
- **E12:E12b_spec_ngram**: ok (11 min). 