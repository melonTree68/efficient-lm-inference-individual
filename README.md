# Efficient LM Inference with KVPress

This repository evaluates training-free KV cache compression for `EleutherAI/pythia-70m`.
The implemented experiment uses KVPress `KnormPress`, a simple score-based method that
keeps key-value entries with the largest key norms during prefill compression.

## Setup

The conda environment used for the experiments is `efficientlm-py311`.

```bash
conda env create -f environment.yml
```

## Running

```bash
conda run -n efficientlm-py311 python scripts/evaluate_kvpress.py \
  --samples 128 \
  --context-length 1792 \
  --target-length 256 \
  --compression-ratios 0.25 0.5 0.75 \
  --exp-name your-exp-name \
  --device cuda:0
```

Results are written to `results/{exp-name}/results.csv` and
`results/{exp-name}/summary.json`. If `--exp-name` is omitted, the script uses the
current timestamp.

## Method

The script performs prefix prefill followed by teacher-forced continuation evaluation.
During prefill, the selected KVPress method compresses the KV cache. During continuation,
the script advances one token at a time to measure autoregressive decode throughput while
computing negative log-likelihood against the held-out continuation. The CSV includes
prefill latency, decode latency, total latency, generated tokens per second, peak CUDA
memory, and resulting cache length.

For Pythia-70M, the script includes a small GPT-NeoX attention hook adapter so KVPress
score-based presses can operate on the model's `DynamicCache`.

## Results

Experiment settings:

- Model: `EleutherAI/pythia-70m`
- Device: `cuda:0` on NVIDIA A800-SXM4-80GB
- PyTorch: `2.5.1`, CUDA runtime: `12.1`
- Datasets: WikiText-2 test split and PG-19 test split from `emozilla/pg19`
- Samples: 128 per dataset
- Context length: 1792 tokens
- Target length: 256 tokens

| Dataset | Method | Compression | PPL | Tokens/s | Speed vs. baseline | Avg cache length |
|---|---:|---:|---:|---:|---:|---:|
| WikiText | baseline | 0.00 | 41.21 | 335.19 | 1.00x | 1791 |
| WikiText | KnormPress | 0.25 | 46.40 | 334.98 | 1.00x | 1343 |
| WikiText | KnormPress | 0.50 | 54.38 | 340.00 | 1.01x | 895 |
| WikiText | KnormPress | 0.75 | 63.47 | 337.57 | 1.01x | 447 |
| PG-19 | baseline | 0.00 | 43.44 | 338.22 | 1.00x | 1791 |
| PG-19 | KnormPress | 0.25 | 47.86 | 342.54 | 1.01x | 1343 |
| PG-19 | KnormPress | 0.50 | 50.29 | 341.80 | 1.01x | 895 |
| PG-19 | KnormPress | 0.75 | 53.81 | 337.79 | 1.00x | 447 |

KnormPress reliably reduces cache length. The perplexity tradeoff is monotonic: stronger
compression increases PPL. In this autoregressive decode benchmark, throughput remains
close to the baseline because the small Pythia-70M model is dominated by fixed per-token
overhead at these sequence lengths.

Raw results are in `results/example-run/results.csv` and
`results/example-run/summary.json`.
