import argparse
import csv
import json
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from kvpress import KnormPress
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


MODEL = "EleutherAI/pythia-70m"
DEVICE = "cuda:0"
SAMPLES = 16
CONTEXT_LENGTH = 1024
TARGET_LENGTH = 128
RATIOS = (0.25, 0.5, 0.75)
RESULTS_ROOT = Path("results")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--context-length", type=int, default=CONTEXT_LENGTH)
    parser.add_argument("--target-length", type=int, default=TARGET_LENGTH)
    parser.add_argument("--compression-ratios", type=float, nargs="+", default=list(RATIOS))
    parser.add_argument("--exp-name", default=None)
    return parser.parse_args()


def resolve_outputs(args: argparse.Namespace) -> None:
    if args.exp_name is None:
        args.exp_name = datetime.now().strftime("%Y%m%d-%H%M%S")

    exp_dir = RESULTS_ROOT / args.exp_name
    args.output = exp_dir / "results.csv"
    args.summary_output = exp_dir / "summary.json"


@contextmanager
def knorm_hooks(model: Any, press: KnormPress) -> Iterator[None]:
    hooks: list[Any] = []

    def hook(module: Any, inputs: tuple[torch.Tensor, ...], kwargs: dict[str, Any], output: tuple[Any, ...]):
        hidden_states = inputs[0]
        if kwargs["cache_position"][-1] > hidden_states.shape[1]:
            return output
        cache_layer = kwargs["layer_past"].layers[module.layer_idx]
        module.head_dim = module.head_size
        keys, values = press.compress(
            module,
            hidden_states,
            cache_layer.keys,
            cache_layer.values,
            output[1],
            kwargs,
        )
        cache_layer.keys = keys
        cache_layer.values = values
        return output

    for layer in model.gpt_neox.layers:
        hooks.append(layer.attention.register_forward_hook(hook, with_kwargs=True))
    try:
        yield
    finally:
        for hook_handle in hooks:
            hook_handle.remove()


def dataset_iter(name: str) -> Iterator[str]:
    if name == "wikitext":
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test", streaming=True)
    else:
        dataset = load_dataset("emozilla/pg19", split="test", streaming=True)

    for row in dataset:
        text = row["text"]
        if text.strip():
            yield text


def collect_samples(tokenizer: Any, dataset_name: str, samples_count: int, block_tokens: int) -> list[torch.Tensor]:
    samples: list[torch.Tensor] = []
    token_buffer: list[int] = []
    for text in dataset_iter(dataset_name):
        token_buffer.extend(tokenizer.encode(text + "\n\n", add_special_tokens=False))
        while len(token_buffer) >= block_tokens and len(samples) < samples_count:
            samples.append(torch.tensor(token_buffer[:block_tokens], dtype=torch.long))
            token_buffer = token_buffer[block_tokens:]
        if len(samples) == samples_count:
            return samples
    return samples


def prefill(model: Any, input_ids: torch.Tensor, device: str, press: KnormPress | None = None) -> DynamicCache:
    cache = DynamicCache(config=model.config)
    cache_position = torch.arange(input_ids.shape[1], device=device)
    with torch.no_grad():
        if press is None:
            model(input_ids=input_ids, past_key_values=cache, use_cache=True, cache_position=cache_position)
        else:
            with knorm_hooks(model, press):
                model(input_ids=input_ids, past_key_values=cache, use_cache=True, cache_position=cache_position)
    return cache


def evaluate_sample(
    model: Any,
    ids: torch.Tensor,
    press: KnormPress | None,
    device: str,
    context_length: int,
    target_length: int,
) -> tuple[float, int, float, float, float, int]:
    ids = ids.to(device).unsqueeze(0)
    prefill_length = context_length - 1
    prefix_ids = ids[:, :prefill_length]
    decode_input = ids[:, prefill_length : prefill_length + target_length]
    labels = ids[:, prefill_length + 1 : prefill_length + target_length + 1]

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    prefill_start = time.perf_counter()
    cache = prefill(model, prefix_ids, device, press)
    torch.cuda.synchronize()
    prefill_seconds = time.perf_counter() - prefill_start

    cache_length = cache.get_seq_length()
    position_ids = torch.arange(prefill_length, prefill_length + target_length, device=device).unsqueeze(0)
    cache_positions = torch.arange(cache_length, cache_length + target_length, device=device)
    nll = torch.zeros((), device=device)
    torch.cuda.synchronize()
    decode_start = time.perf_counter()
    with torch.no_grad():
        for step in range(target_length):
            outputs = model(
                input_ids=decode_input[:, step : step + 1],
                past_key_values=cache,
                use_cache=True,
                cache_position=cache_positions[step : step + 1],
                position_ids=position_ids[:, step : step + 1],
            )
            logits = outputs.logits[:, -1, :].float()
            nll += F.cross_entropy(logits, labels[:, step], reduction="sum")

    torch.cuda.synchronize()
    decode_seconds = time.perf_counter() - decode_start
    return (
        nll.item(),
        labels.numel(),
        prefill_seconds,
        decode_seconds,
        torch.cuda.max_memory_allocated() / 1024**2,
        cache_length,
    )


def evaluate_dataset(model: Any, tokenizer: Any, dataset_name: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    samples = collect_samples(tokenizer, dataset_name, args.samples, args.context_length + args.target_length)
    configs = [("baseline", 0.0, None)] + [
        ("knorm", ratio, KnormPress(ratio)) for ratio in args.compression_ratios
    ]

    results: list[dict[str, Any]] = []
    for label, ratio, press in configs:
        total_nll = 0.0
        total_tokens = 0
        total_prefill_seconds = 0.0
        total_decode_seconds = 0.0
        peak_memory = 0.0
        cache_lengths: list[int] = []
        for sample in samples:
            nll, tokens, prefill_seconds, decode_seconds, memory, cache_length = evaluate_sample(
                model,
                sample,
                press,
                args.device,
                args.context_length,
                args.target_length,
            )
            total_nll += nll
            total_tokens += tokens
            total_prefill_seconds += prefill_seconds
            total_decode_seconds += decode_seconds
            peak_memory = max(peak_memory, memory)
            cache_lengths.append(cache_length)

        avg_nll = total_nll / total_tokens
        total_seconds = total_prefill_seconds + total_decode_seconds
        results.append(
            {
                "dataset": dataset_name,
                "method": label,
                "compression_ratio": ratio,
                "samples": len(samples),
                "context_length": args.context_length,
                "target_length": args.target_length,
                "avg_nll": avg_nll,
                "ppl": math.exp(avg_nll),
                "prefill_seconds": total_prefill_seconds,
                "decode_seconds": total_decode_seconds,
                "total_seconds": total_seconds,
                "tokens_per_second": total_tokens / total_decode_seconds,
                "peak_memory_mb": peak_memory,
                "avg_cache_length": sum(cache_lengths) / len(cache_lengths),
            }
        )
    return results


def write_results(results: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


def main() -> None:
    args = parse_args()
    resolve_outputs(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).to(args.device).eval()
    results = evaluate_dataset(model, tokenizer, "wikitext", args)
    results += evaluate_dataset(model, tokenizer, "pg19", args)
    write_results(results, args.output)
    summary = {
        "model": args.model,
        "device": args.device,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "method": "knorm",
        "exp_name": args.exp_name,
        "results": results,
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
