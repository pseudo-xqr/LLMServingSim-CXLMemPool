"""
Synthetic trace generator for LLMServingSim.

Usage:
    python trace_generator.py [options]

All arguments can be passed as CLI flags or left at their defaults.

Usage Example (no shared prefix, original behaviour):
python trace_generator.py \
  --min_inter_arrival_time_ns 50000000 \
  --max_inter_arrival_time_ns 300000000 \
  --num_request 200 \
  --num_input_toks 1024 \
  --num_output_toks 256 \
  --seed 42 \
  --max_token_id 127999 \
  --output_file synth_req200.jsonl

Usage Example (shared system-prompt prefix to exercise prefix caching):
python trace_generator.py \
  --num_request 200 \
  --num_input_toks 1024 \
  --num_output_toks 256 \
  --prefix_len 512 \
  --num_prefix_groups 4 \
  --output_file synth_req200_prefix.jsonl

  Each request will begin with one of num_prefix_groups shared prefixes of
  length prefix_len tokens (aligned to block boundaries), followed by a unique
  per-request suffix that fills the remainder of num_input_toks.  This mimics
  workloads where many users share a common system prompt, enabling the
  simulator's prefix-caching path to register non-zero hit rates.

"""

import argparse
import json
import random
import numpy as np


def generate_trace(
    min_inter_arrival_time_ns: int,
    max_inter_arrival_time_ns: int,
    num_request: int,
    num_input_toks: int,
    num_output_toks: int,
    seed: int,
    max_token_id: int,
    output_file: str,
    prefix_len: int = 0,
    num_prefix_groups: int = 1,
) -> None:
    """Generate a synthetic request trace.

    If prefix_len > 0, each request's prompt begins with one of
    num_prefix_groups fixed prefix sequences (simulating a shared system
    prompt), followed by a unique random suffix.  prefix_len must be less
    than num_input_toks.
    """
    random.seed(seed)
    np.random.seed(seed)

    if prefix_len >= num_input_toks:
        raise ValueError(
            f"prefix_len ({prefix_len}) must be less than num_input_toks ({num_input_toks})"
        )

    # Pre-generate one fixed prefix per group.
    shared_prefixes = [
        [random.randint(0, max_token_id) for _ in range(prefix_len)]
        for _ in range(max(num_prefix_groups, 1))
    ]

    suffix_len = num_input_toks - prefix_len
    arrival_time_ns = 0

    with open(output_file, "w", encoding="utf-8") as fout:
        for i in range(num_request):
            inter_arrival_ns = 0 if i == 0 else random.randint(
                min_inter_arrival_time_ns, max_inter_arrival_time_ns
            )
            arrival_time_ns += inter_arrival_ns

            if prefix_len > 0:
                group = i % num_prefix_groups
                prefix = shared_prefixes[group]
                suffix = [random.randint(0, max_token_id) for _ in range(suffix_len)]
                input_tok_ids = prefix + suffix
            else:
                input_tok_ids = [
                    random.randint(0, max_token_id) for _ in range(num_input_toks)
                ]

            output_tok_ids = [
                random.randint(0, max_token_id) for _ in range(num_output_toks)
            ]

            record = {
                "input_toks": num_input_toks,
                "output_toks": num_output_toks,
                "arrival_time_ns": arrival_time_ns,
                "input_tok_ids": input_tok_ids,
                "output_tok_ids": output_tok_ids,
            }
            fout.write(json.dumps(record) + "\n")

    print(f"Wrote {num_request} requests to {output_file}")
    if prefix_len > 0:
        print(
            f"  Prefix config: {num_prefix_groups} group(s), "
            f"{prefix_len} shared tokens + {suffix_len} unique tokens per request"
        )


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic LLM serving trace.")
    parser.add_argument("--min_inter_arrival_time_ns", type=int, default=50_000_000,
                        help="Minimum inter-arrival time between requests (nanoseconds)")
    parser.add_argument("--max_inter_arrival_time_ns", type=int, default=300_000_000,
                        help="Maximum inter-arrival time between requests (nanoseconds)")
    parser.add_argument("--num_request", type=int, default=256,
                        help="Total number of requests to generate")
    parser.add_argument("--num_input_toks", type=int, default=128,
                        help="Number of input tokens per request")
    parser.add_argument("--num_output_toks", type=int, default=512,
                        help="Number of output tokens per request")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--max_token_id", type=int, default=127999,
                        help="Maximum token ID (token IDs sampled from [0, max_token_id])")
    parser.add_argument("--output_file", type=str, default="synthetic_trace.jsonl",
                        help="Output JSONL file path")
    parser.add_argument("--prefix_len", type=int, default=0,
                        help="Number of tokens in the shared prefix per group (0 = no shared prefix). "
                             "Must be a multiple of --block_size and less than --num_input_toks.")
    parser.add_argument("--num_prefix_groups", type=int, default=1,
                        help="Number of distinct shared prefixes (e.g. 4 simulates 4 different system prompts). "
                             "Requests are assigned to groups round-robin.")

    args = parser.parse_args()

    generate_trace(
        min_inter_arrival_time_ns=args.min_inter_arrival_time_ns,
        max_inter_arrival_time_ns=args.max_inter_arrival_time_ns,
        num_request=args.num_request,
        num_input_toks=args.num_input_toks,
        num_output_toks=args.num_output_toks,
        seed=args.seed,
        max_token_id=args.max_token_id,
        output_file=args.output_file,
        prefix_len=args.prefix_len,
        num_prefix_groups=args.num_prefix_groups,
    )


if __name__ == "__main__":
    main()
