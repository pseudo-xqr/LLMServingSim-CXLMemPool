from transformers import AutoTokenizer
from tqdm import tqdm
import numpy as np
import random
import json
import os

# --------- HF token ----------
HF_TOKEN = "<your token>" 
os.environ["HF_TOKEN"] = HF_TOKEN

# --------- Repro ----------
random.seed(42)
np.random.seed(42)

# --------- Config ----------
dataset_path = "./loogle_wiki_qa.json"
tokenizer_name = "meta-llama/Llama-3.1-8B"
# tokenizer_name = "microsoft/Phi-mini-MoE-instruct"
# tokenizer_name = "mistralai/Mixtral-8x7B-v0.1"
request_per_sec = 20
# loogle contexts are long Wikipedia passages; set higher than sharegpt default
max_input_length = 16384
max_output_length = 512   # reference answers are short (typically <50 tokens)
max_requests = 512
output_path = f"loogle_wiki_qa_req{max_requests}_rate{request_per_sec}.jsonl"
first_arrival_time = 0    # first arrival time in seconds

# --------- Load dataset ----------
with open(dataset_path, "r", encoding="utf-8") as f:
    data = json.load(f)

contexts = data["contexts"]   # dict: uuid -> passage text
queries  = data["queries"]    # list of {context, question, reference_answer}

# --------- Load tokenizer ----------
tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)

# --------- Generate requests & write JSONL ----------
time_offset_ns = int(first_arrival_time * 1_000_000_000)
request_count = 0

# Shuffle so we don't always take the first N queries in order
shuffled_queries = queries[:]
random.shuffle(shuffled_queries)

min_input_length = max_input_length
with open(output_path, "w", encoding="utf-8") as fout:
    for q in tqdm(shuffled_queries, desc="Generating requests"):
        if request_count >= max_requests:
            break

        # Build input: passage + question; build output: reference answer
        context_text = contexts.get(q["context"], "")
        input_text  = context_text.strip() + "\n" + q["question"].strip()
        output_text = q["reference_answer"].strip()

        input_tokens  = tokenizer(input_text,  add_special_tokens=False)["input_ids"]
        output_tokens = tokenizer(output_text, add_special_tokens=False)["input_ids"]

        if len(input_tokens) < min_input_length:
            min_input_length = len(input_tokens)

        # Skip requests that exceed length budgets
        if len(input_tokens) > max_input_length:
            continue
        if len(output_tokens) > max_output_length:
            continue

        # Poisson inter-arrival time (same as sharegpt_parser.py)
        interval_ns = int(np.random.exponential(scale=1e9 / request_per_sec))
        time_offset_ns += interval_ns

        record = {
            "input_toks":      len(input_tokens),
            "output_toks":     len(output_tokens),
            "arrival_time_ns": time_offset_ns,
            "input_tok_ids":   input_tokens,
            "output_tok_ids":  output_tokens,
        }
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        request_count += 1

print(f"Finished writing {request_count} requests to {output_path}, min_input_length = {min_input_length}")
