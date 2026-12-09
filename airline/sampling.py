"""Sample a structured extraction of the airline problems: one greedy pass + K stochastic passes per problem.

The LLM  writes the passenger's class, the two cities and every item's
size and weight in a fixed format

Run: python sampling.py --input <D3>/reports/reports.csv --out <run folder> --k 20
Baseline B8: add --direct for K direct decisions per problem

--input is a CSV with a "problem" column (uprop.airline.make_dataset)
"""

import argparse
import hashlib
import json
import re
import time
import traceback
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from vllm import LLM, SamplingParams

MODEL = "Qwen/Qwen3-8B"
RULES = "reference_rules.txt"
BASE_SEED, TOP_P = 42, 1.0
MAX_RETRIES, MAX_TOKENS, INCREASE_TOKENS = 6, 600, 258
DIRECT_MAX_TOKENS = 1500

EXAMPLE = """Problem:
John is a Main Plus Class passenger flying from Orlando to Lima with the following items:
1. A backpack: 21 x 11 x 7 inches, 9 lbs;
2. A luggage box: 51 x 24 x 27 inches, 65 lbs;
3. A backpack: 46 x 29 x 24 inches;
4. A luggage box: 44 lbs;

John's flight ticket is $448.

Output:
Passenger:
Class: Main Plus
From: Orlando
To: Lima
Item 1:
Name: backpack
Size: 21 x 11 x 7
Weight: 9
Item 2:
Name: luggage box
Size: 51 x 24 x 27
Weight: 65
Item 3:
Name: backpack
Size: 46 x 29 x 24
Weight: Not mentioned
Item 4:
Name: luggage box
Size: Not mentioned
Weight: 44
END"""


def extraction_prompt(problem):
    return f"""
Extract the information below from the description of an airline passenger and their items. Do not compute any fee.

Passenger:
- Class: the ticket class (Basic Economy, Main Cabin, Main Plus, Premium Economy, Business or First)
- From: the city of departure
- To: the city of arrival

For each item, in the order listed and with its number:
- Name: what the item is
- Size: the three dimensions in inches, as "length x width x height"
- Weight: the weight in lbs

Rules:
1. Write every item, also the first one.
2. Copy the values from the description. Do not convert, round or correct them.
3. If a value is not stated, write Not mentioned. Do not guess it and do not infer it from the other items.

Output format:

Passenger:
Class: [value]
From: [value]
To: [value]
Item [number]:
Name: [value]
Size: [value]
Weight: [value]

Repeat the item block for every item. End the output with a line containing only END.

Below is an example for guidance. Use it to understand the required format, but do not copy it. Your output must be based on the problem provided after the example.
---Example---
{EXAMPLE}
---Task---
Problem:
{problem}

Output:
"""


def direct_prompt(problem, rules):
    return f"""
You are given the baggage policies of American Airlines and the description of a passenger and their items. Compute the total baggage cost of the passenger according to the policies: the checked bag fees and the overweight and oversize fees of all items, without the price of the flight ticket.

The policies are as follows:

{rules}

If the description does not state the information needed to determine the total baggage cost, answer INDETERMINATE.

Compute the cost step by step (do not omit any bag), then give a line "Decision: FEE_<total baggage cost in whole dollars>", for example "Decision: FEE_350", or "Decision: INDETERMINATE". End your output with a line that only contains 'END'.

Problem:
{problem}

Output:
"""


def extract_output(text):
    """Text between "Output:" and "END", or None. The prompt ends with "Output:", so the completion continues from there."""
    match = re.search(r"(?:Output:\s*)+(.*?)\s*END\b", "Output:" + text + ' END', re.DOTALL)
    return match.group(1).strip() if match and match.group(1).strip() else None


def run_direct(problem, rules, case_id, k, llm, temperature):
    """Baseline B8: K sampled decisions straight from the problem and the rule text."""
    prompt = direct_prompt(problem, rules)
    end_token_id = llm.get_tokenizer().encode("END")[0]
    seeds = [int.from_bytes(hashlib.sha256(f"{BASE_SEED + i}|{case_id}|direct".encode()).digest()[:4], "big")
             for i in range(k)]
    params = [SamplingParams(max_tokens=DIRECT_MAX_TOKENS, min_tokens=1, temperature=temperature, top_p=TOP_P,
                             seed=seed, stop_token_ids=[end_token_id]) for seed in seeds]
    outputs = llm.generate([prompt] * k, params, use_tqdm=False)
    return {
        "case_id": case_id, "temperature": temperature,
        "rules_sha256": hashlib.sha256(rules.encode()).hexdigest(),
        "decisions": [{"index": i + 1, "seed": seed, "raw_output": output.outputs[0].text}
                      for i, (seed, output) in enumerate(zip(seeds, outputs))],
    }


def generate(llm, prompt, seeds, case_id, temperature):
    """Generate every pass of one problem at once, re-generating empty outputs with more tokens.
    seeds[j] is None for the greedy pass."""
    texts, calls = [None] * len(seeds), [[] for _ in seeds]
    todo = list(range(len(seeds)))
    end_token_id = llm.get_tokenizer().encode("END")[0]
    for attempt in range(MAX_RETRIES):
        params = []
        for j in todo:
            decoding = {"temperature": 0}  # greedy
            if seeds[j] is not None:
                key = f"{seeds[j]}|{case_id}|Extraction|{attempt}"
                decoding = {"temperature": temperature, "top_p": TOP_P,
                            "seed": int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")}
            # logprobs=1: the log-probability of every generated token (baselines B1-B3)
            params.append(SamplingParams(max_tokens=MAX_TOKENS + attempt * INCREASE_TOKENS, min_tokens=1, logprobs=1,
                                         stop_token_ids=[end_token_id], **decoding))
        started = time.perf_counter()
        outputs = llm.generate([prompt] * len(todo), params, use_tqdm=False)
        elapsed = round(time.perf_counter() - started, 3)
        for j, p, output in zip(todo, params, outputs):
            out = output.outputs[0]
            chosen = [step[token_id] for token_id, step in zip(out.token_ids, out.logprobs)]
            calls[j].append({"seed": p.seed, "max_new_tokens": p.max_tokens, "raw_output": out.text, "elapsed_s": elapsed,
                             "tokens": [c.decoded_token for c in chosen], "logprobs": [c.logprob for c in chosen]})
            if out.text:
                texts[j] = out.text
        todo = [j for j in todo if texts[j] is None]
        if not todo:
            break
    return [t or "" for t in texts], calls


def run_case(problem, case_id, sample_indices, llm, temperature):
    """The given passes of one problem in one batch."""
    seeds = [None if i == 0 else BASE_SEED + i - 1 for i in sample_indices]
    texts, calls, error = [""] * len(seeds), [[] for _ in seeds], None
    started = time.perf_counter()
    try:
        texts, calls = generate(llm, extraction_prompt(problem), seeds, case_id, temperature)
    except Exception as exc:
        error = {"message": str(exc), "traceback": traceback.format_exc()}
    elapsed = round(time.perf_counter() - started, 3)

    records = []
    for sample_index, seed, text, passes in zip(sample_indices, seeds, texts, calls):
        extraction = extract_output(text)
        errors = [] if extraction else ["Extraction: no output"]
        records.append({
            "case_id": case_id,
            "sample_id": "greedy" if sample_index == 0 else f"sample_{sample_index:03d}",
            "sample_index": sample_index,
            "temperature": 0 if seed is None else temperature,
            "seed": seed,
            "status": "error" if error else "invalid" if errors else "ok",
            "errors": errors, "error": error,
            "extraction": extraction,
            "stages": [{"name": "Extraction", "output": extraction, "calls": passes}],
            "n_retries": max(0, len(passes) - 1),
            "elapsed_s": elapsed,  
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help='CSV with a "problem" column; row i is case_{i:05d}')
    parser.add_argument("--out", required=True, help="run folder")
    parser.add_argument("--model", default=MODEL, help="Hugging Face name or local path of the model")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--direct", action="store_true", help="also sample K direct decisions per problem (B8)")
    parser.add_argument("--gpus", type=int, default=1, help="GPUs to split the model over (vLLM tensor parallelism)")
    args = parser.parse_args()
    if args.k < 0 or args.temperature <= 0:
        raise ValueError("Require K >= 0 and temperature > 0")

    problems = pd.read_csv(args.input)["problem"].tolist()
    if args.limit is not None:
        problems = problems[:args.limit]
    case_ids = [f"case_{i:05d}" for i in range(len(problems))]
    rules = Path(RULES).read_text(encoding="utf-8")

    run_dir = Path(args.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    experiment = {
        "run_id": run_dir.name, "k": args.k, "temperature": args.temperature, "limit": args.limit,
        "base_seed": BASE_SEED, "top_p": TOP_P, "n_cases": len(problems),
        "input_file": args.input, "input_sha256": hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
        "prompt_sha256": hashlib.sha256(extraction_prompt("").encode()).hexdigest(),
        "model": args.model, "backend": "vllm", "dtype": "float16", "tensor_parallel_size": args.gpus,
    }
    config_file = run_dir / "config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != experiment:
        raise ValueError("Run settings or dataset changed: use a different run folder")
    config_file.write_text(json.dumps(experiment, indent=2), encoding="utf-8")

    # Keep the model in memory across all (K+1) passes
    llm = LLM(
        model=args.model, dtype="float16", trust_remote_code=True, tensor_parallel_size=args.gpus,
        #v100 compatibility 
        enable_chunked_prefill=False, enable_prefix_caching=False,
    )
    summary = []
    progress = tqdm(total=len(problems) * (args.k + 1), desc="Sampling", unit="pass")

    for i, (case_id, problem) in enumerate(zip(case_ids, problems), 1):
        progress.set_postfix(case=f"{i}/{len(problems)}")
        records, todo = {}, []
        for index in range(args.k + 1):
            path = run_dir / "cases" / case_id / ("greedy.json" if index == 0 else f"sample_{index:03d}.json")
            record = None
            if path.exists():
                try:
                    record = json.loads(path.read_text())
                except json.JSONDecodeError:
                    pass
            if record is None or record["status"] == "error":
                todo.append(index)
            else:
                records[index] = record
        if todo:
            for record in run_case(problem, case_id, todo, llm, args.temperature):
                path = run_dir / "cases" / case_id / f"{record['sample_id']}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = path.with_suffix(".tmp")
                temp_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
                temp_path.replace(path)
                if record["status"] != "ok":
                    tqdm.write(f"{case_id} {record['sample_id']}: {record['status']}")
                records[record["sample_index"]] = record
        direct_path = run_dir / "cases" / case_id / "direct.json"
        if args.direct and not direct_path.exists():
            direct = run_direct(problem, rules, case_id, args.k, llm, args.temperature)
            direct_path.parent.mkdir(parents=True, exist_ok=True)
            direct_path.write_text(json.dumps(direct, indent=2), encoding="utf-8")
        progress.update(args.k + 1)
        for index in range(args.k + 1):
            record = records[index]
            summary.append({
                "case_id": case_id, "sample_id": record["sample_id"], "status": record["status"],
                "temperature": record["temperature"], "seed": record["seed"],
                "elapsed_s": record["elapsed_s"], "n_retries": record["n_retries"],
            })
        pd.DataFrame(summary).to_csv(run_dir / "summary.csv", index=False)
    progress.close()
    print(f"Results saved in {run_dir}")


if __name__ == "__main__":
    main()
