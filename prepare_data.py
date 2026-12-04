"""Create JSONL request files from Hugging Face datasets."""
import argparse
import json
import zipfile
from pathlib import Path

# Templates from THUDM/LongBench config/dataset2prompt.json; _e uses the base template.
LONGBENCH_V1_PROMPTS = {
    "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
    "repobench-p": "Please complete the code given below. \n{context}{input}Next line of code:\n",
}


def longbench_v1_rows(subsets, revision):
    # Read data.zip directly; datasets >= 4 does not support loading scripts.
    from huggingface_hub import hf_hub_download
    archive = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset", revision=revision)
    with zipfile.ZipFile(archive) as z:
        for name in subsets:
            # Split on newline only: LongBench contains U+2028.
            for line in z.read(f"data/{name}.jsonl").decode().split("\n"):
                if line.strip():
                    yield name, json.loads(line)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["gsm8k", "mbpp", "longbench", "longbench-v1"], required=True)
    p.add_argument("--count", default="96", help="Number of samples, or 'all' for every eligible sample")
    p.add_argument("--revision", required=True, help="Dataset commit SHA for reproducibility")
    p.add_argument("--output", required=True)
    p.add_argument("--domain", nargs="+", default=["Multi-Document QA"],
                   choices=["Single-Document QA", "Multi-Document QA", "Long In-context Learning",
                            "Long-dialogue History Understanding", "Code Repository Understanding",
                            "Long Structured Data Understanding"],
                   help="LongBench v2 domains to keep (default: Multi-Document QA)")
    p.add_argument("--subsets", nargs="+", default=["lcc", "lcc_e"],
                   help="LongBench v1 subsets to read (default: lcc lcc_e); templates exist for "
                        + ", ".join(LONGBENCH_V1_PROMPTS) + " and their _e variants")
    p.add_argument("--select", choices=["first", "shortest"], default="first",
                   help="'first': first --count eligible samples in file order; 'shortest': the --count samples "
                        "with the fewest prompt tokens (ties in file order), written shortest first")
    p.add_argument("--max-prompt-tokens", type=int,
                   help="Skip samples whose chat-templated prompt exceeds this many tokens (tokenized as run.py does)")
    p.add_argument("--config", default="config.json",
                   help="Config whose target_model / target_revision supply the tokenizer for --max-prompt-tokens / --select shortest")
    args = p.parse_args()
    if args.count != "all" and (not args.count.isdigit() or int(args.count) < 1):
        p.error("count must be a positive integer or 'all'")
    count = None if args.count == "all" else int(args.count)
    if args.max_prompt_tokens is not None and args.max_prompt_tokens < 1:
        p.error("max-prompt-tokens must be positive")
    if args.select == "shortest" and count is None:
        p.error("--select shortest needs a numeric --count")
    for name in args.subsets:
        if name.removesuffix("_e") not in LONGBENCH_V1_PROMPTS:
            p.error(f"no LongBench v1 prompt template for subset {name!r}")
    from datasets import load_dataset
    from huggingface_hub import HfApi
    tokenizer = tokenizer_info = None
    if args.max_prompt_tokens is not None or args.select == "shortest":
        from transformers import AutoTokenizer
        cfg = json.loads(Path(args.config).read_text())
        tokenizer_sha = HfApi().model_info(cfg["target_model"], revision=cfg["target_revision"]).sha
        tokenizer = AutoTokenizer.from_pretrained(cfg["target_model"], revision=tokenizer_sha)
        tokenizer_info = {"model": cfg["target_model"], "revision": tokenizer_sha}
    spec = {"gsm8k": ("openai/gsm8k", "main", "test"),
            "mbpp": ("google-research-datasets/mbpp", "sanitized", "test"),
            "longbench": ("THUDM/LongBench-v2", None, "train"),
            "longbench-v1": ("THUDM/LongBench", None, "test")}
    repo, subset, split = spec[args.dataset]
    sha = HfApi().dataset_info(repo, revision=args.revision).sha
    if args.dataset == "longbench-v1":
        ds = longbench_v1_rows(args.subsets, sha)
    else:
        ds = ((None, item) for item in load_dataset(repo, subset, split=split, revision=sha))
    rows = []
    seen_ids = set()
    for i, (lb_subset, item) in enumerate(ds):
        if args.dataset == "gsm8k":
            prompt = item["question"] + "\nSolve the problem and explain briefly."
        elif args.dataset == "mbpp":
            prompt = "Write Python code for the following task:\n" + item["prompt"]
        elif args.dataset == "longbench-v1":
            if item["_id"] in seen_ids:  # Deduplicate overlapping base and _e samples.
                continue
            seen_ids.add(item["_id"])
            prompt = LONGBENCH_V1_PROMPTS[lb_subset.removesuffix("_e")].format(**item)
        else:
            if item["domain"] not in args.domain:
                continue
            choices = "\n".join(f"{c}. {item['choice_' + c]}" for c in "ABCD")
            prompt = f"{item['context']}\n\n{item['question']}\n{choices}\nAnswer with the correct option letter."
        messages = [{"role": "user", "content": prompt}]
        extra = {}
        if args.dataset == "longbench":
            extra = {"domain": item["domain"], "sub_domain": item["sub_domain"], "difficulty": item["difficulty"]}
        elif args.dataset == "longbench-v1":
            extra = {"subset": lb_subset, "language": item.get("language"), "answers": item["answers"]}
        if tokenizer is not None:
            # Match run.py chat-template tokenization.
            n = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=False))
            if args.max_prompt_tokens is not None and n > args.max_prompt_tokens:
                continue
            extra.update(prompt_tokens=n, max_prompt_tokens=args.max_prompt_tokens, tokenizer=tokenizer_info)
        sample_id = str(item.get("_id", item.get("task_id", i)))
        rows.append({"request_id": f"{args.dataset}-{sample_id}", "dataset": args.dataset,
                     "sample_id": sample_id, "source": repo, "source_revision": sha, "split": split,
                     "template": "longbench-v1-official" if args.dataset == "longbench-v1" else "project-zero-shot-v1", **extra, "messages": messages})
        if len(rows) == count and args.select == "first":
            break
    if args.select == "shortest":
        rows = sorted(rows, key=lambda row: row["prompt_tokens"])[:count]
    if not rows or (count is not None and len(rows) != count):
        raise ValueError(f"Only found {len(rows)} eligible examples")
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} prompts to {path}; long inputs are not truncated.")


if __name__ == "__main__":
    main()
