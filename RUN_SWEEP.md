# Running experiments

Run commands from the repo root after installing the requirements.

## Sweep

```bash
python sweep.py --requests data/generated/gsm8k-96.jsonl
python sweep.py --requests data/generated/longbench-v1-lcc-96.jsonl
python sweep.py --method eagle3 --config config-eagle3.json --requests data/generated/gsm8k-96.jsonl
python sweep.py --requests data/generated/gsm8k-96.jsonl --batch-sizes 1,2 --ks 0,15 --dry-run
```

The default batch sizes are 1, 2, 4, 8, 16, 32 and K values are 0, 1, 3, 7, 11, 15. The request count must be divisible by each batch size. `--dry-run` checks settings without loading models.

Use `config.json` for DFlash and `config-eagle3.json` for EAGLE-3. Both use fp32 and greedy decoding. EAGLE-3 uses top-k 10 and depth 7, following the DFlash paper (arXiv:2602.06036, Sec. 5.1). A verification step processes K+1 tokens for either method. DFlash supports K up to 15; EAGLE-3 supports K up to 63.

For long document QA prompts, use `config-long.json`, which enables `sdpa_repeat_kv` and `expandable_segments` and sets the context limit to 32768. Start with B=1 to check GPU memory.

```bash
python sweep.py --requests data/generated/longbench-docqa-32k.jsonl --config config-long.json --batch-sizes 1
```

Use `--cache-strategy compact` (default) or `--cache-strategy masked`. Set `NVML = False` in `sweep.py` to disable NVML sampling.

## Data

Generated requests for GSM8K, MBPP, Alpaca, CNN/DailyMail and LongBench are included in `data/generated/`. To regenerate supported datasets:

```bash
python prepare_data.py --dataset mbpp --count 96 --revision main --output data/generated/mbpp-96.jsonl
python prepare_data.py --dataset longbench-v1 --subsets lcc lcc_e --select shortest --count 96 --revision 5e628be450b7e67fb7ae6e201bd6d8f7056f7672 --output data/generated/longbench-v1-lcc-96.jsonl
python prepare_data.py --dataset longbench --domain "Single-Document QA" "Multi-Document QA" --max-prompt-tokens 32624 --config config-long.json --count all --revision 2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9 --output data/generated/longbench-docqa-32k.jsonl
```

Use a new output filename when regenerating existing data. Custom JSONL files use this format:

```jsonl
{"request_id":"custom-1","messages":[{"role":"user","content":"Explain how a GPU works."}]}
```

Use a unique request ID per line. LongBench prompts are not automatically truncated.

## Single run and comparison

```bash
python run.py --method dflash --batch-size 8 --k 7 --requests data/generated/gsm8k-96.jsonl --output results/B8-K7
python run.py --method eagle3 --config config-eagle3.json --batch-size 8 --k 7 --requests data/generated/gsm8k-96.jsonl --output results/eagle3-B8-K7
python run.py --method target_only --requests data/generated/gsm8k-96.jsonl --output results/target-only
python compare.py results/target-only/requests.jsonl results/B8-K7/requests.jsonl
```

## SLURM

```bash
sbatch --job-name=eagle3-gsm8k slurm/eagle3-sweep.sbatch data/generated/gsm8k-96.jsonl
sbatch slurm/eagle3-validate.sbatch
sbatch slurm/longbench-v1.sbatch
sbatch slurm/longbench-v2.sbatch
```

## Results

Each sweep writes `grid.csv`, metric tables and `bottleneck.md` under `results/<input file stem>/` or `results/<input file stem>-eagle3/`. Individual settings have a manifest, request outputs and summary CSV.

Running the same sweep again skips finished settings and retries interrupted ones. After an OOM, larger K values at the same batch size are skipped. Move the old result directory before changing the config or cache strategy.

Decode throughput excludes prefill time and the first output token. Acceptance length excludes the bonus token; `mean_tokens_per_step` includes it. Memory bandwidth is estimated from model shapes and slot counters rather than measured by hardware counters. EAGLE-3 draft memory traffic is not modeled.

```bash
python make_table.py results/gsm8k-96
python bottleneck_analysis.py results/gsm8k-96
python -m unittest discover -s tests
```
