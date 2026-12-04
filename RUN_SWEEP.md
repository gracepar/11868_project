# Running experiments

Run commands from the repo root after installing the requirements.

## Sweep

```bash
python sweep.py --requests data/generated/gsm8k-96.jsonl
python sweep.py --requests data/generated/longbench-v1-lcc-96.jsonl
python sweep.py --requests data/generated/gsm8k-96.jsonl --batch-sizes 1,2 --ks 0,15 --dry-run
```

The request count must be divisible by each batch size. `--dry-run` checks the settings without loading models.

Use `config.json` for model settings, dtype and token limits. For long prompts, a separate config can set `max_total_tokens` to 32768 and enable `sdpa_repeat_kv` and `expandable_segments`. Start with B=1 to check GPU memory.

To disable NVML sampling, set `NVML = False` in `sweep.py`.

## Data

```bash
python prepare_data.py --dataset mbpp --count 96 --revision main --output data/generated/mbpp-96.jsonl
```

Custom JSONL files use this format:

```jsonl
{"request_id":"custom-1","messages":[{"role":"user","content":"Explain how a GPU works."}]}
```

Use a unique request ID per line.

## Single run and comparison

```bash
python run.py --method dflash --batch-size 8 --k 4 --requests data/generated/gsm8k-96.jsonl --output results/B8-K4
python run.py --method target_only --requests data/generated/gsm8k-96.jsonl --output results/target-only
python compare.py results/target-only/requests.jsonl results/B8-K4/requests.jsonl
```

## Results

Each sweep writes `grid.csv`, metric tables and `bottleneck.md` under `results/<input file stem>/`. Individual settings have a manifest, request outputs and summary CSV.

Running the same sweep again skips finished settings and retries interrupted ones. After an OOM, larger K values at the same batch size are skipped. Move the old result directory before changing the config or cache strategy.

```bash
python make_table.py results/gsm8k-96
python bottleneck_analysis.py results/gsm8k-96
python -m unittest discover -s tests
```
