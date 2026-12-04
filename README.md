# DFlash decoding experiments

11-868 project on how batch size, draft length, and input context affect DFlash decoding performance. We use Qwen3-4B and Qwen3-4B-DFlash-b16 with static batching and greedy decoding.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-gpu.txt
```

## Run

```bash
python sweep.py --requests data/generated/gsm8k-96.jsonl
```

Set batch sizes and draft lengths with `--batch-sizes` and `--ks`, or edit the defaults in `sweep.py`. K=0 is the autoregressive baseline. Set `CACHE_STRATEGY` to `compact` or `masked` in `sweep.py`.

Results are saved in `results/<input file stem>/`. See [RUN_SWEEP.md](RUN_SWEEP.md) for more run options.

The decoding loop in `spec_decode.py` is adapted from [DFlash](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16).
