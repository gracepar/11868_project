# DFlash and EAGLE-3 decoding experiments

11-868 project on how batch size, draft length, and input context affect speculative decoding performance. We use Qwen3-4B with DFlash and EAGLE-3, static batching, and greedy decoding.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-gpu.txt
```

## Run

```bash
python sweep.py --requests data/generated/gsm8k-96.jsonl
python sweep.py --method eagle3 --config config-eagle3.json --requests data/generated/gsm8k-96.jsonl
```

Set batch sizes and draft lengths with `--batch-sizes` and `--ks`. K=0 is the autoregressive baseline. For EAGLE-3, K counts draft tree nodes. Use `--cache-strategy compact` or `--cache-strategy masked`.

Results are saved in `results/<input file stem>/` (with an `-eagle3` suffix for EAGLE-3). See [RUN_SWEEP.md](RUN_SWEEP.md) for more run options.

The decoding loop in `spec_decode.py` is adapted from [DFlash](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16/blob/main/dflash.py). `eagle3.py` adapts tree drafting from [EAGLE](https://github.com/SafeAILab/EAGLE) (`eagle/model/cnets.py`) using the [AngelSlim checkpoint](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3).
