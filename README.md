# Distill Your Own AI Customer-Service Model — From 0 to 1

A hands-on repository that shows how to turn **your product documentation** into a working AI customer-service model on a single consumer GPU (RTX 4070 / 12 GB). We use an open-source teacher model to *distill* support dialogues, then fine-tune a ready base (Qwen2.5-1.5B) with QLoRA.

## What you'll build

A small fine-tuned Qwen2.5-1.5B model that answers questions about **your** product — trained entirely on one consumer GPU.

## Method

**Data distillation + fine-tuning** — not pretraining a tiny model from scratch (that is MiniMind's route). We borrow an open-source teacher only to *generate training data*, then fine-tune a usable product model on consumer hardware.

**Compliance-first:** the product model is built only from open-source bases (Qwen2.5, Apache-2.0). Closed commercial APIs (GPT/Claude) are used solely to *generate training data*, never baked into the model itself.

## Requirements

- Python 3.11
- A CUDA-capable GPU with ≥ 12 GB VRAM (RTX 4070 / 4080 / 4090)
- An existing PyTorch + CUDA environment (we do **not** reinstall torch for you — see Installation)
- ~3 GB disk for the base model (downloaded once)

## Installation

```bash
git clone <repo-url> && cd ai-customer-service-distill

# 1) (Optional) create / activate your own environment
conda create -n ft python=3.11 -y && conda activate ft

# 2) Install dependencies. This uses YOUR existing torch/CUDA — no forced reinstall.
pip install -r requirements.txt
#    China mirror: append  -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3) Get the base model. Default: auto-download Qwen2.5-1.5B via ModelScope (China CDN, no proxy).
python 02-finetune/download_model.py
#    Or place your own copy at models/Qwen2.5-1.5B-Instruct
```

> If you do not have PyTorch yet, install it from https://pytorch.org/get-started/locally/ matching your CUDA version. Do **not** blindly copy a `cu118` wheel if your CUDA differs.

## Usage

### Step 1 — Data distillation (optional; a sample is included)

```bash
TEACHER_API_KEY=sk-xxx python 01-data-distill/distill.py
# A pre-distilled customer_service.jsonl already ships in the repo, so you can skip this.
```

### Step 2 — Fine-tune (QLoRA, ~1–3 min on a 4070)

```bash
python 02-finetune/qlora_train.py --smoke   # dry-run 1 step to verify env/paths
python 02-finetune/qlora_train.py           # full training
```

### Step 3 — Evaluate

```bash
python 03-eval/eval_judge.py            # scores base vs. tuned model
python 03-eval/app_compare.py           # opens a two-pane browser view at http://127.0.0.1:7860
```

## Project structure

```
01-data-distill/   product_profile.json · distill.py · customer_service.jsonl
02-finetune/       qlora_train.py · download_model.py
03-eval/           eval_judge.py · app_compare.py · eval_questions.jsonl
requirements.txt        core deps (uses your existing torch)
requirements.lock.txt   validated version stack (reference only)
```

## Bring your own product

1. Edit `01-data-distill/product_profile.json` with your product info.
2. Re-run `distill.py` (or edit `customer_service.jsonl` directly).
3. Re-run fine-tune & evaluate. **No code changes needed.**

## Notes for China / offline use

- **Dependencies:** Tsinghua pip mirror (`-i https://pypi.tuna.tsinghua.edu.cn/simple`).
- **Models:** ModelScope (`MODELSCOPE_ENDPOINT=https://modelscope.cn`), no proxy needed.
- **HuggingFace** is never contacted directly by this repo.

## Troubleshooting

- **CUDA mismatch:** `python -c "import torch; print(torch.cuda.is_available())"` must print `True`. Install a torch build matching your CUDA (see pytorch.org).
- **4-bit eval garbles text:** scripts call `model.eval()` internally — keep it.
- **Distillation fails** (missing/expired teacher key): just use the bundled `customer_service.jsonl`.
- **Stuck on a dead proxy:** if `HTTP_PROXY`/`HTTPS_PROXY` point to an invalid address, clear them before running:
  - PowerShell: `set HTTPS_PROXY= ` / `set HTTP_PROXY= `
  - bash: `unset HTTPS_PROXY HTTP_PROXY`
