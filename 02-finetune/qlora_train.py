#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qlora_train.py —— 在 RTX 4070(12G) 上用 QLoRA 微调 Qwen2.5-1.5B-Instruct，得到「你的 AI 客服」

【本机执行】需要 GPU（4070 12G 即可）+ Python 环境含：
    torch, transformers, peft, trl, datasets, bitsandbytes
（已验证环境见 PREPARE.md；依赖锁版本见 requirements.lock.txt）

数据：默认用 ../01-data-distill/customer_service.jsonl（产品客服对话，messages 格式）。
模型：Qwen2.5-1.5B-Instruct（Instruct 基座，魔搭下载到本地 models/）。
训练目标：把通用底座变成「懂知了云笔记的专属客服」——肉眼可见的差距。

用法：
    # 冒烟测试（1 步，验证环境/路径对不对）
    python qlora_train.py --smoke
    # 正式训练（1.5B QLoRA 在 4070 上约 1-3 分钟）
    python qlora_train.py

环境变量（均可覆盖）：
    MODEL_PATH   本地模型目录（默认 <仓库根>/models/Qwen2.5-1.5B-Instruct）
    DATA_PATH    训练数据 jsonl
    OUT_DIR      适配器输出目录
    SELFTEST_FILE 自测问题文件（每行一条；不指定则用内置产品三问）
"""
import os
import argparse

# 在受限环境（注入了超大变量的 CI/代理沙箱）里，Windows 对环境块总大小有 32KB 限制，
# accelerate 初始化时会因个别超大变量报 "environment variable is longer than 32767 characters"。
# 这里在启动期剔除超大变量，保证教学机/云机都能跑。
for _k in list(os.environ):
    if len(os.environ[_k]) > 3000:
        os.environ.pop(_k)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

# ---------- 0. 参数 ----------
parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true", help="只跑 1 步，验证环境")
args = parser.parse_args()

MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(REPO_ROOT, "models", "Qwen2.5-1.5B-Instruct"))
DATA_PATH = os.environ.get("DATA_PATH", os.path.join(REPO_ROOT, "01-data-distill", "customer_service.jsonl"))
MAX_SEQ = 2048
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(HERE, "outputs", "1_5b-qlora"))

print(f"[info] MODEL_PATH = {MODEL_PATH}")
print(f"[info] DATA_PATH  = {DATA_PATH}")
print(f"[info] OUT_DIR    = {OUT_DIR}")

# ---------- 1. 量化配置（QLoRA 关键：4-bit NF4 底座）----------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype="bfloat16",
    bnb_4bit_use_double_quant=True,
)

# ---------- 2. 加载底座（本地，4-bit）----------
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
)
model.config.use_cache = False  # 训练时关闭 cache
print(f"[info] 底座加载完成，显存占用：{model.get_memory_footprint()/1e9:.2f} GB（4-bit）")

# ---------- 3. 加 LoRA 适配器（只训这少量参数）----------
# target_modules 覆盖 MLP+Attention（现代 LoRA 最佳实践，效果更接近全量）
lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # 打印可训参数占比

# ---------- 4. 读数据（messages 格式，产品客服）----------
dataset = load_dataset("json", data_files=DATA_PATH, split="train")
# 保留 messages 字段，交给 TRL 做「只训助手回答」(assistant_only_loss)——
# 这是 base 模型指令微调的关键：避免模型只学会"续写"，而学会"按要求作答"。
print(f"[info] 数据条数：{len(dataset)}")

# ---------- 5. 训练 ----------
training_args = SFTConfig(
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    warmup_steps=5,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=False,
    bf16=True,                # 4070 支持 bf16
    logging_steps=1,
    optim="adamw_8bit",       # 8-bit 优化器，省显存
    weight_decay=0.01,
    lr_scheduler_type="linear",
    seed=3407,
    output_dir=OUT_DIR,
    save_strategy="no",       # 教学：只留最终 adapter，省空间
    report_to="none",
    max_steps=1 if args.smoke else -1,
    max_length=MAX_SEQ,
    assistant_only_loss=True,  # 仅对助手回答部分计算损失
)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    args=training_args,
)
print("[info] 开始训练 ...")
trainer.train()

# ---------- 6. 只存 adapter（几十 MB）----------
os.makedirs(OUT_DIR, exist_ok=True)
model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print(f"[done] QLoRA 完成，adapter -> {OUT_DIR}/（基座：{MODEL_PATH}）")

# ---------- 7. 快速自测 ----------
model.eval()  # 关键：训练后必须切回 eval 模式，否则 4-bit+LoRA 下生成会退化成乱码


def ask(prompt, max_new_tokens=200):
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    out = model.generate(
        inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.15,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)


# 自测问题：默认产品三问；换产品时用 SELFTEST_FILE 指向一个每行一条问题的 txt 覆盖
_SELFTEST_FILE = os.environ.get("SELFTEST_FILE")
if _SELFTEST_FILE and os.path.exists(_SELFTEST_FILE):
    with open(_SELFTEST_FILE, encoding="utf-8") as _f:
        _prompts = [ln.strip() for ln in _f if ln.strip()]
else:
    _prompts = [
        "你们产品是做什么的？",
        "专业版和团队版有什么区别？",
        "我的笔记会被拿去训练吗？",
    ]
for prompt in _prompts:
    print(f"\n[自测] 问：{prompt}")
    print(f"[自测] 答：{ask(prompt)}")
