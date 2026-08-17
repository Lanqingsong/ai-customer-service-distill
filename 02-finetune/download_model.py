#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 ModelScope 下载模型到本地（HF 被墙时走魔搭国内 CDN，可断点续传）。

用法（在仓库根目录执行）：
    python 02-finetune/download_model.py                          # 默认下 Qwen2.5-1.5B-Instruct 到 <仓库根>/models/
    REPO_ID=Qwen/Qwen2.5-3B-Instruct python 02-finetune/download_model.py
    MODEL_LOCAL_DIR=/abs/path python 02-finetune/download_model.py
"""
import os

os.environ.setdefault("MODELSCOPE_ENDPOINT", "https://modelscope.cn")

from modelscope import snapshot_download

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_DIR = os.environ.get("MODEL_LOCAL_DIR", os.path.join(REPO_ROOT, "models", "Qwen2.5-1.5B-Instruct"))
os.makedirs(LOCAL_DIR, exist_ok=True)

# 默认用 Qwen2.5-1.5B-Instruct（Apache 2.0，Instruct 基座，12G 卡 QLoRA 首选）。
# 想要更强可换 Qwen2.5-3B-Instruct（改 REPO_ID 即可，训练脚本无需改动）。
REPO_ID = os.environ.get("REPO_ID", "Qwen/Qwen2.5-1.5B-Instruct")
print(f"[download] 模型 {REPO_ID} -> {LOCAL_DIR}")
path = snapshot_download(
    REPO_ID,
    revision="master",
    local_dir=LOCAL_DIR,
)
print("[download] 完成，路径：", path)

import glob
for f in sorted(glob.glob(os.path.join(path, "*"))):
    size = os.path.getsize(f) / 1e9
    print(f"  {os.path.basename(f):40s} {size:6.2f} GB")
