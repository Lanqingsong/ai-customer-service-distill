# 从 0 到 1 蒸馏一个自己的 AI 客服模型（消费级 4070 · 30 分钟 B 站实战）

> 用开源教师模型把你的**产品资料蒸馏成客服对话数据**，再在消费级显卡（RTX 4070 / 12G）上**微调**一个现成底座（Qwen2.5-1.5B），得到「你自己的 AI 客服」。完整链路：数据蒸馏 → 微调 → 评测，全部离线、国内镜像可达、30 分钟可直播跑通。

**视频占位：** _（B 站链接待发布后填入）_

---

## English Overview

**Distill your own AI customer-service model from 0 to 1** — a 30-minute, consumer-GPU (RTX 4070 / 12GB) course.

We use an **open-source teacher model** to *distill* your product docs into customer-service dialogue data, then **fine-tune** a ready-made base (Qwen2.5-1.5B) on a consumer GPU to get *your own* AI support agent. Full pipeline: **data distillation → fine-tuning → evaluation**, fully offline-friendly, with China-accessible mirrors, runnable live in 30 minutes.

Compliance-first: the student model is built only from an open-source base (Qwen2.5, Apache-2.0); no closed commercial APIs (GPT/Claude) are used to build the product model. Teacher APIs (e.g. DeepSeek) are used solely to *generate training data*.

---

## 三步跑通（详见 PREPARE.md）

```bash
# 0) 环境（国内镜像）
conda create -n ft python=3.11 -y && conda activate ft
pip install "torch==2.7.1+cu118" --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.lock.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 1) 预置模型（魔搭国内 CDN，无需翻墙）
python 02-finetune/download_model.py

# 2) 数据蒸馏（直播：填教师 key 真调；或跳过用已蒸馏数据）
TEACHER_API_KEY=sk-xxx python 01-data-distill/distill.py
#    不蒸馏也能跑：01-data-distill/customer_service.jsonl 已入库

# 3) 微调（4070 约 1-3 分钟）
python 02-finetune/qlora_train.py --smoke   # 先冒烟 1 步
python 02-finetune/qlora_train.py           # 正式训练

# 4) 评测对比
python 03-eval/eval_judge.py            # 打分报告
python 03-eval/app_compare.py           # 浏览器两栏对比（http://127.0.0.1:7860）
```

## 仓库结构

```
01-data-distill/   product_profile.json(示例产品) · distill.py(直播蒸馏) · customer_service.jsonl(已蒸馏备用)
02-finetune/       qlora_train.py(1.5B QLoRA,含--smoke) · download_model.py(魔搭下载)
03-eval/       eval_judge.py(本地裁判打分) · app_compare.py(零依赖对比页) · eval_questions.jsonl
PREPARE.md     国内镜像 / 环境 / 模型预置 / 30分钟直播流程
requirements.lock.txt   锁定依赖版本（避免 TRL API 漂移）
```

## 合规与定位

- **方法本质**：是「数据蒸馏 + 微调」，不是从随机初始化 pretrain 一个小模型（后者是 MiniMind 的路线）。我们借开源教师**造数据**、用消费级卡**微调出可用产品模型**，更务实。
- **合规前置**：最终产品模型只用开源底座；闭源商业 API 仅用于生成训练数据，不进入产品模型本身。
- **换你自己的产品**：把 `01-data-distill/product_profile.json` 换成你的产品资料，重跑蒸馏→微调即可。

## 国内网络说明

依赖走 **pip 清华源**，模型走 **ModelScope 魔搭**（默认 `MODELSCOPE_ENDPOINT=https://modelscope.cn`，无需翻墙）。详见 `PREPARE.md` 的「零、国内镜像速查」。
