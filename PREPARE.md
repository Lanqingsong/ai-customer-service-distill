# 换环境 / 直播前准备清单（PREPARE）

> 目标：把本仓库搬到「另一台你控制的机器 / 直播环境」，**所有素材和教案都能跑通**。
> 适用前提：目标机有 NVIDIA GPU（≥12G 显存，如 4070/4080/4090）、能装 CUDA 驱动、能联网（国内镜像即可，无需翻墙）。

## 零、国内镜像速查（面向国内网络，全部走国内镜像，无需翻墙）

| 用途 | 镜像 / 命令 | 说明 |
|---|---|---|
| pip 包 | `-i https://pypi.tuna.tsinghua.edu.cn/simple` | 清华源，装依赖提速 |
| conda | `conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/` | 清华 conda 源 |
| PyTorch wheel | `--index-url https://download.pytorch.org/whl/cu118` | 官方 cu118 wheel（按本机 CUDA 选 cu121/cu124） |
| 模型下载 | **ModelScope 魔搭**（默认） | 见 `download_model.py`，`MODELSCOPE_ENDPOINT=https://modelscope.cn`，国内 CDN 免翻墙 |
| HuggingFace | 被墙，不依赖 | 本仓库不直连 HF |

**结论**：依赖走 pip 清华源、模型走 ModelScope 魔搭——这是国内最稳的默认路径。

## 一、最小素材清单（必带）

| 素材 | 是否在仓库内 | 备注 |
|---|---|---|
| 全部 `.py` / `.md` / `.json` / `.jsonl` | ✅ git 已带 | 直接 clone |
| 模型权重 `models/Qwen2.5-1.5B-Instruct` | ❌ 被 `.gitignore` 排除 | 需预置（见下） |
| 训练产物 `02-finetune/outputs/...` | ❌ 排除 | 现场训练生成 |
| Python 环境（torch 等） | ❌ | 现场 `pip install` |

**唯一硬断点 = 模型权重**。两件解决方式（直播前做，别现场处理）：
1. **最稳**：从你本机把 `models/Qwen2.5-1.5B-Instruct`（约 3G）拷到目标机 `<仓库根>/models/` 同路径；
2. **联网**：目标机跑 `python 02-finetune/download_model.py`（走魔搭国内 CDN，断点续传）。

## 二、环境准备（直播前装好，别现场装）

```bash
# 1) 建 Python 环境（按目标机 CUDA 选 cuXXX；以下 cu118 示例）
conda create -n ft python=3.11 -y && conda activate ft
pip install "torch==2.7.1+cu118" --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.lock.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2) 预置模型到 <仓库根>/models/Qwen2.5-1.5B-Instruct
python 02-finetune/download_model.py          # 默认走魔搭，无需翻墙
#    方式 B：直接把本机 models/ 下对应目录拷到目标机同路径（你控制的两台机之间最省事）

# 3) 验证 GPU 可见
python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"
```

> 蒸馏直播另需：`pip install openai -i https://pypi.tuna.tsinghua.edu.cn/simple`，以及一个教师 API key（见第三步）。

## 三、30 分钟直播流程（按这个顺序最顺）

| 时间 | 环节 | 命令 / 动作 |
|---|---|---|
| 0–3′ | 开场：为什么要有自己的 AI 客服 | 口播（讲清"蒸馏造数 + 微调"不是从零训模型）|
| 3–7′ | 概念图：数据蒸馏 vs 模型蒸馏 + 整体架构 | 图示（教师→数据→微调→评测）|
| 7–15′ | **Step1 数据蒸馏** | 展示 `product_profile.json` → `python 01-data-distill/distill.py`（填 key 真调）；若网络不稳，直接用已入库的 `customer_service.jsonl` |
| 15–23′ | **Step2 微调** | `python 02-finetune/qlora_train.py --smoke` 先冒烟，再 `python 02-finetune/qlora_train.py` 正式（4070 约 1–3 分钟）|
| 23–28′ | **Step3 评测** | `python 03-eval/app_compare.py` 开浏览器两栏对比；`python 03-eval/eval_judge.py` 出打分报告 |
| 28–30′ | 总结 + 仓库地址 + "换你自己的产品资料即可复现" | 口播 |

> 直播提示：`--smoke` 只跑 1 步，用来在观众面前确认环境/路径无误；正式训练观感最好。若时间紧，蒸馏可直接用已蒸馏数据集，把时间留给微调与评测两个"看得见效果"的环节。

## 四、常见坑

- **HF 被墙**：本仓库不直连 HF，模型只走魔搭；若你手动改过 `MODELSCOPE_ENDPOINT`，确认是 `https://modelscope.cn`。
- **CUDA 版本不对**：`nvidia-smi` 看驱动支持的最高 CUDA → 选对应 `cuXXX` 的 torch wheel，否则 `torch.cuda.is_available()` 为 False。
- **4-bit 训练后自测乱码**：脚本已内置 `model.eval()`，切勿删；自测前必须切回 eval 模式。
- **蒸馏直播失败**：教师 API key 缺失/超时 → 立即切到已入库的 `customer_service.jsonl`，不影响后续。
- **死代理**：若环境有 `HTTP_PROXY/HTTPS_PROXY` 指向无效地址导致装包/下载卡死，运行前先 `set HTTPS_PROXY= & set HTTP_PROXY=`（PowerShell）或 `unset`（bash）清空。

## 五、换你自己的产品

1. 改 `01-data-distill/product_profile.json` 为你的产品资料；
2. 重跑 `distill.py` 生成你的客服数据（或直接手改 `customer_service.jsonl`）；
3. 重跑微调与评测即可。代码零改动。
