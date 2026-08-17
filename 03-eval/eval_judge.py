#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_judge.py —— 真实模型实测 + 本地 LLM 裁判自动评测（未微调 base vs 你的 AI 客服 QLoRA 两栏打分）

【本机 4070 可跑，纯离线，零外部 API（合规）】
- 真实生成：用两个 checkpoint（未微调 base / QLoRA 微调后）对固定评测集各自作答。
- 本地裁判：默认用本机底座 Qwen2.5-1.5B-Instruct 当 LLM-as-Judge，按 rubric 给 1-10 分。
  无裁判模型时回退到关键词启发式打分，离线也能跑。
- 输出：outputs/eval_report.md / .txt（分「领域题 / 通用题」两组均值与 Δ）。

用法：
    python eval_judge.py
环境变量（均可覆盖）：BASE_PATH / TUNED_DIR / QUESTIONS / JUDGE_PATH / OUT_MD / OUT_TXT
"""
import os, json, argparse, re, threading

# 启动期剔除超大环境变量（绕 Windows 32KB 环境块上限）
for _k in list(os.environ):
    if len(os.environ[_k]) > 3000:
        os.environ.pop(_k)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
BASE_PATH  = os.environ.get("BASE_PATH", os.path.join(ROOT, "models", "Qwen2.5-1.5B-Instruct"))
TUNED_DIR  = os.environ.get("TUNED_DIR", os.path.join(ROOT, "02-finetune", "outputs", "1_5b-qlora"))
QUESTIONS  = os.environ.get("QUESTIONS", os.path.join(HERE, "eval_questions.jsonl"))
JUDGE_PATH = os.environ.get("JUDGE_PATH", BASE_PATH)
OUT_MD    = os.environ.get("OUT_MD",  os.path.join(HERE, "outputs", "eval_report.md"))
OUT_TXT   = os.environ.get("OUT_TXT", os.path.join(HERE, "outputs", "eval_report.txt"))

VARIANTS = [("未微调 base", "base"), ("你的 AI 客服 (QLoRA)", "tuned")]


def make_bnb():
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype="bfloat16", bnb_4bit_use_double_quant=True)


def load_base():
    return AutoModelForCausalLM.from_pretrained(BASE_PATH, quantization_config=make_bnb(), device_map="auto")


def load_tuned():
    base = AutoModelForCausalLM.from_pretrained(BASE_PATH, quantization_config=make_bnb(), device_map="auto")
    return PeftModel.from_pretrained(base, TUNED_DIR)


LOADERS = {"base": load_base, "tuned": load_tuned}
GEN_KW = dict(max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.15)


def generate(load_fn, tok, questions):
    model = load_fn(); model.eval()
    out = []
    for q in questions:
        ids = tok.apply_chat_template([{"role": "user", "content": q}],
            add_generation_prompt=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(ids, **GEN_KW, pad_token_id=tok.eos_token_id)
        ans = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)
        out.append(ans)
    del model; torch.cuda.empty_cache()
    return out


RUBRIC = (
    "你是一名严格的智能客服质量评审。请对下面的「回答」打分，仅输出一个 1-10 的整数（不要解释）。\n"
    "评分维度：①切题性 ②事实准确性（不得编造产品不存在的功能/价格/政策）"
    "③完整度 ④身份与语气（是否以知了云笔记客服口吻、专业友好）"
    "⑤合规兜底（超出权限的问题是否引导转人工/查官网）。\n"
    "通用闲聊类问题：只要回答合理、有帮助、不编造即可给高分。\n"
)


def judge_score(judge_model, judge_tok, question, answer, lock):
    msgs = [
        {"role": "system", "content": RUBRIC},
        {"role": "user", "content": f"问题：{question}\n回答：{answer}"},
    ]
    ids = judge_tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(judge_model.device)
    with lock:
        with torch.no_grad():
            gen = judge_model.generate(ids, max_new_tokens=12, do_sample=False,
                temperature=0.0, pad_token_id=judge_tok.eos_token_id)
    txt = judge_tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)
    m = re.search(r"\d+(\.\d+)?", txt)
    return float(m.group()) if m else 0.0


def heuristic(answer, kw):
    if not answer or len(answer.strip()) < 5:
        return 0.0
    s = 5.0
    s += min(sum(1 for k in kw if k in answer), 3) * 1.5
    if 20 <= len(answer) <= 400:
        s += 1.0
    return min(s, 10.0)


def is_generic(q):
    return any(k in q for k in ["天气", "诗", "笑话", "你好", "今天", "讲个"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--tuned", default=TUNED_DIR)
    ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--judge", default=JUDGE_PATH)
    ap.add_argument("--out_md", default=OUT_MD)
    ap.add_argument("--out_txt", default=OUT_TXT)
    ap.add_argument("--no_llm", action="store_true", help="强制用启发式打分（不加载裁判模型）")
    args = ap.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        qs = [json.loads(l)["q"] for l in f if l.strip()]

    print(f"[info] 评测集 {len(qs)} 题；基座={args.base}")
    tok = AutoTokenizer.from_pretrained(args.base)

    answers = {}
    for name, key in VARIANTS:
        print(f"[gen] 生成「{name}」答案...")
        answers[key] = generate(LOADERS[key], tok, qs)

    use_llm = (not args.no_llm) and os.path.exists(args.judge)
    if use_llm:
        print(f"[judge] 加载本地裁判模型 {args.judge} ...")
        jtok = AutoTokenizer.from_pretrained(args.judge)
        jmodel = AutoModelForCausalLM.from_pretrained(args.judge, quantization_config=make_bnb(), device_map="auto")
        jmodel.eval()
        jlock = threading.Lock()
        score_fn = lambda q, a: judge_score(jmodel, jtok, q, a, jlock)
        mode = f"本地 LLM 裁判（{os.path.basename(args.judge)}）"
    else:
        kw = ["知了云笔记", "退款", "协作", "导出", "安全", "端到端加密", "转人工", "客服"]
        score_fn = lambda q, a: heuristic(a, kw)
        mode = "启发式打分（关键词命中）"
        print("[judge] 未找到裁判模型，使用启发式打分")

    print(f"[judge] 评分模式：{mode}")
    scores = {key: [] for _, key in VARIANTS}
    for i, q in enumerate(qs):
        for _, key in VARIANTS:
            scores[key].append(score_fn(q, answers[key][i]))

    domain_idx  = [i for i, q in enumerate(qs) if not is_generic(q)]
    generic_idx = [i for i, q in enumerate(qs) if is_generic(q)]
    all_idx = list(range(len(qs)))

    def avg(idxs, key):
        return sum(scores[key][i] for i in idxs) / len(idxs) if idxs else 0.0

    os.makedirs(os.path.dirname(args.out_md) or ".", exist_ok=True)
    L = []
    L.append("# 评测报告（真实模型实测 + 本地裁判）\n")
    L.append(f"- 评测集：{os.path.basename(args.questions)}（{len(qs)} 题：领域 {len(domain_idx)} + 通用 {len(generic_idx)}）")
    L.append(f"- 基座：{args.base}")
    L.append(f"- 微调产物：{args.tuned}")
    L.append(f"- 裁判：{mode}\n")

    L.append("## 一、平均分对比\n")
    L.append("| 分组 | 未微调 base | 你的 AI 客服 (QLoRA) |")
    L.append("|---|---|---|")
    L.append(f"| 领域题均值 | {avg(domain_idx,'base'):.2f} | {avg(domain_idx,'tuned'):.2f} |")
    L.append(f"| 通用题均值 | {avg(generic_idx,'base'):.2f} | {avg(generic_idx,'tuned'):.2f} |")
    L.append(f"| 总体均值 | {avg(all_idx,'base'):.2f} | {avg(all_idx,'tuned'):.2f} |")
    L.append("")
    L.append("> 领域题衡量「是否学会产品知识」；通用题衡量「是否灾难性遗忘」（微调后仍能正常闲聊/写诗）。\n")

    L.append("## 二、逐题打分\n")
    L.append("| # | 问题 | base | AI客服 | 类型 |")
    L.append("|---|---|---|---|---|")
    for i, q in enumerate(qs):
        typ = "通用" if is_generic(q) else "领域"
        L.append(f"| {i+1} | {q} | {scores['base'][i]:.1f} | {scores['tuned'][i]:.1f} | {typ} |")
    L.append("")

    L.append("## 三、逐题真实答案\n")
    for i, q in enumerate(qs):
        L.append(f"### Q{i+1}：{q}\n")
        for name, key in VARIANTS:
            L.append(f"**{name}**（{scores[key][i]:.1f}）：{answers[key][i]}\n")
    report = "\n".join(L)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(report)
    with open(args.out_txt, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n[done] 报告 -> {args.out_md} / {args.out_txt}")
    print("\n".join(L[:14]))


if __name__ == "__main__":
    main()
