#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
distill.py —— 用「开源/合规教师模型」把产品资料蒸馏成客服对话数据（本课程的 Step1 直播环节）

思路（数据蒸馏，不是从零训模型）：
    读 product_profile.json（你的产品资料）→ 让教师模型据此生成「用户问 / 客服答」对话
    → 写成 messages 格式 jsonl，直接喂给 02-finetune/qlora_train.py。

教师来源（任选其一，都是 OpenAI 兼容接口）：
    A. 云端 API（最省事，演示直播常用）：
         DeepSeek：  TEACHER_BASE_URL=https://api.deepseek.com/v1  TEACHER_MODEL=deepseek-chat
         （把 key 放进 .env 或环境变量 TEACHER_API_KEY，切勿提交到 git）
    B. 本地开源教师（完全离线、最合规）：
         用 vLLM / Ollama 起一个 OpenAI 兼容服务，例如 Qwen2.5-7B/14B
         TEACHER_BASE_URL=http://localhost:8000/v1  TEACHER_MODEL=Qwen2.5-7B-Instruct
         （无需 TEACHER_API_KEY，设成任意非空即可）

合规说明：教师只用来「造训练数据」，最终微调的底座是开源 Qwen2.5（Apache-2.0），
          全程不依赖任何闭源商业 API（GPT/Claude）做产品模型本身。

用法：
    # 直播蒸馏（DeepSeek，约 1-2 分钟产出 ~40 条）
    TEACHER_API_KEY=sk-xxx python distill.py
    # 本地教师
    TEACHER_BASE_URL=http://localhost:8000/v1 TEACHER_API_KEY=na TEACHER_MODEL=Qwen2.5-7B-Instruct python distill.py
    # 自定义条数 / 输出
    python distill.py --count 60 --out my_data.jsonl
"""
import os
import sys
import json
import time
import argparse

try:
    from openai import OpenAI
except ImportError:
    sys.stderr.write("[错误] 缺少 openai 库：pip install openai （仅蒸馏环节需要，训练/评测不需要）\n")
    sys.exit(1)

HERE = os.path.dirname(os.path.abspath(__file__))

SYSTEM_PROMPT = """你是一名资深智能客服培训师。我会给你一款产品的资料，请据此撰写「用户提问 → 客服专业回答」的对话样本。
要求：
1. 回答必须严格基于产品资料，不得编造资料中没有的功能、价格或政策。
2. 语气专业、友好、简洁，像真实客服；首句可自然带出产品名「知了云笔记」。
3. 涉及退款/安全/隐私等敏感问题，要给出明确、安抚且合规的答复，必要时引导查看官网或联系人工。
4. 每条只输出一个 JSON 对象：{"q": "用户问题", "a": "客服回答"}，不要额外解释。
5. 覆盖产品介绍、版本区别、价格、退款、协作、导出、安全隐私、平台支持、历史版本、网页剪藏、AI 总结、故障排查等场景。"""


def load_profile(path):
    with open(path, encoding="utf-8") as f:
        p = json.load(f)
    seed = p.get("common_qa_seed_zh", [])
    feats = "\n".join("- " + x for x in p.get("core_features", []))
    pricing = json.dumps(p.get("pricing_zh", {}), ensure_ascii=False, indent=2)
    return f"""产品名：{p.get('product_name_zh')}
定位：{p.get('positioning_zh')}
核心功能：
{feats}
价格（人民币）：
{pricing}
退款：{p.get('refund_zh')}
安全与隐私：{p.get('security_zh')}
平台支持：{p.get('platforms_zh')}
不在范围内：{p.get('out_of_scope_zh')}
""" , seed, p.get("product_name_zh")


def ask_teacher(client, model, profile_text, topic, retries=3):
    user_msg = f"产品资料如下：\n{profile_text}\n\n请围绕这个场景生成 1 条客服对话：{topic}"
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.8,
                max_tokens=600,
                timeout=60,
            )
            text = resp.choices[0].message.content.strip()
            # 兜底截取第一个 JSON 对象
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1:
                obj = json.loads(text[start:end + 1])
                if "q" in obj and "a" in obj:
                    return obj["q"].strip(), obj["a"].strip()
        except Exception as e:
            print(f"  [warn] 第{attempt+1}次调用失败：{e}", file=sys.stderr)
            time.sleep(2)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=os.path.join(HERE, "product_profile.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "customer_service.jsonl"))
    ap.add_argument("--count", type=int, default=40, help="目标生成条数（实际可能略多/略少）")
    args = ap.parse_args()

    base_url = os.environ.get("TEACHER_BASE_URL", "https://api.deepseek.com/v1")
    api_key = os.environ.get("TEACHER_API_KEY", "")
    model = os.environ.get("TEACHER_MODEL", "deepseek-chat")

    if not api_key:
        sys.stderr.write("[错误] 未设置 TEACHER_API_KEY。云端教师需 key；本地教师可随意设个非空值。\n")
        sys.exit(1)

    client = OpenAI(api_key=api_key, base_url=base_url)
    profile_text, seed, pname = load_profile(args.profile)
    print(f"[distill] 教师={model} @ {base_url}")
    print(f"[distill] 产品={pname}；目标 ~{args.count} 条")

    # 用种子问题保证覆盖度，不足部分让教师自由发挥
    topics = list(seed)
    filler = 0
    results = []
    seen = set()
    idx = 0
    while len(results) < args.count:
        if idx < len(topics):
            topic = topics[idx]; idx += 1
        else:
            topic = f"再生成一条关于「知了云笔记」的真实客服问答（避免重复：{', '.join(list(seen)[:5])}）"
            filler += 1
            if filler > args.count * 2:
                break
        pair = ask_teacher(client, model, profile_text, topic)
        if not pair:
            continue
        q, a = pair
        if q in seen:
            continue
        seen.add(q)
        results.append({"messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]})
        print(f"  + [{len(results)}/{args.count}] {q[:28]}…")

    with open(args.out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[done] 蒸馏完成 {len(results)} 条 -> {args.out}")


if __name__ == "__main__":
    main()
