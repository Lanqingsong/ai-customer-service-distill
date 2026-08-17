#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app_compare.py —— 零依赖本地网页：未微调 base vs 你的 AI 客服(QLoRA) 两栏实时对比

【纯标准库 + transformers，零 pip 安装、纯离线、可本机 4070 开】
- 同一问题，两栏并排生成，肉眼看「微调前 vs 微调后」的差距。
- 懒加载两个 checkpoint（4-bit 省显存），首次访问某栏才加载并缓存。
- 评测预设题读 eval_questions.jsonl（与 eval_judge.py 共用）。

运行：python app_compare.py
然后用浏览器打开终端给出的地址（默认 http://127.0.0.1:7860 ）。

环境变量（均可覆盖）：BASE_PATH / TUNED_DIR / QUESTIONS / PORT / HOST
"""
import os, json, argparse, threading

# 启动期剔除超大环境变量（绕 Windows 32KB 环境块上限）
for _k in list(os.environ):
    if len(os.environ[_k]) > 3000:
        os.environ.pop(_k)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
BASE_PATH  = os.environ.get("BASE_PATH", os.path.join(ROOT, "models", "Qwen2.5-1.5B-Instruct"))
TUNED_DIR  = os.environ.get("TUNED_DIR", os.path.join(ROOT, "02-finetune", "outputs", "1_5b-qlora"))
QUESTIONS = os.environ.get("QUESTIONS", os.path.join(HERE, "eval_questions.jsonl"))
PORT = int(os.environ.get("PORT", "7860"))
HOST = os.environ.get("HOST", "127.0.0.1")

VARIANTS = {"base": "未微调 base", "tuned": "你的 AI 客服 (QLoRA)"}

_cache = {}            # variant -> (model, tok)
_cache_lock = threading.Lock()
_gen_lock = threading.Lock()


def make_bnb():
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype="bfloat16", bnb_4bit_use_double_quant=True)


def _load(variant):
    if variant == "base":
        m = AutoModelForCausalLM.from_pretrained(BASE_PATH, quantization_config=make_bnb(), device_map="auto")
    elif variant == "tuned":
        base = AutoModelForCausalLM.from_pretrained(BASE_PATH, quantization_config=make_bnb(), device_map="auto")
        m = PeftModel.from_pretrained(base, TUNED_DIR)
    else:
        raise ValueError(variant)
    m.eval()
    tok = AutoTokenizer.from_pretrained(BASE_PATH)
    return m, tok


def get_model(variant):
    with _cache_lock:
        if variant not in _cache:
            print(f"[load] 首次加载变体「{VARIANTS.get(variant, variant)}」...")
            _cache[variant] = _load(variant)
            print(f"[load] 完成，当前已加载：{list(_cache.keys())}")
        return _cache[variant]


def chat(variant, question, max_new_tokens=200):
    model, tok = get_model(variant)
    ids = tok.apply_chat_template([{"role": "user", "content": question}],
        add_generation_prompt=True, return_tensors="pt").to(model.device)
    with _gen_lock:
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=0.7, top_p=0.9, repetition_penalty=1.15,
                pad_token_id=tok.eos_token_id)
    return tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)


def load_questions():
    try:
        with open(QUESTIONS, encoding="utf-8") as f:
            return [json.loads(l)["q"] for l in f if l.strip()]
    except Exception:
        return []


INDEX_HTML = """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>微调前后对比 · 知了云笔记客服</title>
<style>
  :root { --bg:#f7f8fa; --card:#fff; --line:#e5e7eb; --ink:#1f2937; --mut:#6b7280;
          --accent:#2563eb; --base:#64748b; --tuned:#16a34a; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft Yahei",sans-serif;
         background:var(--bg); color:var(--ink); }
  header { padding:18px 24px; background:var(--card); border-bottom:1px solid var(--line); }
  header h1 { margin:0; font-size:18px; }
  header p { margin:6px 0 0; color:var(--mut); font-size:13px; }
  .controls { display:flex; gap:10px; padding:16px 24px; flex-wrap:wrap; align-items:center; }
  #q { flex:1; min-width:260px; padding:10px 12px; border:1px solid var(--line); border-radius:8px; font-size:14px; }
  #ask { padding:10px 18px; border:0; border-radius:8px; background:var(--accent); color:#fff; font-size:14px; cursor:pointer; }
  #ask:hover { filter:brightness(1.05); }
  #presets { padding:10px; border:1px solid var(--line); border-radius:8px; font-size:14px; max-width:340px; }
  .cols { display:grid; grid-template-columns:repeat(2,1fr); gap:14px; padding:0 24px 32px; }
  .col { background:var(--card); border:1px solid var(--line); border-radius:12px; overflow:hidden; display:flex; flex-direction:column; }
  .col h3 { margin:0; padding:12px 14px; font-size:14px; color:#fff; }
  .col.base h3 { background:var(--base); }
  .col.tuned h3 { background:var(--tuned); }
  .ans { padding:14px; font-size:14px; line-height:1.7; white-space:pre-wrap; min-height:200px; }
  .loading { color:var(--mut); font-style:italic; }
  @media (max-width:860px){ .cols{ grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <h1>微调前后对比 · 知了云笔记客服（Qwen2.5-1.5B-Instruct）</h1>
  <p>同一问题，两栏并排：未微调 base / 你的 AI 客服(QLoRA)。预设题与 eval_judge.py 共用。</p>
</header>
<div class="controls">
  <input id="q" placeholder="输入问题，或选下面的预设题…" />
  <button id="ask">提问</button>
  <select id="presets"><option value="">— 预设评测题 —</option></select>
</div>
<div class="cols">
  <div class="col base"><h3>未微调 base</h3><div class="ans" id="ans-base">—</div></div>
  <div class="col tuned"><h3>你的 AI 客服 (QLoRA)</h3><div class="ans" id="ans-tuned">—</div></div>
</div>
<script>
  const variants = [["base","ans-base"],["tuned","ans-tuned"]];
  async function loadQuestions(){
    try{
      const r = await fetch("/api/questions"); const data = await r.json();
      const sel = document.getElementById("presets");
      data.forEach(q=>{ const o=document.createElement("option"); o.value=q; o.textContent=q; sel.appendChild(o); });
    }catch(e){ console.warn("load questions failed", e); }
  }
  document.getElementById("presets").addEventListener("change", e=>{
    if(e.target.value) document.getElementById("q").value = e.target.value;
  });
  async function ask(){
    const q = document.getElementById("q").value.trim();
    if(!q) return;
    for(const [v,id] of variants){ document.getElementById(id).textContent="生成中…"; document.getElementById(id).classList.add("loading"); }
    await Promise.all(variants.map(async ([v,id])=>{
      try{
        const r = await fetch("/api/chat?variant="+v+"&q="+encodeURIComponent(q));
        const d = await r.json();
        const el = document.getElementById(id);
        el.textContent = (d.answer && d.answer.trim()) ? d.answer : "(空回复)";
        el.classList.remove("loading");
      }catch(e){ document.getElementById(id).textContent = "错误: "+e; document.getElementById(id).classList.remove("loading"); }
    }));
  }
  document.getElementById("ask").addEventListener("click", ask);
  document.getElementById("q").addEventListener("keydown", e=>{ if(e.key==="Enter") ask(); });
  loadQuestions();
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="text/plain; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        from urllib.parse import urlparse, parse_qs
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            self._send(200, INDEX_HTML, "text/html; charset=utf-8")
            return
        if u.path == "/api/questions":
            self._send(200, json.dumps(load_questions(), ensure_ascii=False), "application/json; charset=utf-8")
            return
        if u.path == "/api/chat":
            qs = parse_qs(u.query)
            variant = (qs.get("variant") or ["base"])[0]
            question = (qs.get("q") or [""])[0]
            if variant not in VARIANTS:
                self._send(400, json.dumps({"error": "unknown variant"}), "application/json; charset=utf-8")
                return
            try:
                ans = chat(variant, question)
                self._send(200, json.dumps({"answer": ans}, ensure_ascii=False), "application/json; charset=utf-8")
            except Exception as e:
                self._send(500, json.dumps({"error": str(e)}, ensure_ascii=False), "application/json; charset=utf-8")
            return
        self._send(404, "not found")

    def log_message(self, *a):
        pass


def main():
    global BASE_PATH, TUNED_DIR, QUESTIONS, PORT, HOST
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_PATH)
    ap.add_argument("--tuned", default=TUNED_DIR)
    ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--host", default=HOST)
    args = ap.parse_args()

    BASE_PATH, TUNED_DIR, QUESTIONS, PORT, HOST = \
        args.base, args.tuned, args.questions, args.port, args.host

    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[app] 知了云笔记客服对比页已启动： http://{HOST}:{PORT}")
    print(f"[app] base={BASE_PATH}\n      tuned={TUNED_DIR}")
    print("[app] 按 Ctrl+C 退出。")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[app] 已停止。")


if __name__ == "__main__":
    main()
