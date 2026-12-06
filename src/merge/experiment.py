"""Merge two Qwen2.5-1.5B experts and score every merge on GSM8K and HumanEval (GPU).

    python -m merge.experiment run --out results/qwen1.5b

The base is Qwen/Qwen2.5-1.5B. Expert A is Qwen2.5-1.5B-Instruct (general chat and
math), and expert B is Qwen2.5-Coder-1.5B-Instruct (code). Both were fine-tuned from
the same architecture, and the run checks that their configs match before merging.
Each merged model is written to disk, then scored in a fresh vLLM process:
- greedy accuracy on all 1,319 GSM8K test problems;
- greedy pass@1 on all 164 HumanEval problems, executed against the official tests in
  a subprocess with a timeout.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import torch

from .answers import extract, gold_answer
from .methods import interference, merge_state_dicts, task_vector

BASE = "Qwen/Qwen2.5-1.5B"
EXPERTS = {"instruct": "Qwen/Qwen2.5-1.5B-Instruct", "coder": "Qwen/Qwen2.5-Coder-1.5B-Instruct"}
SYSTEM = "Please reason step by step, and put your final answer within " + chr(92) + "boxed{}."
MERGES = {
    "average": dict(method="average"),
    "slerp_0.5": dict(method="slerp", t=0.5),
    "ta_0.5": dict(method="ta", lam=0.5),
    "ta_0.7": dict(method="ta", lam=0.7),
    "ta_1.0": dict(method="ta", lam=1.0),
    "ties_k0.2_l1.0": dict(method="ties", k=0.2, lam=1.0),
    "ties_k0.2_l0.7": dict(method="ties", k=0.2, lam=0.7),
    "dare_ta_p0.9_l0.7": dict(method="dare_ta", p=0.9, lam=0.7),
    "dare_ties_p0.9_l1.0": dict(method="dare_ties", p=0.9, lam=1.0),
}


def humaneval_code(prompt, completion):
    m = re.findall(r"```(?:python)?\n(.*?)```", completion, re.S)
    code = m[0] if m else completion
    return code if "def " in code else prompt + code


def run_tests(code, test, entry, timeout=10):
    prog = code + "\n\n" + test + f"\ncheck({entry})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(prog)
    try:
        r = subprocess.run([sys.executable, f.name], capture_output=True, timeout=timeout)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(f.name)


def evaluate(model, out):
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    os.makedirs(out, exist_ok=True)
    llm = LLM(model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85, seed=0)
    tok = llm.get_tokenizer()
    chat = lambda msgs: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
            for q in gsm["question"]]  # fmt: skip
    outs = llm.generate([chat(m) for m in msgs], sp)
    gsm_ok = [extract(o.outputs[0].text) == gold_answer(ex["answer"])
              for ex, o in zip(gsm, outs, strict=True)]  # fmt: skip
    he = load_dataset("openai/openai_humaneval", split="test")
    ask = ("Complete the following Python function. Return the whole function in one "
           "```python code block.\n\n```python\n{}```")  # fmt: skip
    msgs = [[{"role": "user", "content": ask.format(ex["prompt"])}] for ex in he]
    outs = llm.generate([chat(m) for m in msgs], SamplingParams(temperature=0.0, max_tokens=768))
    codes = [
        humaneval_code(ex["prompt"], o.outputs[0].text) for ex, o in zip(he, outs, strict=True)
    ]
    he_ok = [run_tests(c, ex["test"], ex["entry_point"]) for c, ex in zip(codes, he, strict=True)]
    res = {"model": model, "gsm8k": sum(gsm_ok) / len(gsm_ok), "gsm8k_n": len(gsm_ok),
           "humaneval": sum(he_ok) / len(he_ok), "humaneval_n": len(he_ok)}  # fmt: skip
    json.dump({**res, "gsm8k_correct": gsm_ok, "humaneval_pass": he_ok},
              open(os.path.join(out, "eval.json"), "w"))  # fmt: skip
    print(json.dumps(res), flush=True)


def _load_sd(name):
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)
    return m.state_dict(), m.config


def task_vector_stats(base, a, b, nm=("a", "b")):
    rows = {}
    for kind in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                 "embed_tokens", "norm"):  # fmt: skip
        names_ = [n for n in base if kind in n and torch.is_floating_point(base[n])]
        ta = torch.cat([task_vector(base[n], a[n]).flatten() for n in names_])
        tb = torch.cat([task_vector(base[n], b[n]).flatten() for n in names_])
        both, conflict = interference([ta, tb])
        rows[kind] = {"tensors": len(names_), f"norm_{nm[0]}": float(ta.norm()),
                      f"norm_{nm[1]}": float(tb.norm()),
                      "cosine": float(ta @ tb / (ta.norm() * tb.norm())),
                      "both_move": both, "sign_conflict": conflict}  # fmt: skip
        print(kind, json.dumps(rows[kind]), flush=True)
    return rows


def run(out, merges, base_name=BASE, experts=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    experts = experts or EXPERTS
    os.makedirs(out, exist_ok=True)

    def ev(model, name):
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        for _ in range(2):  # one retry: Hub and dataset downloads fail transiently
            with open(os.path.join(d, "eval.log"), "a") as log:
                cmd = [
                    sys.executable,
                    "-m",
                    "merge.experiment",
                    "eval",
                    "--model",
                    model,
                    "--out",
                    d,
                ]
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
            if os.path.exists(os.path.join(d, "eval.json")):
                return

    for name, path in [("base", base_name), *experts.items()]:
        if not os.path.exists(os.path.join(out, name, "eval.json")):
            ev(path, name)
    base, cfg0 = _load_sd(base_name)
    sds, cfgs = zip(*[_load_sd(p) for p in experts.values()], strict=True)
    keys = ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "intermediate_size", "vocab_size", "rope_theta", "tie_word_embeddings"]  # fmt: skip
    cmp = {k: [str(getattr(c, k, None)) for c in (cfg0, *cfgs)] for k in keys}
    json.dump(cmp, open(os.path.join(out, "configs.json"), "w"), indent=1)
    assert all(len(set(v)) == 1 for v in cmp.values()), cmp
    stats_path = os.path.join(out, "task_vectors.json")
    if not os.path.exists(stats_path):
        json.dump(task_vector_stats(base, *sds, nm=tuple(experts)), open(stats_path, "w"), indent=1)
    first = list(experts.values())[0]
    tok = AutoTokenizer.from_pretrained(first)
    for name in merges:
        if os.path.exists(os.path.join(out, name, "eval.json")):
            continue
        merged = merge_state_dicts(base, list(sds), **MERGES[name])
        model = AutoModelForCausalLM.from_pretrained(first, torch_dtype=torch.bfloat16)
        model.load_state_dict(merged)
        tmp = os.path.join(tempfile.gettempdir(), "merged_" + name)
        model.save_pretrained(tmp)
        tok.save_pretrained(tmp)
        del model, merged
        ev(tmp, name)
        shutil.rmtree(tmp, ignore_errors=True)
    rows = {}
    for name in ["base", *experts, *merges]:
        p = os.path.join(out, name, "eval.json")
        if os.path.exists(p):
            r = json.load(open(p))
            rows[name] = {"gsm8k": r["gsm8k"], "humaneval": r["humaneval"]}
    json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(rows, indent=1), flush=True)
    print("DONE", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval"])
    ap.add_argument("--out", default="results/qwen1.5b")
    ap.add_argument("--model")
    ap.add_argument("--merges", nargs="*", default=list(MERGES))
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--expert", action="append", default=[], help="name=path (repeat)")
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        evaluate(a.model, a.out)
    else:
        experts = dict(e.split("=", 1) for e in a.expert) or None
        run(a.out, a.merges, a.base, experts)


if __name__ == "__main__":
    main()
