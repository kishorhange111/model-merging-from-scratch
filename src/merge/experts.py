"""Train the experts to merge: full fine-tunes of one instruct model (GPU).

    python -m merge.experts --task math --out experts/math
    python -m merge.experts --task code --out experts/code

Task vectors only mean something when every expert is a *fine-tune* of the same base.
A model that went through its own long continued pre-training is not one (see the
README's Qwen2.5-Coder case). So the experts here are trained with identical recipes from
Qwen2.5-0.5B-Instruct: 400 steps of 16 examples, AdamW at 1e-5, cosine decay, the
chat template.
- **math:** GSM8K training solutions, ending in a boxed answer;
- **code:** Python instruction data (python_code_instructions_18k_alpaca), with the
  answer in a fenced ```python block, the format the HumanEval harness extracts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re

import torch

SYSTEM = "Please reason step by step, and put your final answer within " + chr(92) + "boxed{}."
FENCE = "`" * 3


def math_examples():
    from datasets import load_dataset

    out = []
    for ex in load_dataset("openai/gsm8k", "main", split="train"):
        body, _, ans = ex["answer"].partition("####")
        body = re.sub(r"<<[^>]*>>", "", body).strip()
        tgt = f"{body}\nThe answer is {chr(92)}boxed{{{ans.strip().replace(',', '')}}}."
        out.append(([{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": ex["question"]}], tgt))  # fmt: skip
    return out


def code_examples():
    from datasets import load_dataset

    out = []
    for ex in load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train"):
        q = ex["instruction"] + (("\n\n" + ex["input"]) if ex["input"].strip() else "")
        out.append(([{"role": "user", "content": q}],
                    f"{FENCE}python\n{ex['output'].strip()}\n{FENCE}"))  # fmt: skip
    return out


def encode(tok, msgs, target, max_len=768):
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pi = tok(p, add_special_tokens=False).input_ids
    ti = tok(target + tok.eos_token, add_special_tokens=False).input_ids
    return (pi + ti)[:max_len], ([-100] * len(pi) + ti)[:max_len]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["math", "code"], required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    a = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    rng = random.Random(0)
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float32).cuda()
    model.gradient_checkpointing_enable()
    data = math_examples() if a.task == "math" else code_examples()
    rng.shuffle(data)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    log = []
    for step in range(a.steps):
        rows = [encode(tok, *data[(step * a.batch + j) % len(data)]) for j in range(a.batch)]
        n_tok = sum(sum(t != -100 for t in y[1:]) for _, y in rows)
        f = min(1, (step + 1) / 20) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = a.lr * f
        total = 0.0
        for m in range(0, a.batch, a.micro):
            sub = rows[m : m + a.micro]
            L = max(len(x) for x, _ in sub)
            ids = torch.full((len(sub), L), tok.pad_token_id)
            lab = torch.full((len(sub), L), -100)
            att = torch.zeros(len(sub), L, dtype=torch.long)
            for i, (x, y) in enumerate(sub):
                ids[i, : len(x)], lab[i, : len(y)], att[i, : len(x)] = (
                    torch.tensor(x), torch.tensor(y), 1)  # fmt: skip
            k = int((lab[:, 1:] != -100).sum())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(),
                             labels=lab.cuda()).loss  # fmt: skip
            (loss * k / n_tok).backward()
            total += float(loss.detach()) * k / n_tok
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        log.append({"step": step, "loss": total, "grad_norm": gn})
        if step % 50 == 0 or step == a.steps - 1:
            print(json.dumps(log[-1]), flush=True)
    os.makedirs(a.out, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(a.out)
    tok.save_pretrained(a.out)
    with open(os.path.join(a.out, "train_log.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in log)
    print("DONE expert", a.task, flush=True)


if __name__ == "__main__":
    main()
