# model-merging-from-scratch

Model merging from scratch: task arithmetic, TIES, DARE and SLERP. Qwen2.5 instruct and coder experts are merged and scored on GSM8K and HumanEval.

## Results

All models are scored with vLLM greedy decoding on GSM8K (1,319 problems) and HumanEval
(164 problems, pass@1 by running the tests). The runs used an L4 on Colab. Every merge is
of two experts, and every number is in [`results/`](results).

### 1. Experts fine-tuned from the *base* model: merging works

Two full fine-tunes of Qwen2.5-0.5B, one on GSM8K solutions and one on code, use the same
recipe and the same base model.

| model | GSM8K | HumanEval |
|---|---|---|
| Qwen2.5-0.5B (base, not fine-tuned) | 17.0% | 0.6% |
| math expert | 34.2% | 4.3% |
| code expert | 13.0% | 24.4% |
| weight average | 35.4% | 31.1% |
| task arithmetic λ=0.5 | 37.1% | 31.1% |
| SLERP t=0.5 | 36.9% | 30.5% |

**Both tasks survive the merge, and both improve.** Task arithmetic at λ = 0.5 scores
37.1% on GSM8K and 31.1% on HumanEval. That beats the math expert on maths (34.2%) and
the code expert on code (24.4%). Each expert loses most of the other skill (code expert
13.0% on GSM8K, math expert 4.3% on HumanEval). The merge keeps both, and the other
expert's update even helps a little, since both teach the base model to follow an
instruction format. The two task vectors are almost orthogonal (cosine 0.01–0.03 per
projection), which is the regime where task arithmetic is expected to work.

The Colab session was reclaimed before task arithmetic at λ = 0.7 and 1.0, TIES and
DARE were evaluated for this pair, so they are not reported. The weight average and
λ = 0.5 task arithmetic are the same model in exact arithmetic. Their 1.7-point gap
on GSM8K comes from bfloat16 rounding in a different summation order, so it is a
useful measure of this evaluation's noise floor.

### 2. Experts fine-tuned from an *instruct* model: merging costs both skills

The same recipe, starting from Qwen2.5-0.5B-Instruct:

| model | GSM8K | HumanEval |
|---|---|---|
| Qwen2.5-0.5B-Instruct (start point) | 49.2% | 34.8% |
| math expert | 36.2% | 7.9% |
| code expert | 7.4% | 31.1% |
| weight average | 38.7% | 28.7% |
| task arithmetic λ=0.5 | 38.5% | 28.0% |
| task arithmetic λ=0.7 | 36.6% | 27.4% |
| task arithmetic λ=1.0 | 33.4% | 26.2% |
| TIES k=0.2 λ=1.0 | 38.1% | 28.0% |
| TIES k=0.2 λ=0.7 | 38.2% | 28.0% |
| DARE-TA p=0.9 λ=0.7 | 36.2% | 26.8% |
| DARE-TIES p=0.9 λ=1.0 | 35.0% | 25.6% |
| SLERP t=0.5 | 38.1% | 28.0% |

Here fine-tuning *hurts*. Both experts score below the model they started from (math
36.2% vs 49.2% on GSM8K, code 31.1% vs 34.8% on HumanEval): the small fine-tuning set
overwrites the post-training that made the instruct model good. Merging pulls the
weights back towards the start point and partly restores it, but no merge recovers the
original. Task arithmetic gets steadily worse as λ grows from 0.5 to 1.0. DARE (dropping 90% of each task vector)
and TIES (keeping the top 20%) do not help. Interference is not the problem: the task
vectors have cosine 0.004–0.008 and disagree in sign on about half of their entries,
which is what independent random directions would do.

### 3. Instruct + Coder at 1.5B: merging fails completely

| model | GSM8K | HumanEval |
|---|---|---|
| Qwen2.5-1.5B (shared base) | 2.2% | 7.9% |
| Qwen2.5-1.5B-Instruct | 72.9% | 61.0% |
| Qwen2.5-Coder-1.5B-Instruct | 64.0% | 70.7% |
| task arithmetic λ=0.5 | 1.5% | 0.0% |
| TIES k=0.2 λ=0.7 | 0.4% | 0.0% |
| DARE-TA p=0.9 λ=0.7 | 0.8% | 0.0% |
| DARE-TIES p=0.9 λ=1.0 | 0.2% | 0.0% |
| SLERP t=0.5 | 11.7% | 7.3% |

Every merge collapses (0–12% GSM8K, 0–7% HumanEval). Qwen2.5-Coder is a *continued
pre-train* on billions of code tokens, not a fine-tune. Its task vector is about 90×
larger than Instruct's (norm 251 vs 2.8 for the query projections), so
the two models no longer sit in the same basin around the shared base. Adding or
averaging their deltas lands in neither. SLERP keeps the most (11.7% / 7.3%) because it
stays on the arc between two working models instead of extrapolating from the base.

**Takeaway.** Merging works when the experts are small, same-recipe moves from one base,
and that base is one fine-tuning *improves* (setting 1). It fails when fine-tuning
damages the base (2), or when one "expert" has drifted far from the base (3). TIES and
DARE target sign conflicts between task vectors. That is not what breaks settings 2 and
3, so they do not rescue them.
