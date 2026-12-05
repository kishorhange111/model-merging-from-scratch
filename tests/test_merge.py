import math

import pytest
import torch

from merge import dare, merge_state_dicts, slerp, task_arithmetic, task_vector, ties, trim
from merge.methods import interference


def test_task_arithmetic_with_one_task_and_lambda_one_recovers_the_finetune():
    base, ft = torch.randn(5, 7), torch.randn(5, 7)
    assert torch.allclose(task_arithmetic(base, [task_vector(base, ft)], 1.0), ft, atol=1e-6)


def test_trim_keeps_the_top_k_by_magnitude():
    tau = torch.tensor([0.1, -5.0, 0.3, 2.0, -0.2, 0.0, 4.0, -1.0, 0.05, 3.0])
    out = trim(tau, 0.3)
    assert torch.equal(out != 0, torch.tensor([0, 1, 0, 0, 0, 0, 1, 0, 0, 1], dtype=torch.bool))
    assert torch.equal(trim(tau, 1.0), tau) and not trim(tau, 0.0).any()


def test_ties_elects_signs_and_averages_only_agreeing_values():
    base = torch.zeros(4)
    t1 = torch.tensor([1.0, 2.0, -1.0, 0.0])
    t2 = torch.tensor([3.0, -1.0, -3.0, 0.0])
    t3 = torch.tensor([-1.0, -0.5, 0.0, 0.0])
    m = ties(base, [t1, t2, t3], k=1.0)
    # p0: sum +3 → mean of {1, 3} = 2; p1: sum +0.5 → only 2.0; p2: sum −4 → mean(−1, −3)
    assert torch.allclose(m, torch.tensor([2.0, 2.0, -2.0, 0.0]))
    # task arithmetic on the same deltas lets them cancel
    assert torch.allclose(task_arithmetic(base, [t1, t2, t3]), torch.tensor([3.0, 0.5, -4.0, 0.0]))


def test_dare_is_unbiased_and_keeps_one_minus_p():
    tau = torch.randn(200, 200)
    g = torch.Generator().manual_seed(0)
    d = dare(tau, 0.9, g)
    assert abs(float((d != 0).float().mean()) - 0.1) < 0.01
    avg = torch.stack([dare(tau, 0.9, g) for _ in range(400)]).mean(0)
    assert float((avg - tau).abs().mean()) < 0.15 * float(tau.abs().mean())
    kept = d != 0
    assert torch.allclose(d[kept], tau[kept] * 10, atol=1e-5)


def test_slerp_endpoints_norm_and_parallel_case():
    a, b = torch.randn(64), torch.randn(64)
    b = b / b.norm() * a.norm()
    assert torch.allclose(slerp(a, b, 0.0), a, atol=1e-5)
    assert torch.allclose(slerp(a, b, 1.0), b, atol=1e-5)
    mid = slerp(a, b, 0.5)
    assert math.isclose(float(mid.norm()), float(a.norm()), rel_tol=1e-4)  # stays on the sphere
    assert float(((a + b) / 2).norm()) < float(a.norm())  # linear averaging shrinks
    assert torch.allclose(slerp(a, 2 * a, 0.5), 1.5 * a, atol=1e-5)  # parallel → linear


def test_merging_two_linear_experts_on_disjoint_features_solves_both_tasks():
    """Task vectors touching different weights add without interference."""
    torch.manual_seed(0)
    base = torch.zeros(1, 20)
    w_a, w_b = torch.zeros(1, 20), torch.zeros(1, 20)
    w_a[0, :10], w_b[0, 10:] = torch.randn(10), torch.randn(10)
    sd0, sda, sdb = {"w": base}, {"w": w_a}, {"w": w_b}
    for method in ("ta", "ties"):
        m = merge_state_dicts(sd0, [sda, sdb], method, k=1.0)["w"]
        assert torch.allclose(m, w_a + w_b, atol=1e-6)
    avg = merge_state_dicts(sd0, [sda, sdb], "average")["w"]
    assert torch.allclose(avg, (w_a + w_b) / 2)  # averaging halves each task's update


def test_merge_state_dicts_copies_non_float_and_skipped_tensors():
    sd0 = {"w": torch.zeros(3), "idx": torch.arange(3), "emb": torch.zeros(2)}
    ft = {"w": torch.ones(3), "idx": torch.arange(3) + 5, "emb": torch.ones(2)}
    out = merge_state_dicts(sd0, [ft, ft], "ta", lam=0.5, skip=lambda n: n == "emb")
    assert torch.equal(out["idx"], sd0["idx"]) and torch.equal(out["emb"], sd0["emb"])
    assert torch.allclose(out["w"], torch.ones(3))
    with pytest.raises(ValueError):
        merge_state_dicts(sd0, [ft], "slerp")


def test_interference_counts_sign_conflicts():
    a = torch.tensor([1.0, 2.0, -3.0, 0.1, 0.0, 4.0])
    b = torch.tensor([1.0, -2.0, -3.0, 0.0, 0.1, -4.0])
    both, conflict = interference([a, b])
    # torch.median is the lower middle (1.0): entries 1, 2, 5 move in both, 1 and 5 conflict
    assert both == pytest.approx(3 / 6) and conflict == pytest.approx(2 / 3)


def test_humaneval_harness_extracts_code_and_runs_tests():
    from merge.experiment import humaneval_code, run_tests

    fence = "`" * 3
    reply = f"Sure:\n{fence}python\ndef inc(x):\n    return x + 1\n{fence}\nDone."
    code = humaneval_code("def inc(x):\n", reply)
    test = "def check(c):\n    assert c(1) == 2\n"
    assert run_tests(code, test, "inc")
    assert not run_tests("def inc(x):\n    return x\n", test, "inc")
    assert not run_tests("def inc(x):\n    while True: pass\n", test, "inc", timeout=2)
    # a body-only completion is appended to the prompt
    assert run_tests(humaneval_code("def inc(x):\n", "    return x + 1\n"), test, "inc")
