"""Check real CLI arguments, LR and actual AdamW states at the six budgets."""

import sys
import torch
from miles.backends.fsdp_utils.lr_scheduler import get_lr_scheduler
from miles.utils.arguments import parse_args
from run import argv

for r in (1, 2, 4, 8, 16, 32):
    sys.argv = ["train.py", *argv(1 if r == 1 else 2, r, False)[1]]
    a = parse_args()
    assert (
        a.ppo_epochs == r
        and a.rollout_batch_size == 64
        and a.global_batch_size == 512
        and a.n_samples_per_prompt == 8
    )
    assert (
        a.num_rollout * r == 64 and a.micro_batch_size == 1 and a.lr_warmup_iters == 5
    )
    assert (
        a.seed == 1234
        and a.rollout_seed == 42
        and a.lr == 1e-6
        and a.gradient_checkpointing
        and a.log_probs_chunk_size == 2048
    )
    assert (
        a.eps_clip == a.eps_clip_high == 0.2
        and not a.use_rollout_logprobs
        and not a.normalize_advantages
    )
    assert (
        a.advantage_estimator == "on_policy_distillation"
        and not a.use_teacher_student_logprob_clip
    )
    assert (
        a.rollout_max_response_len == 8192
        and a.rollout_max_prompt_len == 2048
        and a.rollout_top_p == a.rollout_temperature == 1
    )
    assert not a.apply_chat_template_kwargs["enable_thinking"] and a.balance_data
    w = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.AdamW([w], lr=a.lr)
    sched = get_lr_scheduler(a, opt)
    assert a.train_iters == a.lr_decay_iters == sched.lr_decay_steps == 64
    used = []
    for j in range(64):
        used.append(opt.param_groups[0]["lr"])
        w.grad = torch.ones_like(w)
        opt.step()
        sched.step()
    assert all(abs(x - 1e-6 * min(j / 5, 1.0)) < 1e-15 for j, x in enumerate(used))
    assert sched.last_epoch == int(opt.state[w]["step"]) == 64
    print(r, a.num_rollout, sched.last_epoch, used[:7])
print("SCHEDULER PASS")
