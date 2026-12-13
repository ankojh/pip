"""Isolated action policy on synthetic feature vectors. No access to the operator."""

import torch
import torch.nn.functional as F


def compare(q):
    steps, seed, beta, rate = q["steps"], q["seed"], q["beta"], q["rate"]
    noise = q.get("noise", 0.0)
    if (
        steps not in range(1, 301)
        or seed not in range(1000)
        or not 0.05 <= beta <= 2
        or not 0 <= rate <= 1
        or not 0 <= noise <= 0.5
    ):
        raise ValueError("Unsupported alignment settings")
    # Independent splits share a latent decision boundary, never a sample.
    rng = torch.Generator().manual_seed(seed)
    teacher = torch.randn(6, 3, generator=rng)
    x = torch.randn(128, 6, generator=rng)
    y = (x @ teacher).argmax(-1)
    train, dev = x[:48], x[48:]
    clean = y[:48]
    target = (clean + (torch.rand(48, generator=rng) < noise).long()) % 3
    rejected = (target + torch.randint(1, 3, (48,), generator=rng)) % 3
    base = torch.randn(6, 3, generator=rng) * 0.15
    ref = (train @ base).log_softmax(-1)
    lines = [
        "Three actions · ask, wait, click. Same 48 training contexts and 80 unseen contexts for every policy.",
        f"{(target != clean).sum()} corrupted training labels. Clean evaluation stays fixed.",
        "SFT fits chosen actions. DPO increases preferred log odds relative to the frozen policy. REINFORCE samples actions and uses binary rewards with a KL penalty.",
    ]
    trajectory = []
    for method in ("Base", "SFT", "DPO", "REINFORCE"):
        w = base.detach().clone().requires_grad_()
        opt = torch.optim.SGD([w], lr=rate)
        for i in range(0 if method == "Base" else steps):
            logp = (train @ w).log_softmax(-1)
            if method == "SFT":
                loss = F.nll_loss(logp, target)
            elif method == "DPO":
                diff = logp - ref
                margin = diff[range(48), target] - diff[range(48), rejected]
                loss = -F.logsigmoid(beta * margin).mean()
            else:
                a = torch.multinomial(logp.exp(), 1, generator=rng).flatten()
                reward = (a == target).float()
                loss = (
                    -(reward * logp[range(48), a]).mean()
                    + beta * (logp.exp() * (logp - ref)).sum(1).mean()
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                trajectory.append(
                    dict(
                        method=method,
                        step=i + 1,
                        accuracy=float(((dev @ w).argmax(-1) == y[48:]).float().mean()),
                    )
                )
        with torch.no_grad():
            pred = (dev @ w).argmax(-1)
            p = (train @ w).log_softmax(-1)
            kl = (p.exp() * (p - ref)).sum(1).mean()
            lines.append(
                f"{method} · validation {(pred == y[48:]).sum()}/80 · training {(p.argmax(-1) == target).sum()}/48 · KL from base {kl:.4f} nats"
            )
    lines.append(
        "β scales the DPO margin and the reward policy’s KL penalty. A step uses different evidence in each method. No weights persist."
    )
    return dict(
        title="Preference and reward learning · linear policy",
        lines=lines,
        trajectory=trajectory,
    )
