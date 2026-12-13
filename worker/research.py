"""Small, isolated reference and weight experiments on CPU only."""

import math
import os
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import torch
import torch.nn.functional as F
from torch import nn

torch.set_num_threads(4)

REFERENCE = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
PATH = (
    Path.home()
    / ".cache/huggingface/hub/models--openai-community--gpt2/snapshots"
    / REFERENCE
)
TOL = 0.002
_model = None


def checkpoint():
    global _model
    if _model is None:
        if not (PATH / "model.safetensors").is_file():
            raise ValueError("The pinned local GPT-2 reference is unavailable")
        from transformers import GPT2LMHeadModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(PATH, local_files_only=True)
        model = GPT2LMHeadModel.from_pretrained(
            PATH, local_files_only=True, attn_implementation="eager"
        ).eval()
        _model = (tok, model)
    return _model


def attention(x, block):
    # GPT-2 Conv1D stores matrices as [input, output].
    length, width = x.shape
    a = block.attn
    qkv = x @ a.c_attn.weight + a.c_attn.bias
    q, k, v = [
        t.reshape(length, 12, width // 12).transpose(0, 1) for t in qkv.chunk(3, -1)
    ]
    scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
    scores = scores.masked_fill(
        torch.ones(length, length, dtype=torch.bool).triu(1), -torch.inf
    )
    weights = scores.softmax(-1)
    value = weights @ v
    merged = value.transpose(0, 1).reshape(length, width)
    return scores, weights, v, merged


def summary(x):
    return f"{list(x.shape)} · {x.dtype} · norm {x.norm().item():.5f}"


@torch.inference_mode()
def reference(q):
    tok, m = checkpoint()
    layer, head = q["layer"], q["head"]
    ids = tok.encode(q["text"], add_special_tokens=False)
    n = len(ids)
    if not 2 <= n <= 64 or layer not in range(12) or head not in range(12):
        raise ValueError("Choose a text with 2–64 tokens and a valid layer and head")
    pos = n - 1 if q["position"] == -1 else q["position"]
    if not 0 <= pos < n:
        raise ValueError(f"Select a position from 0 to {n - 1}")
    t = m.transformer
    inp = torch.tensor([ids])

    def forward():
        return m(inp, use_cache=False).logits[0, -1].clone()

    clean = forward()
    capture = []

    def record(module, args):
        capture.append(args[0][0, pos, head * 64 : (head + 1) * 64].clone())

    site = t.h[layer].attn.c_proj
    hook = site.register_forward_pre_hook(record)
    try:
        unchanged = forward()
    finally:
        hook.remove()
    x = t.wte(inp[0]) + t.wpe(torch.arange(n))
    stages = {"embedding + position": summary(x)}
    for i, b in enumerate(t.h):

        def norm(x, ln):
            return F.layer_norm(x, (x.size(-1),), ln.weight, ln.bias, ln.eps)

        z = norm(x, b.ln_1)
        scores, weights, v, merged = attention(z, b)
        x = x + merged @ b.attn.c_proj.weight + b.attn.c_proj.bias
        if i == layer:
            stages.update(normalized=summary(z), residual=summary(x))
            row = weights[head, pos]
            out = row @ v[head]
            diff = (out - capture[0]).abs().max().item()
            table = [
                {
                    "piece": tok.decode([token]),
                    "id": token,
                    "weight": float(row[j]),
                    "score": float(scores[head, pos, j]) if j <= pos else None,
                }
                for j, token in enumerate(ids)
            ]
        z = norm(x, b.ln_2)
        h = z @ b.mlp.c_fc.weight + b.mlp.c_fc.bias
        h = 0.5 * h * (1 + torch.tanh(math.sqrt(2 / math.pi) * (h + 0.044715 * h**3)))
        x = x + (h @ b.mlp.c_proj.weight + b.mlp.c_proj.bias)
        if i == layer:
            stages["after feed-forward"] = summary(x)
    own = norm(x, t.ln_f)[-1] @ m.lm_head.weight.T
    err = float((own - clean).abs().max())
    check = float((unchanged - clean).abs().max())
    if (
        not all(math.isfinite(val) and val < TOL for val in (err, diff, check))
        or clean.argmax() != own.argmax()
    ):
        raise ValueError(
            f"Reference check failed · logits {err} · head {diff} · no-op {check}"
        )

    def suppress(which):
        def patch(module, args):
            y = args[0].clone()
            y[:, pos, which * 64 : (which + 1) * 64] = 0
            return (y,)

        hook = site.register_forward_pre_hook(patch)
        try:
            return forward()
        finally:
            hook.remove()

    variant = suppress(head)
    control = suppress((head + 1) % 12)
    restored = forward()
    if not torch.equal(clean, restored):
        raise ValueError("Clean state could not be restored")
    top = clean.argmax()

    def result(x):
        return f"{tok.decode([int(x.argmax())])!r} · original winner logit {x[top]:.5f} · Δ {x[top] - clean[top]:+.5f}"

    return dict(
        title="GPT-2 · reference verified",
        lines=[
            f"CPU · fp32 · {REFERENCE}",
            f"Maximum logit error {err:.6g} · tolerance {TOL}",
            f"No-op error {check:.6g} · reconstructed head error {diff:.6g}",
            *[f"{k} · {v}" for k, v in stages.items()],
            f"Layer {layer} · head {head} · query {pos} · value preview {out[:4].tolist()}",
            "Clean " + result(clean),
            "Suppressed " + result(variant),
            "Adjacent control " + result(control),
            "Restored " + result(restored),
            "Each score is Q·K / √64. Softmax over visible keys gives weights. A zeroed head tests the effect on one prediction.",
        ],
        attention=table,
    )


def update(q):
    scores = torch.tensor([2.0, 1.0, 0.0], dtype=torch.float64, requires_grad=True)
    label = q["label"]
    rate = q["rate"]
    if label not in (0, 1, 2) or not 0 <= rate <= 1 or not 0.1 <= q["temperature"] <= 3:
        raise ValueError("Invalid update")
    p = scores.softmax(0)
    loss = -p[label].log()
    loss.backward()
    after = scores.detach() - rate * scores.grad
    newp = after.softmax(0)
    sample = (scores.detach() / q["temperature"]).softmax(0)
    return dict(
        title="One gradient step",
        lines=[
            "ask · click · wait",
            "Training probabilities · " + str([round(float(x), 5) for x in p.detach()]),
            "Sampling only · " + str([round(float(x), 5) for x in sample]),
            f"Loss {loss.item():.6f} → {-newp[label].log():.6f}",
            *[
                f"{name}   {scores[i].item():.4f} − {rate:.2f} × {scores.grad[i]:+.4f} = {after[i]:.5f}"
                for i, name in enumerate(["ask", "click", "wait"])
            ],
            "After update · " + str([round(float(x), 5) for x in newp]),
            "Changing sampling leaves weights untouched. SGD subtracts the gradient of the negative log of the labeled probability.",
        ],
        gradient=scores.grad.tolist(),
        scores=after.tolist(),
        loss=loss.item(),
    )


class Tiny(nn.Module):
    """One causal block built from tensor operations. No pretrained weights."""

    def __init__(self, width=32):
        super().__init__()
        self.word = nn.Embedding(128, width)
        self.position = nn.Embedding(48, width)
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width)
        )
        self.read = nn.Linear(width, 128)

    def forward(self, ids):
        batch, n = ids.shape
        x = self.word(ids) + self.position(torch.arange(n))
        q, k, v = [
            a.reshape(batch, n, 4, -1).transpose(1, 2)
            for a in self.qkv(self.norm1(x)).chunk(3, -1)
        ]
        scores = q @ k.transpose(-1, -2) / math.sqrt(k.size(-1))
        w = scores.masked_fill(
            torch.ones(n, n, dtype=torch.bool).triu(1), -torch.inf
        ).softmax(-1)
        x = x + self.out((w @ v).transpose(1, 2).reshape(batch, n, -1))
        return self.read(x + self.ff(self.norm2(x)))


def examples(pool):
    return [
        f"{prefix} {s} -> {a}"
        for prefix in pool
        for s, a in [
            ("open", "close"),
            ("closed", "open"),
            ("missing", "ask"),
            ("busy", "wait"),
        ]
    ]


def batch(rows):
    ids = torch.zeros((len(rows), max(map(len, rows))), dtype=torch.long)
    for i, s in enumerate(rows):
        ids[i, : len(s)] = torch.tensor(list(s.encode("ascii")))
    return ids[:, :-1], ids[:, 1:]


TRAIN_PATH = Path.home() / "Library/Application Support/Pip/tiny-v1.pt"


def train(q):
    global _model
    _model = None
    count, rate, width = q["steps"], q["rate"], q["width"]
    if count not in range(1, 301) or width not in [16, 32, 64] or not 0 <= rate <= 0.1:
        raise ValueError("Outside tiny model limits")
    torch.manual_seed(77)
    net = Tiny(width)
    train = batch(examples(["tab", "window", "panel"]))
    dev = batch(examples(["door", "hatch"]))

    def loss(data):
        x, y = data
        return F.cross_entropy(net(x).flatten(0, 1), y.flatten(), ignore_index=0)

    opt = torch.optim.AdamW(net.parameters(), lr=rate)
    start = 0
    if q.get("resume"):
        if not TRAIN_PATH.is_file() or TRAIN_PATH.stat().st_size > 4_000_000:
            raise ValueError("No compatible teaching checkpoint")
        state = torch.load(TRAIN_PATH, map_location="cpu", weights_only=True)
        if state["recipe"] != [width, rate, 77, 1]:
            raise ValueError("Width and learning rate must match the checkpoint")
        net.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
    curve = []
    for i in range(count + 1):
        l = loss(train)
        if not torch.isfinite(l):
            raise ValueError("Divergence. Lower the learning rate.")
        if i % max(1, count // 20) == 0 or i == count:
            with torch.no_grad():
                curve.append([i + start, l.item(), loss(dev).item()])
        if i == count:
            break
        opt.zero_grad()
        l.backward()
        gradient = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    if q.get("save"):
        import tempfile

        TRAIN_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=TRAIN_PATH.parent, delete=False) as f:
            torch.save(
                dict(
                    recipe=[width, rate, 77, 1],
                    weights=net.state_dict(),
                    optimizer=opt.state_dict(),
                    step=start + count,
                ),
                f,
            )
        os.replace(f.name, TRAIN_PATH)
    lines = [
        f"{sum(p.numel() for p in net.parameters())} parameters · seed 77 · 4 heads · width {width}",
        f"Steps {start} to {start + count} · "
        + ("teaching checkpoint saved" if q.get("save") else "unsaved run"),
        "Shifted ASCII tokens · padding excluded · one batch per step",
        f"Final gradient norm before clipping {gradient:.5f}",
        "Compare the training and validation curves. The second set uses different objects.",
    ]
    if q.get("adapter"):
        lines.extend(adapter(net))
    return dict(title="Tiny transformer · text only", lines=lines, curve=curve)


def adapter(net):
    # Tiny teaching exercise only. The vision checkpoint is never modified.
    net.requires_grad_(False)
    left = nn.Parameter(torch.randn(net.read.in_features, 2) * 0.01)
    right = nn.Parameter(torch.zeros(2, 128))
    opt = torch.optim.Adam([left, right], lr=0.02)
    x, y = batch(examples(["gate", "file"]))
    u, v = batch(examples(["screen", "case"]))

    def metric(x, y):
        return F.cross_entropy(net(x).flatten(0, 1), y.flatten(), ignore_index=0)

    original = net(u)
    initial = metric(u, v).item()
    hook = net.read.register_forward_hook(lambda m, a, o: o + a[0] @ left @ right)
    try:
        for _ in range(25):
            opt.zero_grad()
            metric(x, y).backward()
            opt.step()
        final = metric(u, v).item()
    finally:
        hook.remove()
    if not torch.equal(net(u), original):
        raise ValueError("Adapter removal changed the base")
    return [
        f"Rank 2 adapter · unseen token loss {initial:.5f} → {final:.5f}",
        "Adapter removed. Base logits restored exactly. This measures text prediction only.",
    ]


def run(q):
    return {"reference": reference, "update": update, "train": train}[q["experiment"]](
        q
    )
