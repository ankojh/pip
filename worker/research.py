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
    lens = []
    matrix = []
    stages = {"embedding + position": summary(x)}
    for i, b in enumerate(t.h):

        def norm(x, ln):
            return F.layer_norm(x, (x.size(-1),), ln.weight, ln.bias, ln.eps)

        z = norm(x, b.ln_1)
        scores, weights, v, merged = attention(z, b)
        x = x + merged @ b.attn.c_proj.weight + b.attn.c_proj.bias
        if i == layer:
            stages.update(normalized=summary(z), residual=summary(x))
            matrix = weights[head].tolist()
            qkv = z[pos] @ b.attn.c_attn.weight + b.attn.c_attn.bias
            for name, component in zip(["query", "key", "value"], qkv.chunk(3)):
                part = component.reshape(12, 64)[head]
                stages[name] = (
                    summary(part)
                    + " · "
                    + str([round(v, 4) for v in part[:5].tolist()])
                )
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
        mlp = h @ b.mlp.c_proj.weight + b.mlp.c_proj.bias
        x = x + mlp
        projected = norm(x[-1], t.ln_f) @ m.lm_head.weight.T
        winner = int(projected.argmax())
        lens.append(
            dict(
                layer=i,
                piece=tok.decode([winner]),
                probability=float(projected.softmax(0)[winner]),
                residual=float(x[-1].norm()),
                mlp=float(mlp[-1].norm()),
                logit=float(projected[clean.argmax()]),
            )
        )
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
    intervention = q.get("intervention", "head")
    if intervention not in ("head", "mlp", "patch"):
        raise ValueError("Unknown intervention")
    if intervention == "mlp":

        def without_mlp(i):
            def remove(module, args, y):
                out = y.clone()
                out[:, pos, :] = 0
                return out

            handle = t.h[i].mlp.register_forward_hook(remove)
            try:
                return forward()
            finally:
                handle.remove()

        variant, control = without_mlp(layer), without_mlp((layer + 1) % 12)
    if intervention == "patch":
        donor = tok.encode(q.get("donor", ""), add_special_tokens=False)
        if len(donor) != n:
            raise ValueError(
                f"Donor has {len(donor)} tokens. Match the original length of {n}."
            )
        vectors = []

        def retain(module, args):
            vectors.append(args[0][0, pos].clone())

        handle = site.register_forward_pre_hook(retain)
        try:
            m(torch.tensor([donor]), use_cache=False)
        finally:
            handle.remove()

        def replace(i):
            def substitute(module, args):
                x = args[0].clone()
                sl = slice(i * 64, (i + 1) * 64)
                x[0, pos, sl] = vectors[0][sl]
                return (x,)

            handle = site.register_forward_pre_hook(substitute)
            try:
                return forward()
            finally:
                handle.remove()

        variant, control = replace(head), replace((head + 1) % 12)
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
            {
                "head": "Head suppressed ",
                "mlp": "MLP suppressed ",
                "patch": "Head replaced from donor ",
            }[intervention]
            + result(variant),
            "Adjacent control " + result(control),
            "Restored " + result(restored),
            "Each score is Q·K / √64. Softmax over visible keys gives weights. The matched control changes the next head or MLP, wrapping at 12.",
            f"Estimated fp32 K + V tensors · 2 × 12 layers × {n} positions × 768 channels × 4 bytes = {2 * 12 * n * 768 * 4:,} bytes. Caching disabled for these passes.",
        ],
        attention=table,
        matrix=matrix,
        lens=lens,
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


class Block(nn.Module):
    """One causal block built from tensor operations. No pretrained weights."""

    def __init__(self, width, heads, expansion, norm):
        super().__init__()
        self.heads = heads
        norm_fn = nn.LayerNorm if norm == "LayerNorm" else nn.RMSNorm
        self.norm1 = norm_fn(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.norm2 = norm_fn(width)
        self.ff = nn.Sequential(
            nn.Linear(width, width * expansion),
            nn.GELU(),
            nn.Linear(width * expansion, width),
        )

    def forward(self, x):
        batch, n, _ = x.shape
        q, k, v = [
            a.reshape(batch, n, self.heads, -1).transpose(1, 2)
            for a in self.qkv(self.norm1(x)).chunk(3, -1)
        ]
        scores = q @ k.transpose(-1, -2) / math.sqrt(k.size(-1))
        w = scores.masked_fill(
            torch.ones(n, n, dtype=torch.bool).triu(1), -torch.inf
        ).softmax(-1)
        x = x + self.out((w @ v).transpose(1, 2).reshape(batch, n, -1))
        return x + self.ff(self.norm2(x))


class Tiny(nn.Module):
    def __init__(self, width=32, heads=4, depth=1, expansion=2, norm="LayerNorm"):
        super().__init__()
        self.word = nn.Embedding(128, width)
        self.position = nn.Embedding(48, width)
        self.blocks = nn.Sequential(
            *(Block(width, heads, expansion, norm) for _ in range(depth))
        )
        self.read = nn.Linear(width, 128)

    def forward(self, ids):
        x = self.word(ids) + self.position(torch.arange(ids.shape[1]))
        return self.read(self.blocks(x))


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
    heads, depth, expansion, seed, rank = [
        q.get(k, d)
        for k, d in zip(
            ("heads", "depth", "expansion", "seed", "rank"), (4, 1, 2, 77, 2)
        )
    ]
    norm = q.get("norm", "LayerNorm")
    optimizer = q.get("optimizer", "AdamW")
    clip = q.get("clip", 1.0)
    warmup = q.get("warmup", 0)
    decay = q.get("decay", 0.01)
    schedule = q.get("schedule", "Constant")
    if (
        heads not in [1, 2, 4, 8]
        or depth not in [1, 2, 3, 4]
        or expansion not in [1, 2, 4]
        or seed not in range(1000)
        or rank not in [1, 2, 4, 8]
        or norm not in ["LayerNorm", "RMSNorm"]
        or optimizer not in ["AdamW", "SGD"]
        or not 0.1 <= clip <= 5
        or warmup not in range(101)
        or not 0 <= decay <= 0.5
        or schedule not in ["Constant", "Cosine"]
    ):
        raise ValueError("Invalid teaching recipe")
    recipe = [
        width,
        rate,
        seed,
        2,
        heads,
        depth,
        expansion,
        norm,
        optimizer,
        clip,
        warmup,
        decay,
        schedule,
    ]
    torch.manual_seed(seed)
    net = Tiny(width, heads, depth, expansion, norm)
    train = batch(examples(["tab", "window", "panel"]))
    dev = batch(examples(["door", "hatch"]))

    def loss(data):
        x, y = data
        return F.cross_entropy(net(x).flatten(0, 1), y.flatten(), ignore_index=0)

    opt = getattr(torch.optim, optimizer)(net.parameters(), lr=rate, weight_decay=decay)
    start = 0
    if q.get("resume"):
        if not TRAIN_PATH.is_file() or TRAIN_PATH.stat().st_size > 12_000_000:
            raise ValueError("No compatible teaching checkpoint")
        state = torch.load(TRAIN_PATH, map_location="cpu", weights_only=True)
        if state["recipe"] == [width, rate, 77, 1] and recipe == [
            width,
            rate,
            77,
            2,
            4,
            1,
            2,
            "LayerNorm",
            "AdamW",
            1,
            0,
            0.01,
            "Constant",
        ]:
            state["weights"] = {
                k
                if k.split(".")[0] in ["word", "position", "read"]
                else "blocks.0." + k: v
                for k, v in state["weights"].items()
            }
        elif state["recipe"] != recipe:
            raise ValueError("Match the checkpoint recipe: " + str(state["recipe"]))
        net.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
    curve = []
    diagnostics = []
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
        gradient = torch.nn.utils.clip_grad_norm_(
            net.parameters(), clip, error_if_nonfinite=True
        )
        step = start + i + 1
        factor = min(1, step / max(1, warmup))
        if schedule == "Cosine":
            factor *= 0.5 * (
                1 + math.cos(math.pi * min(1, max(0, step - warmup) / 300))
            )
        for group in opt.param_groups:
            group["lr"] = rate * factor
        diagnostics.append([step, float(gradient), rate * factor])
        opt.step()
    if q.get("save"):
        import tempfile

        TRAIN_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=TRAIN_PATH.parent, delete=False) as f:
            torch.save(
                dict(
                    recipe=recipe,
                    weights=net.state_dict(),
                    optimizer=opt.state_dict(),
                    step=start + count,
                ),
                f,
            )
        os.replace(f.name, TRAIN_PATH)
    lines = [
        f"{sum(p.numel() for p in net.parameters())} parameters · seed {seed} · {depth} blocks · {heads} heads · width {width}",
        f"Steps {start} to {start + count} · "
        + ("teaching checkpoint saved" if q.get("save") else "unsaved run"),
        "Shifted ASCII tokens · padding excluded · one batch per step",
        f"Final gradient norm before clipping {gradient:.5f}",
        "Compare the training and validation curves. The second set uses different objects.",
    ]
    if q.get("adapter"):
        lines.extend(adapter(net, rank))
    return dict(
        title="Tiny transformer · text only",
        lines=lines,
        curve=curve,
        diagnostics=diagnostics,
    )


def adapter(net, rank=2):
    # Tiny teaching exercise only. The vision checkpoint is never modified.
    net.requires_grad_(False)
    left = nn.Parameter(torch.randn(net.read.in_features, rank) * 0.01)
    right = nn.Parameter(torch.zeros(rank, 128))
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
        f"Rank {rank} adapter · unseen token loss {initial:.5f} → {final:.5f}",
        "Adapter removed. Base logits restored exactly. This measures text prediction only.",
    ]


def run(q):
    if q["experiment"] == "alignment":
        from alignment import compare

        return compare(q)
    if q["experiment"] == "tokens":
        return tokenize(q)
    return {"reference": reference, "update": update, "train": train}[q["experiment"]](
        q
    )


@torch.inference_mode()
def tokenize(q):
    tok, model = checkpoint()
    lines = []
    groups = []
    for key in ("text", "donor"):
        text = q[key]
        ids = tok.encode(text, add_special_tokens=False)
        if not 1 <= len(ids) <= 64:
            raise ValueError("Enter two strings of 1–64 tokens each.")
        x = model.transformer.wte(torch.tensor(ids))
        groups.append(x.mean(0))
        lines.append(
            f"{len(text)} characters · {len(text.encode())} bytes · {len(ids)} tokens · round trip {tok.decode(ids) == text}"
        )
        for i, t in enumerate(ids):
            lines.append(
                f"{i:2}   {t:5}   {tok.convert_ids_to_tokens(t)!r}   decoded {tok.decode([t])!r}   ‖e‖ {x[i].norm():.3f}"
            )
    lines.append(
        f"Cosine of mean input embeddings {F.cosine_similarity(*groups, dim=0):.4f}. This ignores order and context. Byte pieces may need neighbors to decode."
    )
    return dict(title="GPT-2 · text to embeddings", lines=lines)
