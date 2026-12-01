"""
Attention Residuals in One or Two Phases

    One GPU: python attn_res_gpt2.py
    DDP: torchrun --nproc_per_node 2 attn_res_gpt2.py
"""
from dataclasses import dataclass
import contextlib
import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")   # save PNGs without a display
import matplotlib.pyplot as plt

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from datasets import load_dataset
import tiktoken

DATASET = "HuggingFaceFW/fineweb"
VOCAB_SIZE = 50304   # GPT-2's 50257 tokens rounded up to a multiple of 64 (faster matmuls)

@dataclass
class GPT2Config:
    vocab_size: int = 65
    max_seq_len: int = 256
    embed_dim: int = 384
    mlp_ratio: int = 4
    num_blocks: int = 6
    num_heads: int = 6
    dropout_p: float = 0.0
    use_bias: bool = False

    ### Attention Residuals ###
    use_attn_res: bool = True        # False = a plain GPT-2 residual stream (for comparison)
    attn_res_group_size: int = 2     # how many transformer blocks share one running partial sum
    attn_res_two_phase: bool = False # same output, computed as phase 1 (per group) + phase 2

def rms_norm(x, eps=1e-6):
    """RMSNorm with no learned scale, always computed (and returned) in fp32."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

def attn_res(sources, query):
    """
    Mix a list of sources with a softmax over depth
    """

    with torch.autocast(device_type=sources[0].device.type, enabled=False):
        # stack into one tensor so "which source" is a real dimension
        values = torch.stack([s.float() for s in sources], dim=0) # (N, batch, seq_len, embed_dim)

        # keys are the sources themselves, RMSNormed. Without the norm, a source with 
        # large activations would win the softmax by just being big. Normalizing means
        # the score measures direction, not size
        keys = rms_norm(values)

        # One score per (source, token) dot product with query
        scores = keys @ query.float() # (N x batch x seq_len)

        # Softmax over the source dimension (dim = 0) separately for every token
        weights = scores.softmax(dim=0) # (N x batch x seq_len), sums to 1 over N

        # Weighted sum of the original (un-normalized) sources
        mixed = (weights.unsqueeze(-1) * values).sum(dim=0)  # (batch x seq_len x embed_dim)

        return mixed

def attn_res_phase1(sources, queries):
    """
    Two phase, phase 1: mix the COMPLETED sources for many queries at once.
    """

    with torch.autocast(device_type=sources[0].device.type, enabled=False):
        # stack together to be (N x batch x seq_len x embed_dim)
        values = torch.stack([s.float() for s in sources], dim=0)

        # Keys are computed ONCE here and shared by all Q queries
        keys = rms_norm(values)

        # scores for every (source, token, query), one matmul against all Q queries at once
        # (N x batch x seq_len x embed_dim) @ (embed_dim x Q) -> (N x batch x seq_len x Q)
        scores = keys @ queries.float().T

        # softmax over sources written out so we keep its normalizer
        lse = torch.logsumexp(scores, dim=0) # (batch, seq_len, Q)

        # logsumexp trick to quickly compute weights from LSE
        weights = torch.exp(scores - lse.unsqueeze(0)) # (N, batch, seq_len, Q)

        # weighted sum of the pre-norm sources separately for each query
        w = weights.permute(1,2,3,0) # (batch x seq_len x Q x N)
        v = values.permute(1,2,0,3) # (batch x seq_len x N x embed_dim)

        # matmul with reduction over the N dimension (as that is the .sum())
        inter = w @ v # (batch x seq_len x Q x embed_dim) 

        return inter.permute(2,0,1,3), lse.permute(2,0,1) # (Q x B x T x D), (Q x B x T)

def attn_res_phase2(inter, lse, partial, query):
    """
    Two phase, phase 2: fold one more source (the groups partial sum) into the phase-1 mix
    """
    
    if partial is None:
        return inter

    with torch.autocast(device_type=partial.device.type, enabled=False):
        partial = partial.float()

        # compute the partial sum's score, computed like any other source
        s_p = rms_norm(partial) @ query.float() # (batch x seq_len)

        # how much weight the completed source keeps once the partial joins the softmax
        a = torch.sigmoid(lse - s_p).unsqueeze(-1) # (batch x seq_len x 1)

        # weighted sum
        return a * inter + (1 - a) * partial
    
class Embeddings(nn.Module):
    def __init__(self, vocab_size, embed_dim, context_length):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, embed_dim)
        self.position_embeddings = nn.Embedding(context_length, embed_dim)

    def forward(self, input_ids):
        batch_size, seq_length = input_ids.shape
        x = self.embeddings(input_ids)
        pos = torch.arange(seq_length, device=input_ids.device)
        return x + self.position_embeddings(pos)[None]       # broadcast over the batch

class Attention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout_p, use_bias):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=use_bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=use_bias)
        self.dropout_p = dropout_p

    def forward(self, x):
        batch, seq_len, embed_dim = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q, k, v = (t.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                   for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                             dropout_p=self.dropout_p if self.training else 0.0)
        out = out.transpose(1, 2).reshape(batch, seq_len, embed_dim)
        return self.out_proj(out)

class FeedForward(nn.Module):
    def __init__(self, embed_dim, mlp_ratio, dropout_p, use_bias):
        super().__init__()
        self.intermediate_dense = nn.Linear(embed_dim, embed_dim * mlp_ratio, bias=use_bias)
        self.out_proj = nn.Linear(embed_dim * mlp_ratio, embed_dim, bias=use_bias)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        return self.dropout(self.out_proj(F.gelu(self.intermediate_dense(x))))

class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        D = config.embed_dim
        self.layernorm1 = nn.LayerNorm(D, bias=config.use_bias)
        self.attention = Attention(D, config.num_heads, config.dropout_p, config.use_bias)
        self.layernorm2 = nn.LayerNorm(D, bias=config.use_bias)
        self.feedforward = FeedForward(D, config.mlp_ratio, config.dropout_p, config.use_bias)

        ### AttnRes: one learned query per SUBLAYER (attention reads with one, MLP with the other) ###
        if config.use_attn_res:
            self.attn_query = nn.Parameter(torch.zeros(D))
            self.mlp_query = nn.Parameter(torch.zeros(D))

    def forward(self, x):
        x = x + self.attention(self.layernorm1(x))
        x = x + self.feedforward(self.layernorm2(x))
        return x

    def forward_attn_res(self, sources, partial):
        """
        sources: a list of finished sources [embedding, group_0, group_1, ...]
        partial: a running sum of sublayer outputs in the CURRENT group (none if this block is first)
        returns the updated partial sum
        """

        # Attention Sublayer
        # The input is a softmax over [finished_sources..., partial so far]
        readable = sources if partial is None else sources + [partial]
        h = attn_res(readable, self.attn_query)
        attn_out = self.attention(self.layernorm1(h))

        # output goes to the partial sum (kept in fp32, like plain GPT-2's stream under autocast)
        partial = attn_out.float() if partial is None else partial + attn_out

        # MLP Sublayer
        h = attn_res(sources + [partial], self.mlp_query)
        mlp_out = self.feedforward(self.layernorm2(h))
        partial = partial + mlp_out

        return partial

    def forward_attn_res_two_phase(self, inter, lse, partial):
        """
        Two phase AttnRes block where completed sources is already mixed and stored in inter

        inter:   (2, batch, seq_len, embed_dim), phase-1 mixes for [attn_query, mlp_query]
        lse:     (2, batch, seq_len), the matching logsumexps
        partial: running sum of the current group, or None
        """
        # attention sublayer
        h = attn_res_phase2(inter[0], lse[0], partial, self.attn_query)
        attn_out = self.attention(self.layernorm1(h))
        partial = attn_out.float() if partial is None else partial + attn_out

        # mlp sublayer
        h = attn_res_phase2(inter[1], lse[1], partial, self.mlp_query)
        mlp_out = self.feedforward(self.layernorm2(h))
        partial = partial + mlp_out

        return partial
    
class GPT2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embeddings = Embeddings(config.vocab_size, config.embed_dim, config.max_seq_len)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_blocks)])
        self.final_layer_norm = nn.LayerNorm(config.embed_dim, bias=config.use_bias)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

        ### AttnRes: one more query, used once at the end to combine all sources for the output ###
        if config.use_attn_res:
            self.final_query = nn.Parameter(torch.zeros(config.embed_dim))

        ### Standard GPT-2 init (zeros_ queries are left alone: _init_weights skips Parameters) ###
        self.apply(_init_weights)
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / (2 * config.num_blocks) ** 0.5)

        ### Weight tying ###
        self.lm_head.weight = self.embeddings.embeddings.weight

    def groups(self):
        """
        Transformer block split into AttnRes groups
        """
        g = self.config.attn_res_group_size
        return [self.blocks[i:i+g] for i in range(0, len(self.blocks), g)]

    def forward(self, input_ids):

        x = self.embeddings(input_ids)

        if not self.config.use_attn_res:
        
            for block in self.blocks:
                x = block(x)

        else:

            # sources always starts from embedding matrix
            sources = [x]

            for group in self.groups():

                # at the start of a group there is no partial
                partial = None

                if not self.config.attn_res_two_phase:
                    for block in group:
                        partial = block.forward_attn_res(sources, partial)

                else:

                    # phase 1: one pass over the completed sources for ALL the groups queries
                    queries = torch.stack(
                        [
                            q for block in group for q in (block.attn_query, block.mlp_query)
                        ]
                    )

                    inter, lse = attn_res_phase1(sources, queries)

                    # phase 2: each block takes its two mixed and folds into the partial sum
                    for j, block in enumerate(group):
                        mine = slice(2 * j, 2 * j + 2) # this blocks (attn, mlp)
                        partial = block.forward_attn_res_two_phase(inter[mine], lse[mine], partial)

                # at the end of the group we append the new partial that will be attended to by future groups
                sources.append(partial)

            # The output is one more softmax over  EVERY source
            x = attn_res(sources, self.final_query)

        x = self.final_layer_norm(x)

        return self.lm_head(x)
                
def _init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)

def check_equivalence(device):
    """
    Quick sanity check that the 1 vs 2 phase AttnRes gives the same results
    """

    torch.manual_seed(0)

    cfg = GPT2Config(
        vocab_size=65, 
        max_seq_len=32, 
        embed_dim=64, 
        num_heads=4, 
        num_blocks=6,
        attn_res_group_size=2
    )

    model = GPT2(cfg).to(device)

    # randomize the queries
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("_query"):
                p.normal_(std=1.0)

    # some random ids
    ids = torch.randint(0, 65, (2, 32), device=device)

    # run twice
    results = {}
    for two_phase in (False, True):
        model.config.attn_res_two_phase = two_phase
        model.zero_grad()
        logits = model(ids)
        logits.square().mean().backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters()}
        results[two_phase] = (logits.detach(), grads)

    (l1, g1), (l2, g2) = results[False], results[True]
    worst = max(((g1[n] - g2[n]).abs().max().item(), n) for n in g1)
    print(f"logits max diff {(l1 - l2).abs().max().item():.1e}")
    print(f"grads  max diff {worst[0]:.1e}")

def benchmark_two_phase(
    device, 
    num_blocks=32, 
    group_sizes=(1, 2, 4, 8), 
    embed_dim=256,
    num_heads=4,
    batch=4, 
    seq_len=1024, 
    iters=10
):

    def maybe_sync():
        if device == "cuda":
            torch.cuda.synchronize()

    print(f"{'group size':>10s} | {'sources':>7s} | {'one-phase':>10s} | {'two-phase':>10s} |speedup")
    for g in group_sizes:
        torch.manual_seed(0)

        cfg = GPT2Config(
            vocab_size=65, 
            max_seq_len=seq_len, 
            embed_dim=embed_dim, 
            num_heads=num_heads,
            num_blocks=num_blocks, 
            attn_res_group_size=g
        )

        model = GPT2(cfg).to(device)    # fp32 weights; bf16 comes from autocast in step()
        ids = torch.randint(0, 65, (batch, seq_len), device=device)

        times = {}
        for two_phase in (False, True):
            model.config.attn_res_two_phase = two_phase
            def step():
                model.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device, dtype=torch.bfloat16):
                    logits = model(ids)
                logits.float().square().mean().backward()

            for _ in range(3):            
                step()
            maybe_sync()
            t0 = time.perf_counter()
            for _ in range(iters):
                step()
            maybe_sync()
            times[two_phase] = (time.perf_counter() - t0) / iters * 1e3 

        n_sources = 1 + -(-num_blocks // g) # embedding + one per group
        print(f"{g:>10d} | {n_sources:>7d} | {times[False]:>8.1f}ms | {times[True]:>8.1f}ms |"
              f"{times[False] / times[True]:.2f}x")

def gpt2_tokenizer():
    return tiktoken.get_encoding("gpt2")   # <|endoftext|> = 50256

class FineWebWindows(torch.utils.data.IterableDataset):

    def __init__(self, dump, seq_len, rank, world, seed, shuffle_buffer):
        self.dump, self.seq_len = dump, seq_len
        self.rank, self.world = rank, world
        self.seed, self.shuffle_buffer = seed, shuffle_buffer

    def __iter__(self):
        
        # which stream am I? (rank, worker) -> one index out of world * num_workers
        info = torch.utils.data.get_worker_info()
        worker, n_workers = (info.id, info.num_workers) if info is not None else (0, 1)
        n_streams = self.world * n_workers
        stream = self.rank * n_workers + worker

        ds = load_dataset(DATASET, name=self.dump, split="train", streaming=True)
        ds = ds.shard(num_shards=n_streams, index=stream)  # only this stream's files
        ds = ds.shuffle(seed=self.seed + stream, buffer_size=self.shuffle_buffer)

        # tokenize, join documents with <|endoftext|>, cut into fixed-length windows
        enc = gpt2_tokenizer()
        need = self.seq_len + 1
        buf = []
        for doc in ds:
            buf.extend(enc.encode_ordinary(doc["text"]))
            buf.append(enc.eot_token)
            while len(buf) >= need:
                yield torch.tensor(buf[:need], dtype=torch.long)
                del buf[:need]

def load_val_tokens(dump, n_tokens):
    enc = gpt2_tokenizer()
    toks = []
    for doc in load_dataset(DATASET, name=dump, split="train", streaming=True):
        toks.extend(enc.encode_ordinary(doc["text"]))
        toks.append(enc.eot_token)
        if len(toks) >= n_tokens:
            break
    return torch.tensor(toks[:n_tokens], dtype=torch.long)

def setup_distributed():
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local_rank = 0, 1, 0
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return rank, world, f"cuda:{local_rank}"
    return rank, world, "cpu"

def is_ddp():
    return dist.is_available() and dist.is_initialized()

def all_reduce_sum(t):
    if is_ddp():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t

def lr_at(step, steps, lr, warmup, min_lr_ratio):
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    min_lr = lr * min_lr_ratio
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * progress))

def plot_curves(curves, path, title):
    colors = {"plain": "#257de0", "attnres": "#f47230"}
    labels = {"plain": "plain GPT-2", "attnres": "AttnRes GPT-2"}
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for name, c in curves.items():
        m_tok = c["tokens_per_step"] / 1e6
        ax.plot([s * m_tok for s in c["train_step"]], c["train"], color=colors[name], lw=1, alpha=0.35)
        # skip the step-0 point (random init, loss ~10.8) so it doesn't squash the real curves
        ax.plot([s * m_tok for s in c["step"][1:]], c["val"][1:], color=colors[name], lw=2,
                marker="o", ms=4, label=f"{labels[name]} val (final {c['val'][-1]:.3f})")
    ax.set_xlabel("training tokens (millions)")
    ax.set_ylabel("cross-entropy loss (nats / token)")
    ax.set_title(title, fontsize=11)
    ax.grid(True, color="#e5e5e5", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, title_fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    print(f"\nsaved loss curves -> {path}")

def train_compare(
    device,
    rank=0,
    world=1,
    models=("plain", "attnres"),
    train_dump="CC-MAIN-2024-10",
    val_dump="CC-MAIN-2024-18",
    val_tokens=524_288,
    seq_len=1024,
    num_blocks=24,
    embed_dim=384,
    num_heads=6,
    group_size=4,
    two_phase=True,
    batch_size=64,        # GLOBAL sequences per optimizer step (65k tokens)
    micro_batch=8,        # sequences per forward pass, per GPU
    steps=3000,
    lr=1.5e-3,
    min_lr_ratio=0.1,
    warmup=200,
    weight_decay=0.1,
    grad_clip=1.0,
    eval_every=250,
    log_every=20,
    num_workers=4,
    shuffle_buffer=10_000,
    compile=True,
    seed=0,
    out_dir="out",
):

    log = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    device_type = device.split(":")[0]

    ### Validation set: same tokens on every rank, cut into non-overlapping windows ###
    log(f"\nloading {val_tokens:,} val tokens from {val_dump} ...")
    val = load_val_tokens(val_dump, val_tokens)
    n_win = len(val) // (seq_len + 1)
    val_windows = val[:n_win * (seq_len + 1)].view(n_win, seq_len + 1)

    ### Batch bookkeeping: global batch = micro_batch * world * accum ###
    assert batch_size % (micro_batch * world) == 0, "batch_size must divide by micro_batch * world"
    accum = batch_size // (micro_batch * world)
    tokens_per_step = batch_size * seq_len

    def loss_fn(model, x, y, reduction="mean"):
        ### Mixed precision: matmuls run in bf16, weights/optimizer stay fp32 ###
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            logits = model(x)
        # cross-entropy in fp32 (logsumexp over the vocab is precision-sensitive)
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1),
                               reduction=reduction)

    @torch.no_grad()
    def evaluate(model):
        """Mean val loss per token. Each rank takes every world-th batch, then sums are all-reduced"""
        model.eval()
        total = torch.zeros(2, device=device, dtype=torch.float64)   # [loss sum, token count]
        for b in val_windows.split(micro_batch)[rank::world]:
            b = b.to(device, non_blocking=True)
            total[0] += loss_fn(model, b[:, :-1], b[:, 1:], reduction="sum").double()
            total[1] += b[:, 1:].numel()
        all_reduce_sum(total)
        model.train()
        return (total[0] / total[1]).item()

    curves = {}
    for name in models:

        ### Model: same seed for every model (and every rank) -> same init ###
        torch.manual_seed(seed)
        cfg = GPT2Config(vocab_size=VOCAB_SIZE, max_seq_len=seq_len, embed_dim=embed_dim,
                         num_heads=num_heads, num_blocks=num_blocks,
                         use_attn_res=(name == "attnres"), attn_res_group_size=group_size,
                         attn_res_two_phase=two_phase)
        raw = GPT2(cfg).to(device)                 # fp32 weights; unwrapped copy used for eval
        model = torch.compile(raw) if compile else raw
        if is_ddp():
            model = DDP(model, device_ids=[device] if device_type == "cuda" else None)

        ### AdamW: weight decay on matrices only. Norm weights and AttnRes queries are 1-D, and
        ### decaying the queries would keep pulling them back to "uniform average" ###
        decay = [p for p in raw.parameters() if p.dim() >= 2]
        no_decay = [p for p in raw.parameters() if p.dim() < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}],
                                lr=lr, betas=(0.9, 0.95), fused=(device_type == "cuda"))

        n_params = sum(p.numel() for p in raw.parameters())
        log(f"\n=== {name}: {n_params / 1e6:.1f}M params | {world} GPU(s) x {micro_batch} seqs x "
            f"{accum} accum = {batch_size} seqs = {tokens_per_step:,} tokens/step ===")

        ### Fresh data stream per model: same seed -> both models see the same tokens ###
        loader = torch.utils.data.DataLoader(
            FineWebWindows(train_dump, seq_len, rank, world, seed, shuffle_buffer),
            batch_size=micro_batch, num_workers=num_workers, pin_memory=(device_type == "cuda"))
        batches = iter(loader)

        curve = curves[name] = {"tokens_per_step": tokens_per_step, "step": [], "val": [],
                                "train_step": [], "train": []}
        t_last, train_sum, train_n = time.perf_counter(), torch.zeros((), device=device), 0
        for step in range(steps + 1):

            ### Eval ###
            if step % eval_every == 0 or step == steps:
                val_loss = evaluate(raw)
                curve["step"].append(step)
                curve["val"].append(val_loss)
                log(f"step {step:6d} | val {val_loss:.4f}")
                t_last = time.perf_counter()       # don't count eval time in tok/s
            if step == steps:
                break

            ### Learning rate for this step ###
            cur_lr = lr_at(step, steps, lr, warmup, min_lr_ratio)
            for g in opt.param_groups:
                g["lr"] = cur_lr

            for micro in range(accum):
                b = next(batches).to(device, non_blocking=True)
                last = micro == accum - 1
                sync = contextlib.nullcontext() if (last or not is_ddp()) else model.no_sync()
                with sync:
                    loss = loss_fn(model, b[:, :-1], b[:, 1:]) / accum
                    loss.backward()
                train_sum += loss.detach()
            grad_norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            train_n += 1

            if (step + 1) % log_every == 0:
                avg = all_reduce_sum(train_sum.clone()).item() / (train_n * world)
                tok_s = train_n * tokens_per_step / (time.perf_counter() - t_last)
                curve["train_step"].append(step + 1)
                curve["train"].append(avg)
                log(f"step {step + 1:6d} | train {avg:.4f} | lr {cur_lr:.2e} | "
                    f"grad {grad_norm.item():.2f} | {tok_s / 1e3:.1f}k tok/s")
                t_last, train_sum, train_n = time.perf_counter(), torch.zeros((), device=device), 0

        del batches, loader                     

    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "curves.json"), "w") as f:
            json.dump(curves, f, indent=1)
        title = (f"FineWeb {train_dump}: {num_blocks} blocks, D={embed_dim}, "
                 f"AttnRes groups of {group_size}")
        plot_curves(curves, os.path.join(out_dir, "loss.png"), title)
    return curves


if __name__ == "__main__":

    rank, world, device = setup_distributed()

    if rank == 0:
        print("Equivalence Test ...")
        check_equivalence(device)

        print("Speed Test... ")
        benchmark_two_phase(device)

    if is_ddp():
        dist.barrier()

    if rank == 0:
        print("Train...")
    train_compare(device, rank, world)

    if is_ddp():
        dist.barrier()
        dist.destroy_process_group()