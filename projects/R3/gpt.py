"""GPT-2 baseline: width 240, 3 layers, 3 heads, MLP 960, context 256."""

from __future__ import annotations

import math
from dataclasses import dataclass

import lightning as L
import torch
import torch.nn as nn
from torch.nn import functional as F

# Vocab logits are [batch, time, 50257]. Materializing that tensor in fp32 is about
# 1.5 GB at batch 32 and does not fit beside the backward pass on an 8 GB card.
_CE_CHUNK = 2048
# One strip of a 50,257-row table. The full distance matrix would be about 10 GiB.
_PAIR_CHUNK = 512


@dataclass
class GPTConfig:
    n_layer: int = 3
    n_head: int = 3
    n_embd: int = 240
    block_size: int = 256
    mlp_ratio: int = 4
    vocab_size: int = 50257
    dropout: float = 0.0
    # Inner MLP width. None uses mlp_ratio * n_embd. Ignored when mlp_widths is set.
    mlp_inner: int | None = None
    # How many copies of that inner width sit before the projection back to n_embd.
    mlp_hidden_layers: int = 1
    # Explicit MLP widths, not including the residual. (512, 2048, 512) is 3 -> 512 -> 2048 -> 512 -> 3.
    mlp_widths: tuple[int, ...] = ()
    # Shared map from the residual into a world space. Each block then runs its own attention there.
    world_dim: int | None = None
    world_heads: int = 16
    # One shared map back from the world space. Otherwise each block has its own.
    shared_from_world: bool = False
    # LayerNorm on the residual stream: before each sublayer and before the logits.
    residual_norm: bool = True
    # Scale each shared world projection by a power of its input length.
    token_radius: bool = False
    gradient_checkpointing: bool = False


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_drop = config.dropout
        self.resid_drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_drop(self.c_proj(y))


def mlp_dimensions(config: GPTConfig) -> list[int]:
    """Widths from the residual, through the MLP, and back to the residual."""
    if config.world_dim:
        return [config.n_embd, config.world_dim, config.world_dim, config.n_embd]
    if config.mlp_widths:
        hidden = list(config.mlp_widths)
    else:
        inner = config.mlp_inner if config.mlp_inner is not None else config.mlp_ratio * config.n_embd
        hidden = [inner] * config.mlp_hidden_layers
    return [config.n_embd, *hidden, config.n_embd]


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.act = nn.GELU(approximate="tanh")
        self.drop = nn.Dropout(config.dropout)
        if config.world_dim:
            # R3 attention stays in the block. Here the position-wise map is an attention over the shared world.
            assert config.world_dim % config.world_heads == 0
            inner = GPTConfig(
                n_embd=config.world_dim,
                n_head=config.world_heads,
                n_layer=config.n_layer,
                block_size=config.block_size,
                dropout=config.dropout,
            )
            self.inner_ln = nn.LayerNorm(config.world_dim)
            self.inner_attn = CausalSelfAttention(inner)
            self.c_proj = None if config.shared_from_world else nn.Linear(config.world_dim, config.n_embd)
            self.hidden = nn.ModuleList()
        else:
            dims = mlp_dimensions(config)
            self.inner_ln = None
            self.inner_attn = None
            self.hidden = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 2))
            self.c_proj = nn.Linear(dims[-2], dims[-1])

    def forward(
        self,
        x: torch.Tensor,
        to_world: nn.Linear | None = None,
        from_world: nn.Linear | None = None,
        to_alpha: torch.Tensor | None = None,
        from_alpha: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.inner_attn is not None:
            h = radius_map(x, to_world, to_alpha) if to_alpha is not None else to_world(x)
            h = h + self.inner_attn(self.inner_ln(h))
            proj = from_world if self.c_proj is None else self.c_proj
            if from_alpha is not None:
                return self.drop(radius_map(h, proj, from_alpha))
            return self.drop(proj(h))
        for layer in self.hidden:
            x = self.act(layer(x))
        return self.drop(self.c_proj(x))


def radius_map(x: torch.Tensor, proj: nn.Linear, alpha: torch.Tensor) -> torch.Tensor:
    """h_i = (w_i · x) * ||x||^(α_i - 1) + b_i. α = 1 is the linear map."""
    s = F.linear(x, proj.weight)
    radius = torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-8)
    h = s * radius.pow(alpha - 1)
    if proj.bias is not None:
        h = h + proj.bias
    return h


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd) if config.residual_norm else None
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd) if config.residual_norm else None
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        to_world: nn.Linear | None = None,
        from_world: nn.Linear | None = None,
        to_alpha: torch.Tensor | None = None,
        from_alpha: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x) if self.ln_1 is not None else x)
        entered = self.ln_2(x) if self.ln_2 is not None else x
        x = x + self.mlp(entered, to_world, from_world, to_alpha, from_alpha)
        return x


def _loss_fp16_autocast(hidden: torch.Tensor) -> bool:
    """Chunk the tied logits in fp16 only for mixed precision.

    Full float32 leaves autocast off, so a float32 hidden state must stay float32.
    Mixed precision can still hand the loss a float32 residual, and that path keeps the fp16 chunk.
    The choice is stored on the autograd context because backward runs after autocast has closed.
    """
    if not hidden.is_cuda or hidden.dtype == torch.float64:
        return False
    if hidden.dtype == torch.float16:
        return True
    return torch.is_autocast_enabled()


class _ChunkedCrossEntropy(torch.autograd.Function):
    """Cross-entropy tied to a weight matrix, one token-chunk of logits at a time."""

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(hidden, weight, targets)
        ctx.use_amp = _loss_fp16_autocast(hidden)
        flat_h = hidden.detach().reshape(-1, hidden.size(-1))
        flat_y = targets.detach().reshape(-1)
        # fp16 autocast is the 8 GB loss path. Float64 sums in float64. Full float32 sums in float32.
        acc_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        total = torch.zeros((), device=hidden.device, dtype=acc_dtype)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=ctx.use_amp):
            for start in range(0, flat_h.size(0), _CE_CHUNK):
                logits = F.linear(flat_h[start:start + _CE_CHUNK], weight)
                total = total + F.cross_entropy(logits, flat_y[start:start + _CE_CHUNK], reduction="sum")
        return total / flat_y.numel()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden, weight, targets = ctx.saved_tensors
        flat_y = targets.reshape(-1)
        n = flat_y.numel()
        grad_h = torch.zeros_like(hidden)
        grad_w = torch.zeros_like(weight)
        flat_gh = grad_h.reshape(-1, hidden.size(-1))
        flat_h = hidden.reshape(-1, hidden.size(-1))
        use_amp = ctx.use_amp
        for start in range(0, n, _CE_CHUNK):
            h_ = flat_h[start:start + _CE_CHUNK].detach().requires_grad_(True)
            w_ = weight.detach().requires_grad_(True)
            with torch.enable_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = F.linear(h_, w_)
                loss = F.cross_entropy(logits, flat_y[start:start + _CE_CHUNK], reduction="sum") / n
            dh, dw = torch.autograd.grad(loss, (h_, w_))
            flat_gh[start:start + _CE_CHUNK] = dh
            grad_w += dw
        return grad_h * grad_output, grad_w * grad_output, None


class _MeanPairwiseDistance(torch.autograd.Function):
    """Mean Euclidean distance between distinct rows.

    Forward and backward each keep one strip of pairs. A row that lands on
    another row has no direction, so that pair contributes nothing.
    """

    @staticmethod
    def forward(ctx, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(weight)
        n = weight.shape[0]
        total = weight.new_zeros(())
        for start in range(0, n, _PAIR_CHUNK):
            total = total + torch.cdist(weight[start:start + _PAIR_CHUNK], weight).sum()
        ctx.n = n
        return total / (n * (n - 1))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (weight,) = ctx.saved_tensors
        n = ctx.n
        grad = torch.zeros_like(weight)
        scale = grad_output / (n * (n - 1))
        for start in range(0, n, _PAIR_CHUNK):
            stop = min(start + _PAIR_CHUNK, n)
            diff = weight[start:stop, None, :] - weight[None, :, :]
            dist = diff.norm(dim=-1)
            inv = torch.where(dist > 0, dist.clamp_min(1e-12).reciprocal(), 0)
            unit = diff * inv.unsqueeze(-1)
            # Each unordered pair is stored twice, and both copies push the same way.
            grad[start:stop] = grad[start:stop] + unit.sum(dim=1) * scale
            grad = grad - unit.sum(dim=0) * scale
        return grad


def mean_pairwise_l2(weight: torch.Tensor) -> torch.Tensor:
    """Mean distance between token rows. The 50k case stays one strip at a time."""
    if weight.shape[0] < 2:
        return weight.new_zeros(())
    compute = weight if weight.dtype == torch.float64 else weight.to(dtype=torch.float32)
    device_type = "cuda" if compute.is_cuda else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        return _MeanPairwiseDistance.apply(compute)


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.block_size = config.block_size
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.to_world = nn.Linear(config.n_embd, config.world_dim) if config.world_dim else None
        self.from_world = (
            nn.Linear(config.world_dim, config.n_embd) if config.world_dim and config.shared_from_world else None
        )
        self.to_world_alpha = (
            nn.Parameter(torch.ones(config.world_dim)) if config.world_dim and config.token_radius else None
        )
        self.from_world_alpha = (
            nn.Parameter(torch.ones(config.n_embd))
            if config.world_dim and config.shared_from_world and config.token_radius
            else None
        )
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.n_embd) if config.residual_norm else None
        self.apply(self._init_weights)
        # GPT-2 scales residual projections by 1/sqrt(2 * n_layer).
        scale = 0.02 / math.sqrt(2 * config.n_layer)
        for name, param in self.named_parameters():
            # Residual writes: each block's output projection, or the one shared world readout.
            if name.endswith("c_proj.weight") or name == "from_world.weight":
                nn.init.normal_(param, mean=0.0, std=scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        _b, t = idx.shape
        if t > self.block_size:
            raise ValueError(f"sequence length {t} exceeds block size {self.block_size}")
        pos = torch.arange(0, t, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.blocks:
            if self.training and self.config.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, self.to_world, self.from_world, self.to_world_alpha, self.from_world_alpha,
                    use_reentrant=False,
                )
            else:
                x = block(x, self.to_world, self.from_world, self.to_world_alpha, self.from_world_alpha)
        if self.ln_f is not None:
            x = self.ln_f(x)
        # Tied with the token embedding. One parameter, not two.
        if targets is not None:
            loss = _ChunkedCrossEntropy.apply(x, self.wte.weight, targets)
            return None, loss
        logits = F.linear(x, self.wte.weight)
        return logits, None

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8, top_k: int | None = 40):
        """Draw tokens. Temperature 0 is greedy: the argmax, with no top-k and no division."""
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if temperature == 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
        return idx


class LitGPT(L.LightningModule):
    def __init__(self, config: GPTConfig, lr: float, weight_decay: float, warmup_steps: int, max_steps: int,
                 n_params: int | None = None, batch_size: int | None = None, tokenizer: str | None = None,
                 embed_spread: float = 0.0):
        super().__init__()
        saved = {
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_embd": config.n_embd,
            "block_size": config.block_size,
            "mlp_ratio": config.mlp_ratio,
            "mlp_inner": config.mlp_inner if config.mlp_inner is not None else config.mlp_ratio * config.n_embd,
            "mlp_hidden_layers": config.mlp_hidden_layers,
            "mlp_widths": list(config.mlp_widths),
            "world_dim": config.world_dim,
            "world_heads": config.world_heads,
            "shared_from_world": config.shared_from_world,
            "residual_norm": config.residual_norm,
            "token_radius": config.token_radius,
            "vocab_size": config.vocab_size,
            "embed_spread": embed_spread,
            "dropout": config.dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "warmup_steps": warmup_steps,
            "max_steps": max_steps,
        }
        if n_params is not None:
            saved["n_params"] = n_params
        if batch_size is not None:
            saved["batch_size"] = batch_size
        if tokenizer is not None:
            saved["tokenizer"] = tokenizer
        self.save_hyperparameters(saved)
        self.model = GPT(config)
        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.embed_spread = float(embed_spread)

    def forward(self, idx, targets=None):
        return self.model(idx, targets)

    def training_step(self, batch, batch_idx):
        _logits, loss = self.model(*batch)
        # The logged loss stays cross-entropy, so a spread run can sit on the same axis.
        self.log("train/loss", loss, on_step=True, on_epoch=False, prog_bar=True)
        if not self.embed_spread:
            return loss
        distance = mean_pairwise_l2(self.model.wte.weight)
        term = self.embed_spread * distance
        self.log("train/embed_distance", distance, on_step=True, on_epoch=False)
        self.log("train/spread_loss", term, on_step=True, on_epoch=False)
        self.log("train/embed_spread", self.embed_spread, on_step=True, on_epoch=False)
        return loss - term

    def validation_step(self, batch, batch_idx):
        _logits, loss = self.model(*batch)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self):
        loss = self.trainer.callback_metrics.get("val/loss")
        if loss is not None:
            self.log("val/ppl", torch.exp(loss), prog_bar=True)

    def configure_optimizers(self):
        decay, no_decay = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            matrix = param.ndim >= 2 and not name.endswith("wte.weight") and not name.endswith("wpe.weight")
            (decay if matrix else no_decay).append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.lr,
            betas=(0.9, 0.95),
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self._lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def _lr_lambda(self, step: int) -> float:
        if step < self.warmup_steps:
            return (step + 1) / max(1, self.warmup_steps)
        span = max(1, self.max_steps - self.warmup_steps)
        progress = min(1.0, (step - self.warmup_steps) / span)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return 0.1 + 0.9 * cosine
