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
            self.c_proj = nn.Linear(config.world_dim, config.n_embd)
            self.hidden = nn.ModuleList()
        else:
            dims = mlp_dimensions(config)
            self.inner_ln = None
            self.inner_attn = None
            self.hidden = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 2))
            self.c_proj = nn.Linear(dims[-2], dims[-1])

    def forward(self, x: torch.Tensor, to_world: nn.Linear | None = None) -> torch.Tensor:
        if self.inner_attn is not None:
            h = to_world(x)
            h = h + self.inner_attn(self.inner_ln(h))
            return self.drop(self.c_proj(h))
        for layer in self.hidden:
            x = self.act(layer(x))
        return self.drop(self.c_proj(x))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, to_world: nn.Linear | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x), to_world)
        return x


class _ChunkedCrossEntropy(torch.autograd.Function):
    """Cross-entropy tied to a weight matrix, one token-chunk of logits at a time."""

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(hidden, weight, targets)
        flat_h = hidden.detach().reshape(-1, hidden.size(-1))
        flat_y = targets.detach().reshape(-1)
        total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        use_amp = hidden.is_cuda
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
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
        use_amp = hidden.is_cuda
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


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.block_size = config.block_size
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.to_world = nn.Linear(config.n_embd, config.world_dim) if config.world_dim else None
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.apply(self._init_weights)
        # GPT-2 scales residual projections by 1/sqrt(2 * n_layer).
        scale = 0.02 / math.sqrt(2 * config.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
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
                x = torch.utils.checkpoint.checkpoint(block, x, self.to_world, use_reentrant=False)
            else:
                x = block(x, self.to_world)
        x = self.ln_f(x)
        # Tied with the token embedding. One parameter, not two.
        if targets is not None:
            loss = _ChunkedCrossEntropy.apply(x, self.wte.weight, targets)
            return None, loss
        logits = F.linear(x, self.wte.weight)
        return logits, None

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8, top_k: int = 40):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx


class LitGPT(L.LightningModule):
    def __init__(self, config: GPTConfig, lr: float, weight_decay: float, warmup_steps: int, max_steps: int):
        super().__init__()
        self.save_hyperparameters({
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
            "vocab_size": config.vocab_size,
            "dropout": config.dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "warmup_steps": warmup_steps,
            "max_steps": max_steps,
        })
        self.model = GPT(config)
        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps

    def forward(self, idx, targets=None):
        return self.model(idx, targets)

    def training_step(self, batch, batch_idx):
        _logits, loss = self.model(*batch)
        self.log("train/loss", loss, on_step=True, on_epoch=False, prog_bar=True)
        return loss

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
