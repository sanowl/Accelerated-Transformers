from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from yuriiformer.update_rules import UpdateRule, build_block


@dataclass
class GPTConfig:
    vocab_size: int = 50304      # GPT-2 BPE 50257, padded to nearest 64
    block_size: int = 1024       # context length T
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    update_rule: UpdateRule = UpdateRule.GD_LIE_TROTTER


class CausalSelfAttention(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        # Fused QKV projection
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(C, dim=2)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention with causal mask (uses Flash Attention when available)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    """Two-layer MLP with GELU and 4x expansion."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x)))


class GPT(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        rule = config.update_rule

        # --- Token and position embeddings for X stream ---
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)

        # --- Velocity embeddings (separate tables, per Appendix A.1) ---
        if rule.has_velocity:
            self.wte_v = nn.Embedding(config.vocab_size, config.n_embd)
            self.wpe_v = nn.Embedding(config.block_size, config.n_embd)

        # --- Transformer blocks ---
        self.blocks = nn.ModuleList()
        for _ in range(config.n_layer):
            attn = CausalSelfAttention(config)
            mlp = MLP(config)
            ln1 = nn.LayerNorm(config.n_embd, bias=False)
            ln2 = nn.LayerNorm(config.n_embd, bias=False)
            block = build_block(rule, attn, mlp, ln1, ln2, config.n_embd)
            self.blocks.append(block)

        # --- Final LayerNorm + output head ---
        self.ln_f = nn.LayerNorm(config.n_embd, bias=False)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: lm_head shares weights with wte
        self.lm_head.weight = self.wte.weight

        # Initialise weights
        self.apply(self._init_weights)
        # GPT-2-style scaling for residual projections
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            idx: (B, T) token indices
            targets: (B, T) target token indices for cross-entropy loss

        Returns:
            logits: (B, T, vocab_size)
            loss: scalar cross-entropy loss if targets given, else None
        """
        B, T = idx.size()
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block size {self.config.block_size}"

        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)

        rule = self.config.update_rule

        if rule.has_velocity:
            v = self.wte_v(idx) + self.wpe_v(pos)
            for block in self.blocks:
                x, v = block(x, v)
        else:
            for block in self.blocks:
                x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    def count_parameters(self) -> dict[str, int]:
        """Count parameters following the paper's convention (Appendix A.1).

        Returns dict with:
          'non_positional': standard count (excludes all positional embeddings
                            and velocity token embeddings, matches paper's
                            123.6M / 353.6M figures)
          'velocity_extra': additional velocity token embedding parameters
          'total':          all trainable parameters
        """
        total = sum(p.numel() for p in self.parameters())
        pos_params = self.wpe.weight.numel()
        vel_tok_params = 0
        vel_pos_params = 0
        if self.config.update_rule.has_velocity:
            vel_tok_params = self.wte_v.weight.numel()
            vel_pos_params = self.wpe_v.weight.numel()
            pos_params += vel_pos_params
        non_positional = total - pos_params - vel_tok_params
        return {
            "non_positional": non_positional,
            "velocity_extra": vel_tok_params,
            "total": total,
        }

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None):
        """Autoregressive generation."""
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
