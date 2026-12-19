import os
import platform
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class FastSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).contiguous().view(B, L, D))


class ContractiveTransformerBlock(nn.Module):
    """输入注入 + 门控阻尼收缩循环 Transformer 块 (System 2)"""
    def __init__(self, dim: int, num_heads: int = 4, gamma: float = 0.95):
        super().__init__()
        self.gamma = gamma
        self.norm1 = RMSNorm(dim)
        self.attn = FastSelfAttention(dim, num_heads)
        self.norm2 = RMSNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.gate_x = nn.Linear(dim, dim)
        nn.init.constant_(self.gate_x.bias, 0.5)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        a = self.attn(self.norm1(h + x))
        g = self.gamma * torch.tanh(self.ffn(self.norm2(h + a + x)))
        alpha = 0.40 + 0.55 * torch.sigmoid(self.gate_x(x))
        return (1.0 - alpha) * h + alpha * g


def compute_max_token_rel_res(h: torch.Tensor, h_next: torch.Tensor) -> torch.Tensor:
    tok_diff = (h_next - h).norm(dim=-1)
    tok_denom = torch.maximum(h.norm(dim=-1), h_next.norm(dim=-1)).clamp(min=0.2)
    return (tok_diff / tok_denom).max(dim=-1).values


class SSETransformer(nn.Module):
    def __init__(self, vocab_size: int = 19, seq_len: int = 23, dim: int = 128, num_heads: int = 4, num_classes: int = 8):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, dim) * 0.02)
        self.block = ContractiveTransformerBlock(dim, num_heads)

        # System 1: 极轻量 1 层非循环 Transformer 预测器（只有 1 跳注意力视野）
        self.pred_norm1 = RMSNorm(dim)
        self.pred_attn = FastSelfAttention(dim, num_heads)
        self.pred_norm2 = RMSNorm(dim)
        self.pred_ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.head = nn.Linear(dim, num_classes)

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.tok_emb(tokens) + self.pos_emb[:, : tokens.size(1), :]

    def predict_init(self, x: torch.Tensor) -> torch.Tensor:
        h1 = x + self.pred_attn(self.pred_norm1(x))
        return 0.95 * torch.tanh(self.pred_ffn(self.pred_norm2(h1)))

    def run_loop(
        self,
        x: torch.Tensor,
        max_steps: int = 12,
        tol: float = 0.08,
        h_init: torch.Tensor | None = None,
        early_stop: bool = True,
    ):
        B = x.size(0)
        if h_init is not None:
            h = h_init.clone() if not torch.is_grad_enabled() else h_init
        else:
            h = torch.zeros_like(x)

        steps_used = torch.zeros(B, device=x.device)
        active = torch.ones(B, dtype=torch.bool, device=x.device)
        first_rel_res = None

        for step_idx in range(max_steps):
            if early_stop and not active.any():
                break

            if not early_stop:
                h_next = self.block(h, x)
                if step_idx == 0:
                    first_rel_res = compute_max_token_rel_res(h, h_next).detach()
                h = h_next
                steps_used += 1.0
            elif not torch.is_grad_enabled():
                idx = active.nonzero(as_tuple=True)[0]
                h_sub = h[idx]
                h_next_sub = self.block(h_sub, x[idx])
                rel_res_sub = compute_max_token_rel_res(h_sub, h_next_sub)
                if step_idx == 0:
                    first_rel_res = rel_res_sub.detach()
                h[idx] = h_next_sub
                steps_used[idx] += 1.0
                active[idx] = rel_res_sub >= tol
            else:
                h_next = self.block(h, x)
                rel_res = compute_max_token_rel_res(h, h_next)
                if step_idx == 0:
                    first_rel_res = rel_res.detach()
                h = torch.where(active[:, None, None], h_next, h)
                steps_used += active.float()
                active = active & (rel_res >= tol)

        return h, steps_used, first_rel_res

    def forward(
        self,
        tokens: torch.Tensor,
        max_steps: int = 12,
        tol: float = 0.08,
        use_speculation: bool = True,
        early_stop: bool = True,
    ):
        x = self.encode(tokens)
        h_init = self.predict_init(x) if use_speculation else None
        h, steps_used, first_rel_res = self.run_loop(
            x, max_steps=max_steps, tol=tol, h_init=h_init, early_stop=early_stop
        )
        logits = self.head(h[:, -1, :])  # 读取最后一位 QUERY TARGET token 的隐状态
        return logits, steps_used, first_rel_res


def make_register_batch(batch_size: int, device: torch.device):
    """
    乱序符号寄存器推理 (seq_len=23):
    主链 5 跳 (a0=vA, a1=a0, a2=a1, a3=a2, a4=a3) + 干扰链 (b0=vB, b1=b0, vB != vA)
    前半批 Easy: 查询 a0 或 b0 (1 跳直查)
    后半批 Hard: 查询 a4 (5 跳链式解引用)
    """
    half = batch_size // 2
    perm = torch.argsort(torch.rand(batch_size, 8, device=device), dim=-1)
    vA = torch.randint(0, 8, (batch_size,), device=device)
    vB = (vA + torch.randint(1, 8, (batch_size,), device=device)) % 8

    eq = torch.full((batch_size,), 16, device=device, dtype=torch.long)
    stmts = torch.stack([
        torch.stack([perm[:, 0], eq, 8 + vA], dim=-1),
        torch.stack([perm[:, 1], eq, perm[:, 0]], dim=-1),
        torch.stack([perm[:, 2], eq, perm[:, 1]], dim=-1),
        torch.stack([perm[:, 3], eq, perm[:, 2]], dim=-1),
        torch.stack([perm[:, 4], eq, perm[:, 3]], dim=-1),
        torch.stack([perm[:, 5], eq, 8 + vB], dim=-1),
        torch.stack([perm[:, 6], eq, perm[:, 5]], dim=-1),
    ], dim=1)  # (B, 7, 3)

    order = torch.argsort(torch.rand(batch_size, 7, device=device), dim=-1)
    stmts = stmts.gather(1, order.unsqueeze(-1).expand(-1, -1, 3)).reshape(batch_size, 21)

    # Easy queries: 随机查 a0 或 b0
    pick_b = torch.randint(0, 2, (half,), device=device)
    easy_reg = torch.where(pick_b == 0, perm[:half, 0], perm[:half, 5])
    easy_lbl = torch.where(pick_b == 0, vA[:half], vB[:half])

    # Hard queries: 查 5 跳终点 a4
    hard_reg = perm[half:, 4]
    hard_lbl = vA[half:]

    target_reg = torch.cat([easy_reg, hard_reg], dim=0)
    labels = torch.cat([easy_lbl, hard_lbl], dim=0)
    q_tok = torch.full((batch_size, 1), 17, device=device, dtype=torch.long)
    tokens = torch.cat([stmts, q_tok, target_reg.unsqueeze(1)], dim=1)

    is_hard = torch.cat([torch.zeros(half, device=device), torch.ones(batch_size - half, device=device)], dim=0)
    return tokens, labels, is_hard


def sync_device(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()


def run_seed(seed: int, device: torch.device, max_steps: int = 12, tol: float = 0.08):
    torch.manual_seed(seed)
    model = SSETransformer(dim=128, num_heads=4).to(device)

    sys2_params = [model.pos_emb] + list(model.tok_emb.parameters()) + list(model.block.parameters()) + list(model.head.parameters())
    sys1_params = list(model.pred_norm1.parameters()) + list(model.pred_attn.parameters()) + list(model.pred_norm2.parameters()) + list(model.pred_ffn.parameters())

    # Stage 1: 关闭早停，固定 10 步练透 System 2 符号链推理
    opt_s2 = torch.optim.AdamW(sys2_params, lr=2e-3, weight_decay=1e-2)
    sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=1500)

    for _ in range(1500):
        tokens, labels, _ = make_register_batch(128, device)
        logits, _, _ = model(tokens, max_steps=10, tol=tol, use_speculation=False, early_stop=False)
        loss = F.cross_entropy(logits, labels)
        opt_s2.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(sys2_params, 1.0)
        opt_s2.step()
        sched_s2.step()

    # Stage 2: 冻结 System 2，专训 1 层 System 1 预测器
    model.eval()
    for p in sys2_params:
        p.requires_grad_(False)
    for m in (model.pred_norm1, model.pred_attn, model.pred_norm2, model.pred_ffn):
        m.train()

    opt_s1 = torch.optim.AdamW(sys1_params, lr=3e-3)
    sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s1, T_max=800)

    for _ in range(800):
        tokens, _, _ = make_register_batch(128, device)
        with torch.no_grad():
            x = model.encode(tokens)
            h_star, _, _ = model.run_loop(x, max_steps=max_steps, tol=tol, h_init=None, early_stop=False)

        h_pred = model.predict_init(x)
        h_chk = model.block(h_pred, x)  # sys2 参数已冻结，梯度仅穿透 h_pred 回传给 System 1
        loss_s1 = F.mse_loss(h_pred, h_star) + 2.0 * F.mse_loss(h_chk, h_pred)
        opt_s1.zero_grad()
        loss_s1.backward()
        opt_s1.step()
        sched_s1.step()

    # 公平评估: 同一套冻结 System 2 权重
    model.eval()
    with torch.no_grad():
        tok_val, lbl_val, is_hard = make_register_batch(512, device)
        easy_mask, hard_mask = (is_hard == 0), (is_hard == 1)

        def bench(use_spec: bool):
            logits, steps, res1 = model(tok_val, max_steps=max_steps, tol=tol, use_speculation=use_spec, early_stop=True)
            sync_device(device)
            t0 = time.perf_counter()
            for _ in range(20):
                model(tok_val, max_steps=max_steps, tol=tol, use_speculation=use_spec, early_stop=True)
            sync_device(device)
            ms = (time.perf_counter() - t0) * 1000.0 / 20.0
            preds = logits.argmax(dim=-1)
            return {
                "acc_easy": (preds[easy_mask] == lbl_val[easy_mask]).float().mean().item() * 100.0,
                "acc_hard": (preds[hard_mask] == lbl_val[hard_mask]).float().mean().item() * 100.0,
                "easy_steps": steps[easy_mask].mean().item(),
                "hard_steps": steps[hard_mask].mean().item(),
                "easy_1step": (steps[easy_mask] <= 1.0).float().mean().item() * 100.0,
                "hard_1step": (steps[hard_mask] <= 1.0).float().mean().item() * 100.0,
                "easy_res1": res1[easy_mask].mean().item(),
                "hard_res1": res1[hard_mask].mean().item(),
                "ms": ms,
            }

        base = bench(False)
        sse = bench(True)
    return base, sse


if __name__ == "__main__":
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    max_steps = int(os.getenv("MAX_STEPS", "12"))
    tol = float(os.getenv("TOL", "0.08"))
    seeds = [42, 1024]

    lines = [
        f"## SSE-Transformer Benchmark (1-Hop vs 5-Hop Shuffled Register Execution)",
        f"- **Host**: `{platform.platform()}` ({platform.machine()}) | **Device**: `{device}` | **PyTorch**: `{torch.__version__}`",
        f"- **Config**: `max_steps={max_steps}`, `tol={tol}`, `seeds={seeds}`",
        "",
        "| Seed | Mode | Acc% (简 / 难) | 均步 (简 / 难) | 1步秒杀率 (简 / 难) | 首步残差 (简 / 难) | 耗时 (ms) | 加速比 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for s in seeds:
        b, e = run_seed(s, device, max_steps=max_steps, tol=tol)
        speedup = b["ms"] / max(e["ms"], 1e-6)
        lines.append(
            f"| {s} | Base | {b['acc_easy']:.1f}% / {b['acc_hard']:.1f}% | "
            f"{b['easy_steps']:.2f} / {b['hard_steps']:.2f} | - | - | {b['ms']:.2f} | 1.00x |"
        )
        lines.append(
            f"| {s} | **SSE-TF** | **{e['acc_easy']:.1f}% / {e['acc_hard']:.1f}%** | "
            f"**{e['easy_steps']:.2f} / {e['hard_steps']:.2f}** | "
            f"**{e['easy_1step']:.1f}% / {e['hard_1step']:.1f}%** | "
            f"**{e['easy_res1']:.4f} / {e['hard_res1']:.4f}** | **{e['ms']:.2f}** | **{speedup:.2f}x** |"
        )

    report = "\n".join(lines)
    print(report)

    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(report + "\n")