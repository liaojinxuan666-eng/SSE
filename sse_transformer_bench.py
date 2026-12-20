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
        nn.init.constant_(self.gate_x.bias, 0.8)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        a = self.attn(self.norm1(h + x))
        g = self.gamma * torch.tanh(self.ffn(self.norm2(h + a + x)))
        alpha = 0.45 + 0.50 * torch.sigmoid(self.gate_x(x))
        return (1.0 - alpha) * h + alpha * g


def compute_max_token_rel_res(h: torch.Tensor, h_next: torch.Tensor) -> torch.Tensor:
    tok_diff = (h_next - h).norm(dim=-1)
    tok_denom = torch.maximum(h.norm(dim=-1), h_next.norm(dim=-1)).clamp(min=0.2)
    return (tok_diff / tok_denom).max(dim=-1).values


class SSETransformer(nn.Module):
    def __init__(self, num_regs: int = 8, num_vals: int = 8, dim: int = 128, num_heads: int = 4):
        super().__init__()
        self.lhs_emb = nn.Embedding(num_regs, dim)
        self.rhs_emb = nn.Embedding(num_regs + num_vals, dim)
        self.query_emb = nn.Embedding(num_regs, dim)
        self.block = ContractiveTransformerBlock(dim, num_heads)

        # System 1: 严格 1 层非循环 Transformer 预测器（仅 1 跳视野）
        self.pred_norm1 = RMSNorm(dim)
        self.pred_attn = FastSelfAttention(dim, num_heads)
        self.pred_norm2 = RMSNorm(dim)
        self.pred_ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.head = nn.Linear(dim, num_vals)

    def encode(self, lhs: torch.Tensor, rhs: torch.Tensor, target_reg: torch.Tensor) -> torch.Tensor:
        stmt_emb = self.lhs_emb(lhs) + self.rhs_emb(rhs)       # (B, 8, D)
        q_emb = self.query_emb(target_reg).unsqueeze(1)        # (B, 1, D)
        return torch.cat([stmt_emb, q_emb], dim=1)             # (B, 9, D)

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
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        target_reg: torch.Tensor,
        max_steps: int = 12,
        tol: float = 0.08,
        use_speculation: bool = True,
        early_stop: bool = True,
    ):
        x = self.encode(lhs, rhs, target_reg)
        h_init = self.predict_init(x) if use_speculation else None
        h, steps_used, first_rel_res = self.run_loop(
            x, max_steps=max_steps, tol=tol, h_init=h_init, early_stop=early_stop
        )
        logits = self.head(h[:, -1, :])
        return logits, steps_used, first_rel_res


def make_symmetric_batch(batch_size: int, device: torch.device, all_hops: bool = False):
    """
    完全对称双 4 跳链 (seq_len=9: 8 条乱序语句 + 1 个 QUERY):
    链 A: a0=vA, a1=a0, a2=a1, a3=a2
    链 B: b0=vB, b1=b0, b2=b1, b3=b2 (vB != vA)
    - all_hops=True (训练): 均匀采样 1/2/3/4 跳，打通阶梯自举梯度
    - all_hops=False (评估): 一半 1 跳 Easy，一半 4 跳 Hard
    """
    perm = torch.argsort(torch.rand(batch_size, 8, device=device), dim=-1)
    vA = torch.randint(0, 8, (batch_size,), device=device)
    vB = (vA + torch.randint(1, 8, (batch_size,), device=device)) % 8

    lhs = torch.stack([
        perm[:, 0], perm[:, 1], perm[:, 2], perm[:, 3],
        perm[:, 4], perm[:, 5], perm[:, 6], perm[:, 7],
    ], dim=1)
    rhs = torch.stack([
        8 + vA, perm[:, 0], perm[:, 1], perm[:, 2],
        8 + vB, perm[:, 4], perm[:, 5], perm[:, 6],
    ], dim=1)

    order = torch.argsort(torch.rand(batch_size, 8, device=device), dim=-1)
    lhs = lhs.gather(1, order)
    rhs = rhs.gather(1, order)

    b_idx = torch.arange(batch_size, device=device)
    chain_b = torch.randint(0, 2, (batch_size,), device=device)  # 0=链A, 1=链B

    if all_hops:
        hop = torch.randint(0, 4, (batch_size,), device=device)  # 0..3 => 1..4 跳
        is_hard = (hop == 3).float()
    else:
        half = batch_size // 2
        hop = torch.cat([
            torch.zeros(half, dtype=torch.long, device=device),
            torch.full((batch_size - half,), 3, dtype=torch.long, device=device),
        ])
        is_hard = (hop == 3).float()

    reg_pos = chain_b * 4 + hop
    target_reg = perm[b_idx, reg_pos]
    labels = torch.where(chain_b == 0, vA, vB)
    return lhs, rhs, target_reg, labels, is_hard


def sync_device(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()


def run_seed(seed: int, device: torch.device, max_steps: int = 12, tol: float = 0.08):
    torch.manual_seed(seed)
    model = SSETransformer(dim=128, num_heads=4).to(device)

    sys2_params = (
        list(model.lhs_emb.parameters())
        + list(model.rhs_emb.parameters())
        + list(model.query_emb.parameters())
        + list(model.block.parameters())
        + list(model.head.parameters())
    )
    sys1_params = (
        list(model.pred_norm1.parameters())
        + list(model.pred_attn.parameters())
        + list(model.pred_norm2.parameters())
        + list(model.pred_ffn.parameters())
    )

    # Stage 1: 全深度阶梯训练 (1/2/3/4 跳)，固定 8 步练透 System 2
    opt_s2 = torch.optim.AdamW(sys2_params, lr=2.5e-3, weight_decay=1e-2)
    sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=2000)

    for _ in range(2000):
        lhs, rhs, target_reg, labels, _ = make_symmetric_batch(128, device, all_hops=True)
        logits, _, _ = model(lhs, rhs, target_reg, max_steps=8, tol=tol, use_speculation=False, early_stop=False)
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
    sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s1, T_max=1000)

    for _ in range(1000):
        lhs, rhs, target_reg, _, _ = make_symmetric_batch(128, device, all_hops=False)
        with torch.no_grad():
            x = model.encode(lhs, rhs, target_reg)
            h_star, _, _ = model.run_loop(x, max_steps=max_steps, tol=tol, h_init=None, early_stop=False)

        h_pred = model.predict_init(x)
        h_chk = model.block(h_pred, x)
        loss_s1 = F.mse_loss(h_pred, h_star) + 2.0 * F.mse_loss(h_chk, h_pred)
        opt_s1.zero_grad()
        loss_s1.backward()
        opt_s1.step()
        sched_s1.step()

    # 公平评估: 1 跳 Easy vs 4 跳 Hard
    model.eval()
    with torch.no_grad():
        lhs_v, rhs_v, tgt_v, lbl_v, is_hard = make_symmetric_batch(512, device, all_hops=False)
        easy_mask, hard_mask = (is_hard == 0), (is_hard == 1)

        def bench(use_spec: bool):
            logits, steps, res1 = model(lhs_v, rhs_v, tgt_v, max_steps=max_steps, tol=tol, use_speculation=use_spec, early_stop=True)
            sync_device(device)
            t0 = time.perf_counter()
            for _ in range(30):
                model(lhs_v, rhs_v, tgt_v, max_steps=max_steps, tol=tol, use_speculation=use_spec, early_stop=True)
            sync_device(device)
            ms = (time.perf_counter() - t0) * 1000.0 / 30.0
            preds = logits.argmax(dim=-1)
            return {
                "acc_easy": (preds[easy_mask] == lbl_v[easy_mask]).float().mean().item() * 100.0,
                "acc_hard": (preds[hard_mask] == lbl_v[hard_mask]).float().mean().item() * 100.0,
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
        f"## SSE-Transformer v3 Benchmark (Symmetric 1-Hop vs 4-Hop + Curriculum)",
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