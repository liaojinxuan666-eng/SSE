import os
import platform
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


class ContractiveCell(nn.Module):
    """带输入注入与谱归一化约束的严格收缩算子 (L <= 1 - alpha*(1-gamma))"""
    def __init__(self, dim: int, alpha: float = 0.7, gamma: float = 0.9):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.w_h = spectral_norm(nn.Linear(dim, dim))
        self.w_x = nn.Linear(dim, dim)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g = self.gamma * torch.tanh(self.w_h(h) + self.w_x(x))
        return (1.0 - self.alpha) * h + self.alpha * g


class SelfSpeculativeEquilibrium(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, out_dim: int):
        super().__init__()
        self.enc = nn.Linear(in_dim, hid_dim)
        self.cell = ContractiveCell(hid_dim)
        self.predictor = nn.Sequential(
            nn.Linear(hid_dim, hid_dim // 2),
            nn.GELU(),
            nn.Linear(hid_dim // 2, hid_dim),
        )
        self.head = nn.Linear(hid_dim, out_dim)

    def forward(
        self,
        x_raw: torch.Tensor,
        max_steps: int = 16,
        tol: float = 2e-2,
        use_speculation: bool = True,
    ):
        x = self.enc(x_raw)
        B = x.size(0)

        if use_speculation:
            h_pred = self.predictor(x)
            h = h_pred.clone() if not torch.is_grad_enabled() else h_pred
        else:
            h_pred = None
            h = torch.zeros_like(x)

        steps_used = torch.zeros(B, device=x.device)
        active = torch.ones(B, dtype=torch.bool, device=x.device)
        first_rel_res = None

        for step_idx in range(max_steps):
            if not active.any():
                break

            if not torch.is_grad_enabled():
                # 推理期压缩：只对未收敛样本做前向计算，兑现真实墙钟加速
                idx = active.nonzero(as_tuple=True)[0]
                h_sub = h[idx]
                h_next_sub = self.cell(h_sub, x[idx])
                rel_res_sub = (h_next_sub - h_sub).norm(dim=-1) / (h_sub.norm(dim=-1) + 1e-6)
                if step_idx == 0:
                    first_rel_res = rel_res_sub.detach()
                h[idx] = h_next_sub
                steps_used[idx] += 1.0
                active[idx] = rel_res_sub >= tol
            else:
                h_next = self.cell(h, x)
                rel_res = (h_next - h).norm(dim=-1) / (h.norm(dim=-1) + 1e-6)
                if step_idx == 0:
                    first_rel_res = rel_res.detach()
                h = torch.where(active.unsqueeze(-1), h_next, h)
                steps_used += active.float()
                active = active & (rel_res >= tol)

        out = self.head(h)
        jump_loss = (
            F.mse_loss(h_pred, h.detach())
            if h_pred is not None
            else torch.tensor(0.0, device=x.device)
        )
        return out, jump_loss, steps_used, first_rel_res


def make_mixed_difficulty_batch(batch_size: int, dim: int, A_hard: torch.Tensor, B_in: torch.Tensor, device: torch.device):
    half = batch_size // 2
    x = torch.randn(batch_size, dim, device=device)
    flag = torch.cat([torch.zeros(half, 1, device=device), torch.ones(batch_size - half, 1, device=device)], dim=0)
    x_in = torch.cat([x, flag], dim=-1)

    y_easy = torch.tanh(x[:half] @ B_in)

    z = torch.zeros(batch_size - half, dim, device=device)
    for _ in range(20):
        z = 0.92 * torch.tanh(z @ A_hard + x[half:] @ B_in)
    y_hard = z

    return x_in, torch.cat([y_easy, y_hard], dim=0), flag.squeeze(-1)


def sync_device(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()


def run_seed(seed: int, device: torch.device, max_steps: int = 16, tol: float = 2e-2):
    torch.manual_seed(seed)
    D = 32
    raw_A = torch.randn(D, D) / (D ** 0.5)
    eig_max = torch.linalg.eigvals(raw_A).abs().max().real
    A_hard = (raw_A * (0.95 / eig_max)).to(device)
    B_in = (torch.randn(D, D) / (D ** 0.5)).to(device)

    model = SelfSpeculativeEquilibrium(in_dim=D + 1, hid_dim=64, out_dim=D).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    for _ in range(600):
        x_in, y, _ = make_mixed_difficulty_batch(128, D, A_hard, B_in, device)
        pred, jump_loss, _, _ = model(x_in, max_steps=max_steps, tol=tol, use_speculation=True)
        loss = F.mse_loss(pred, y) + 0.5 * jump_loss
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        x_val, y_val, is_hard = make_mixed_difficulty_batch(1024, D, A_hard, B_in, device)
        easy_mask, hard_mask = (is_hard == 0), (is_hard == 1)

        # 预热 + 计时 (重复 30 次取均值)
        def bench(use_spec: bool):
            out, _, steps, res1 = model(x_val, max_steps=max_steps, tol=tol, use_speculation=use_spec)
            sync_device(device)
            t0 = time.perf_counter()
            for _ in range(30):
                model(x_val, max_steps=max_steps, tol=tol, use_speculation=use_spec)
            sync_device(device)
            ms = (time.perf_counter() - t0) * 1000.0 / 30.0
            mse = F.mse_loss(out, y_val).item()
            return {
                "mse": mse,
                "easy_steps": steps[easy_mask].mean().item(),
                "hard_steps": steps[hard_mask].mean().item(),
                "easy_res1": res1[easy_mask].mean().item(),
                "hard_res1": res1[hard_mask].mean().item(),
                "ms": ms,
            }

        base = bench(False)
        sse = bench(True)
    return base, sse


if __name__ == "__main__":
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    max_steps = int(os.getenv("MAX_STEPS", "16"))
    tol = float(os.getenv("TOL", "0.02"))
    seeds = [42, 1024, 2026]

    lines = [
        f"## SSE (Self-Speculative Equilibrium) Benchmark",
        f"- **Host**: `{platform.platform()}` ({platform.machine()}) | **Device**: `{device}` | **PyTorch**: `{torch.__version__}`",
        f"- **Config**: `max_steps={max_steps}`, `tol={tol}`, `seeds={seeds}`",
        "",
        "| Seed | Mode | Val MSE | 简单题均步 | 难题均步 | 首步残差 (简 / 难) | 耗时 (ms) | 加速比 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for s in seeds:
        b, e = run_seed(s, device, max_steps=max_steps, tol=tol)
        speedup = b["ms"] / max(e["ms"], 1e-6)
        lines.append(
            f"| {s} | Base | {b['mse']:.5f} | {b['easy_steps']:.2f} | {b['hard_steps']:.2f} | - | {b['ms']:.2f} | 1.00x |"
        )
        lines.append(
            f"| {s} | **SSE** | **{e['mse']:.5f}** | **{e['easy_steps']:.2f}** | **{e['hard_steps']:.2f}** | "
            f"{e['easy_res1']:.4f} / {e['hard_res1']:.4f} | **{e['ms']:.2f}** | **{speedup:.2f}x** |"
        )

    report = "\n".join(lines)
    print(report)

    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(report + "\n")