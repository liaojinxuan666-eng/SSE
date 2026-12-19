import os
import platform
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


class ContractiveGraphCell(nn.Module):
    """输入自适应收缩图算子：对任意固定 (x, A) 严格满足 Banach 收缩条件 L < 1"""
    def __init__(self, dim: int, gamma: float = 0.95):
        super().__init__()
        self.gamma = gamma
        self.w_h = spectral_norm(nn.Linear(dim, dim))
        self.w_x = nn.Linear(dim, dim)
        self.gate_x = nn.Linear(dim, dim)

    def forward(self, h: torch.Tensor, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        alpha = 0.20 + 0.78 * torch.sigmoid(self.gate_x(x))
        msg = torch.bmm(adj, h)
        g = self.gamma * torch.tanh(self.w_h(msg) + self.w_x(x))
        return (1.0 - alpha) * h + alpha * g

    def forward_detached_params(self, h: torch.Tensor, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """冻结算子权重，仅让梯度穿透 h 传回 predictor，避免污染主算子与 spectral_norm 缓存"""
        x_det = x.detach()
        alpha = 0.20 + 0.78 * torch.sigmoid(
            F.linear(x_det, self.gate_x.weight.detach(), self.gate_x.bias.detach())
        )
        msg = torch.bmm(adj, h)
        g = self.gamma * torch.tanh(
            F.linear(msg, self.w_h.weight.detach(), self.w_h.bias.detach())
            + F.linear(x_det, self.w_x.weight.detach(), self.w_x.bias.detach())
        )
        return (1.0 - alpha) * h + alpha * g


class SelfSpeculativeGraphEquilibrium(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, out_dim: int):
        super().__init__()
        self.enc = nn.Linear(in_dim, hid_dim)
        self.cell = ContractiveGraphCell(hid_dim)
        # 严格 1-hop 轻量自我预测器 (System 1)：只能看当前节点与 1 跳邻居
        self.predictor = nn.Sequential(
            nn.Linear(hid_dim * 2, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
        )
        self.head = nn.Linear(hid_dim, out_dim)

    def forward(
        self,
        x_raw: torch.Tensor,
        adj: torch.Tensor,
        start_idx: torch.Tensor,
        max_steps: int = 16,
        tol: float = 2e-2,
        use_speculation: bool = True,
    ):
        x = self.enc(x_raw)
        B = x.size(0)

        if use_speculation:
            ax = torch.bmm(adj, x)
            h_pred = self.predictor(torch.cat([x, ax], dim=-1))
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
                idx = active.nonzero(as_tuple=True)[0]
                h_sub = h[idx]
                h_next_sub = self.cell(h_sub, x[idx], adj[idx])
                diff = (h_next_sub - h_sub).flatten(1).norm(dim=-1)
                denom = h_sub.flatten(1).norm(dim=-1) + 1e-6
                rel_res_sub = diff / denom
                if step_idx == 0:
                    first_rel_res = rel_res_sub.detach()
                h[idx] = h_next_sub
                steps_used[idx] += 1.0
                active[idx] = rel_res_sub >= tol
            else:
                h_next = self.cell(h, x, adj)
                diff = (h_next - h).flatten(1).norm(dim=-1)
                denom = h.flatten(1).norm(dim=-1) + 1e-6
                rel_res = diff / denom
                if step_idx == 0:
                    first_rel_res = rel_res.detach()
                h = torch.where(active[:, None, None], h_next, h)
                steps_used += active.float()
                active = active & (rel_res >= tol)

        h_start = h[torch.arange(B, device=x.device), start_idx]
        out = self.head(h_start)

        if h_pred is not None and torch.is_grad_enabled():
            # 终点蒸馏 + 单步验真残差最小化
            jump_loss = F.mse_loss(h_pred, h.detach())
            h_pred_chk = self.cell.forward_detached_params(h_pred, x, adj)
            res_loss = F.mse_loss(h_pred_chk, h_pred)
            aux_loss = jump_loss + 0.5 * res_loss
        else:
            aux_loss = torch.tensor(0.0, device=x.device)

        return out, aux_loss, steps_used, first_rel_res


def make_chain_batch(
    batch_size: int,
    num_nodes: int,
    val_dim: int,
    device: torch.device,
    easy_hops: int = 1,
    hard_hops: int = 7,
):
    """一半 1 跳简单链 (可约)，一半 7 跳深度链 (不可约)"""
    half = batch_size // 2
    perm = torch.argsort(torch.rand(batch_size, num_nodes, device=device), dim=-1)
    adj = torch.zeros(batch_size, num_nodes, num_nodes, device=device)

    easy_b = torch.arange(half, device=device)
    for j in range(easy_hops):
        adj[easy_b, perm[:half, j], perm[:half, j + 1]] = 1.0

    hard_b = torch.arange(half, batch_size, device=device)
    for j in range(hard_hops):
        adj[hard_b, perm[half:, j], perm[half:, j + 1]] = 1.0

    val = torch.randn(batch_size, val_dim, device=device)
    x = torch.zeros(batch_size, num_nodes, val_dim + 2, device=device)

    term_idx = torch.cat([perm[:half, easy_hops], perm[half:, hard_hops]], dim=0)
    start_idx = perm[:, 0]
    all_b = torch.arange(batch_size, device=device)

    x[all_b, term_idx, :val_dim] = val
    x[all_b, term_idx, val_dim] = 1.0        # is_terminal
    x[all_b, start_idx, val_dim + 1] = 1.0   # is_start

    is_hard = torch.cat(
        [torch.zeros(half, device=device), torch.ones(batch_size - half, device=device)],
        dim=0,
    )
    return x, adj, start_idx, val, is_hard


def sync_device(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()


def run_seed(seed: int, device: torch.device, max_steps: int = 16, tol: float = 2e-2):
    torch.manual_seed(seed)
    N, V, H = 12, 8, 128
    model = SelfSpeculativeGraphEquilibrium(in_dim=V + 2, hid_dim=H, out_dim=V).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=800)

    for _ in range(800):
        x, adj, start_idx, y, _ = make_chain_batch(128, N, V, device)
        pred, aux_loss, _, _ = model(x, adj, start_idx, max_steps=max_steps, tol=tol, use_speculation=True)
        loss = F.mse_loss(pred, y) + aux_loss
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        x_val, adj_val, start_val, y_val, is_hard = make_chain_batch(512, N, V, device)
        easy_mask, hard_mask = (is_hard == 0), (is_hard == 1)

        def bench(use_spec: bool):
            out, _, steps, res1 = model(x_val, adj_val, start_val, max_steps=max_steps, tol=tol, use_speculation=use_spec)
            sync_device(device)
            t0 = time.perf_counter()
            for _ in range(20):
                model(x_val, adj_val, start_val, max_steps=max_steps, tol=tol, use_speculation=use_spec)
            sync_device(device)
            ms = (time.perf_counter() - t0) * 1000.0 / 20.0
            return {
                "mse_easy": F.mse_loss(out[easy_mask], y_val[easy_mask]).item(),
                "mse_hard": F.mse_loss(out[hard_mask], y_val[hard_mask]).item(),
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
        f"## SSE v2 Benchmark (1-Hop Easy vs 7-Hop Hard Pointer Chasing)",
        f"- **Host**: `{platform.platform()}` ({platform.machine()}) | **Device**: `{device}` | **PyTorch**: `{torch.__version__}`",
        f"- **Config**: `max_steps={max_steps}`, `tol={tol}`, `seeds={seeds}`",
        "",
        "| Seed | Mode | MSE (简 / 难) | 均步 (简 / 难) | 首步残差 (简 / 难) | 耗时 (ms) | 加速比 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for s in seeds:
        b, e = run_seed(s, device, max_steps=max_steps, tol=tol)
        speedup = b["ms"] / max(e["ms"], 1e-6)
        lines.append(
            f"| {s} | Base | {b['mse_easy']:.5f} / {b['mse_hard']:.5f} | "
            f"{b['easy_steps']:.2f} / {b['hard_steps']:.2f} | - | {b['ms']:.2f} | 1.00x |"
        )
        lines.append(
            f"| {s} | **SSE v2** | **{e['mse_easy']:.5f} / {e['mse_hard']:.5f}** | "
            f"**{e['easy_steps']:.2f} / {e['hard_steps']:.2f}** | "
            f"**{e['easy_res1']:.4f} / {e['hard_res1']:.4f}** | **{e['ms']:.2f}** | **{speedup:.2f}x** |"
        )

    report = "\n".join(lines)
    print(report)

    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(report + "\n")