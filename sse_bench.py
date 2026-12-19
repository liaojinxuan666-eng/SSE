import os
import platform
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


def compute_max_node_rel_res(h: torch.Tensor, h_next: torch.Tensor) -> torch.Tensor:
    """节点级最大相对残差：防止空节点稀释关键节点的未收敛信号"""
    node_diff = (h_next - h).norm(dim=-1)
    node_denom = torch.maximum(h.norm(dim=-1), h_next.norm(dim=-1)).clamp(min=0.2)
    return (node_diff / node_denom).max(dim=-1).values


class ContractiveGraphCell(nn.Module):
    """输入自适应收缩图算子：alpha in [0.50, 0.98], gamma=0.95 => L <= 0.975 < 1"""
    def __init__(self, dim: int, gamma: float = 0.95):
        super().__init__()
        self.gamma = gamma
        self.w_h = spectral_norm(nn.Linear(dim, dim))
        self.w_x = nn.Linear(dim, dim)
        self.gate_x = nn.Linear(dim, dim)
        nn.init.constant_(self.gate_x.bias, 1.0)  # 初始 alpha ~ 0.85，加速长链传播

    def forward(self, h: torch.Tensor, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        alpha = 0.50 + 0.48 * torch.sigmoid(self.gate_x(x))
        msg = torch.bmm(adj, h)
        g = self.gamma * torch.tanh(self.w_h(msg) + self.w_x(x))
        return (1.0 - alpha) * h + alpha * g

    def forward_detached_params(self, h: torch.Tensor, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x_det = x.detach()
        alpha = 0.50 + 0.48 * torch.sigmoid(
            F.linear(x_det, self.gate_x.weight.detach(), self.gate_x.bias.detach())
        )
        msg = torch.bmm(adj, h)
        g = self.gamma * torch.tanh(
            F.linear(msg, self.w_h.weight.detach(), self.w_h.bias.detach())
            + F.linear(x_det, self.w_x.weight.detach(), self.w_x.bias.detach())
        )
        return (1.0 - alpha) * h + alpha * g


class SelfSpeculativeGraphEquilibriumV35(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, out_dim: int):
        super().__init__()
        self.enc = nn.Linear(in_dim, hid_dim)
        self.cell = ContractiveGraphCell(hid_dim)
        # 严格 1-hop 自我预测器 (System 1)：无跨跳视野，仅靠 1 跳信息预测收敛态
        self.predictor = nn.Sequential(
            nn.Linear(hid_dim * 2, hid_dim * 2),
            nn.GELU(),
            nn.Linear(hid_dim * 2, hid_dim * 2),
            nn.GELU(),
            nn.Linear(hid_dim * 2, hid_dim),
        )
        self.head = nn.Linear(hid_dim, out_dim)

    def predict_init(self, x_enc: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        ax = torch.bmm(adj, x_enc)
        return self.predictor(torch.cat([x_enc, ax], dim=-1))

    def run_loop(
        self,
        x_enc: torch.Tensor,
        adj: torch.Tensor,
        max_steps: int = 16,
        tol: float = 2e-2,
        h_init: torch.Tensor | None = None,
        early_stop: bool = True,
    ):
        B = x_enc.size(0)
        if h_init is not None:
            h = h_init.clone() if not torch.is_grad_enabled() else h_init
        else:
            h = torch.zeros_like(x_enc)

        steps_used = torch.zeros(B, device=x_enc.device)
        active = torch.ones(B, dtype=torch.bool, device=x_enc.device)
        first_rel_res = None

        for step_idx in range(max_steps):
            if early_stop and not active.any():
                break

            if not early_stop:
                h_next = self.cell(h, x_enc, adj)
                if step_idx == 0:
                    first_rel_res = compute_max_node_rel_res(h, h_next).detach()
                h = h_next
                steps_used += 1.0
            elif not torch.is_grad_enabled():
                idx = active.nonzero(as_tuple=True)[0]
                h_sub = h[idx]
                h_next_sub = self.cell(h_sub, x_enc[idx], adj[idx])
                rel_res_sub = compute_max_node_rel_res(h_sub, h_next_sub)
                if step_idx == 0:
                    first_rel_res = rel_res_sub.detach()
                h[idx] = h_next_sub
                steps_used[idx] += 1.0
                active[idx] = rel_res_sub >= tol
            else:
                h_next = self.cell(h, x_enc, adj)
                rel_res = compute_max_node_rel_res(h, h_next)
                if step_idx == 0:
                    first_rel_res = rel_res.detach()
                h = torch.where(active[:, None, None], h_next, h)
                steps_used += active.float()
                active = active & (rel_res >= tol)

        return h, steps_used, first_rel_res

    def forward(
        self,
        x_raw: torch.Tensor,
        adj: torch.Tensor,
        start_idx: torch.Tensor,
        max_steps: int = 16,
        tol: float = 2e-2,
        use_speculation: bool = True,
        early_stop: bool = True,
    ):
        x_enc = self.enc(x_raw)
        h_init = self.predict_init(x_enc, adj) if use_speculation else None
        h, steps_used, first_rel_res = self.run_loop(
            x_enc, adj, max_steps=max_steps, tol=tol, h_init=h_init, early_stop=early_stop
        )
        h_start = h[torch.arange(x_raw.size(0), device=x_raw.device), start_idx]
        return self.head(h_start), steps_used, first_rel_res


def make_chain_batch(
    batch_size: int,
    num_nodes: int,
    val_dim: int,
    device: torch.device,
    easy_hops: int = 1,
    hard_hops: int = 7,
):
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
    x[all_b, term_idx, val_dim] = 1.0
    x[all_b, start_idx, val_dim + 1] = 1.0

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
    model = SelfSpeculativeGraphEquilibriumV35(in_dim=V + 2, hid_dim=H, out_dim=V).to(device)

    # Stage 1: 关闭早停，跑满 14 步彻底练好 System 2
    sys2_params = list(model.enc.parameters()) + list(model.cell.parameters()) + list(model.head.parameters())
    opt_s2 = torch.optim.AdamW(sys2_params, lr=2.5e-3)
    sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=1000)

    for _ in range(1000):
        x, adj, start_idx, y, _ = make_chain_batch(128, N, V, device)
        pred, _, _ = model(
            x, adj, start_idx, max_steps=14, tol=tol, use_speculation=False, early_stop=False
        )
        loss = F.mse_loss(pred, y)
        opt_s2.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(sys2_params, 1.0)
        opt_s2.step()
        sched_s2.step()

    # Stage 2: 冻结 System 2，专训 System 1 预测器逼近精确不动点与零残差
    model.enc.eval()
    model.cell.eval()
    model.head.eval()
    for p in sys2_params:
        p.requires_grad_(False)

    model.predictor.train()
    opt_s1 = torch.optim.AdamW(model.predictor.parameters(), lr=3e-3)
    sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s1, T_max=1000)

    for _ in range(1000):
        x, adj, _, _, _ = make_chain_batch(128, N, V, device)
        with torch.no_grad():
            x_enc = model.enc(x)
            h_star, _, _ = model.run_loop(
                x_enc, adj, max_steps=max_steps, tol=tol, h_init=None, early_stop=False
            )

        h_pred = model.predict_init(x_enc, adj)
        h_chk = model.cell.forward_detached_params(h_pred, x_enc, adj)
        loss_s1 = F.mse_loss(h_pred, h_star) + 2.0 * F.mse_loss(h_chk, h_pred)
        opt_s1.zero_grad()
        loss_s1.backward()
        opt_s1.step()
        sched_s1.step()

    # 推理评估：开启节点级 max_node 早停，同台对比 Base vs SSE v3.5
    model.eval()
    with torch.no_grad():
        x_val, adj_val, start_val, y_val, is_hard = make_chain_batch(512, N, V, device)
        easy_mask, hard_mask = (is_hard == 0), (is_hard == 1)

        def bench(use_spec: bool):
            out, steps, res1 = model(
                x_val, adj_val, start_val, max_steps=max_steps, tol=tol,
                use_speculation=use_spec, early_stop=True
            )
            sync_device(device)
            t0 = time.perf_counter()
            for _ in range(20):
                model(
                    x_val, adj_val, start_val, max_steps=max_steps, tol=tol,
                    use_speculation=use_spec, early_stop=True
                )
            sync_device(device)
            ms = (time.perf_counter() - t0) * 1000.0 / 20.0
            return {
                "mse_easy": F.mse_loss(out[easy_mask], y_val[easy_mask]).item(),
                "mse_hard": F.mse_loss(out[hard_mask], y_val[hard_mask]).item(),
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
    max_steps = int(os.getenv("MAX_STEPS", "16"))
    tol = float(os.getenv("TOL", "0.02"))
    seeds = [42, 1024, 2026]

    lines = [
        f"## SSE v3.5 Benchmark (Max-Node Verification + Full-Depth Stage 1)",
        f"- **Host**: `{platform.platform()}` ({platform.machine()}) | **Device**: `{device}` | **PyTorch**: `{torch.__version__}`",
        f"- **Config**: `max_steps={max_steps}`, `tol={tol}`, `seeds={seeds}`",
        "",
        "| Seed | Mode | MSE (简 / 难) | 均步 (简 / 难) | 1步秒杀率 (简 / 难) | 首步残差 (简 / 难) | 耗时 (ms) | 加速比 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for s in seeds:
        b, e = run_seed(s, device, max_steps=max_steps, tol=tol)
        speedup = b["ms"] / max(e["ms"], 1e-6)
        lines.append(
            f"| {s} | Base | {b['mse_easy']:.5f} / {b['mse_hard']:.5f} | "
            f"{b['easy_steps']:.2f} / {b['hard_steps']:.2f} | - | - | {b['ms']:.2f} | 1.00x |"
        )
        lines.append(
            f"| {s} | **SSE v3.5** | **{e['mse_easy']:.5f} / {e['mse_hard']:.5f}** | "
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