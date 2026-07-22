import torch
import torch.nn as nn

#EGNN more like egg
def fully_connected_edges(n, device):
    idx = torch.arange(n, device=device)
    src = idx.repeat_interleave(n)
    dst = idx.repeat(n)
    mask = src != dst
    return src[mask], dst[mask]


class EGNNLayer(nn.Module):
    def __init__(self, hidden_dim, time_dim):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1 + time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, h, x, t_embed, src, dst):
        n = h.shape[0]
        rel = x[src] - x[dst]
        dist2 = (rel * rel).sum(-1, keepdim=True)
        t_edge = t_embed[src]
        m_ij = self.edge_mlp(torch.cat([h[src], h[dst], dist2, t_edge], dim=-1))
        coord_w = self.coord_mlp(m_ij)
        agg_x = torch.zeros_like(x)
        agg_x.index_add_(0, src, rel * coord_w)
        agg_x = agg_x / (n - 1)
        agg_m = torch.zeros(n, m_ij.shape[-1], device=h.device, dtype=h.dtype)
        agg_m.index_add_(0, src, m_ij)
        h_new = h + self.node_mlp(torch.cat([h, agg_m], dim=-1))
        x_new = x + agg_x
        return h_new, x_new

#waht you say my code ist VERY READIBLE UND has very cool comments unlike yours which SUCK
def sinusoidal_time(t, dim):
    device = t.device
    half = dim // 2
    freqs = torch.exp(-torch.arange(half, device=device).float() * (9.2 / half))
    args = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class EquivariantVelocityField(nn.Module):
    def __init__(self, node_feat_dim, hidden_dim=64, time_dim=32, n_layers=4):
        super().__init__()
        self.time_dim = time_dim
        self.embed = nn.Linear(node_feat_dim, hidden_dim)
        self.layers = nn.ModuleList([EGNNLayer(hidden_dim, time_dim) for _ in range(n_layers)])

    def forward(self, x, node_feat, t):
        n = x.shape[0]
        device = x.device
        src, dst = fully_connected_edges(n, device)
        if t.dim() == 0:
            t = t.expand(n)
        t_embed = sinusoidal_time(t, self.time_dim)
        h = self.embed(node_feat)
        x0 = x.mean(0, keepdim=True)
        x_local = x - x0
        for layer in self.layers:
            h, x_local = layer(h, x_local, t_embed, src, dst)
        v = x_local - (x - x0)
        return v


class BatchedEquivariantVelocityField(nn.Module):
    def __init__(self, node_feat_dim, hidden_dim=64, time_dim=32, n_layers=4):
        super().__init__()
        self.core = EquivariantVelocityField(node_feat_dim, hidden_dim, time_dim, n_layers)

    def forward(self, x_batch, feat_batch, t_batch):
        outs = []
        for i in range(x_batch.shape[0]):
            ti = t_batch[i] if t_batch.dim() > 0 else t_batch
            outs.append(self.core(x_batch[i], feat_batch[i], ti))
        return torch.stack(outs, dim=0)
