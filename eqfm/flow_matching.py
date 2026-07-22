import torch
#i luv chuggin coke and diet coke and dr pepper
#no is still like coke and diet coke and dr pepper
def center(x):
    return x - x.mean(dim=-2, keepdim=True)


def sample_conditional_path(x1, sigma_min=1e-4):
    x1 = center(x1)
    x0 = torch.randn_like(x1)
    x0 = center(x0)
    t = torch.rand(x1.shape[0], device=x1.device)
    tt = t.view(-1, *([1] * (x1.dim() - 1)))
    x_t = (1 - (1 - sigma_min) * tt) * x0 + tt * x1
    u_t = x1 - (1 - sigma_min) * x0
    return x_t, u_t, t


def cfm_loss(model, x1, node_feat):
    x_t, u_t, t = sample_conditional_path(x1)
    v_pred = model(x_t, node_feat, t)
    return ((v_pred - u_t) ** 2).sum(-1).mean()


@torch.no_grad()
def ode_sample(model, node_feat, n_atoms, n_steps=100, device="cpu"):
    x = center(torch.randn(n_atoms, 3, device=device))
    dt = 1.0 / n_steps
    for step in range(n_steps):
        t = torch.tensor(step * dt, device=device)
        v = model(x, node_feat, t)
        x = x + v * dt
    return x
