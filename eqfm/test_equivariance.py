import torch
from egnn import EquivariantVelocityField


def random_rotation(device):
    a, b, c = torch.rand(3, device=device) * 2 * torch.pi
    Rx = torch.tensor([[1, 0, 0], [0, torch.cos(a), -torch.sin(a)], [0, torch.sin(a), torch.cos(a)]], device=device)
    Ry = torch.tensor([[torch.cos(b), 0, torch.sin(b)], [0, 1, 0], [-torch.sin(b), 0, torch.cos(b)]], device=device)
    Rz = torch.tensor([[torch.cos(c), -torch.sin(c), 0], [torch.sin(c), torch.cos(c), 0], [0, 0, 1]], device=device)
    return Rz @ Ry @ Rx


def main():
    torch.manual_seed(0)
    device = "cpu"
    n, feat_dim = 12, 8
    model = EquivariantVelocityField(feat_dim).to(device)
    model.eval()

    x = torch.randn(n, 3, device=device)
    h = torch.randn(n, feat_dim, device=device)
    t = torch.tensor(0.37, device=device)

    R = random_rotation(device)
    b = torch.randn(1, 3, device=device)

    v = model(x, h, t)
    v_transformed = model((x @ R.T) + b, h, t)

    err = (v_transformed - v @ R.T).abs().max().item()
    rel = err / (v.abs().max().item() + 1e-8)
    print(f"max abs error: {err:.8f}")
    print(f"relative error: {rel:.8f}")
    assert err < 1e-4, "equivariance check failed"
    print("PASS: velocity field is SE(3) equivariant")


if __name__ == "__main__":
    main()
