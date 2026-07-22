import torch
from egnn import EquivariantVelocityField
from flow_matching import cfm_loss
from data import synthetic_conformers


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_atoms, n_species = 16, 5
    coords, feat = synthetic_conformers(2000, n_atoms, n_species)
    coords, feat = coords.to(device), feat.to(device)

    model = EquivariantVelocityField(n_species, hidden_dim=64, n_layers=4).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)

    batch = 32
    n_data = coords.shape[0]
    for step in range(2000):
        idx = torch.randint(0, n_data, (1,)).item()
        x1 = coords[idx]
        node_feat = feat[idx]
        loss = cfm_loss(model, x1, node_feat)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0:
            print(f"step {step:5d} | loss {loss.item():.5f}")

    torch.save(model.state_dict(), "checkpoint.pt")
    print("saved checkpoint.pt")


if __name__ == "__main__":
    main()
