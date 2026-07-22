import torch
from egnn import EquivariantVelocityField
from flow_matching import ode_sample


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"#cuda more like cpu
    n_atoms, n_species = 16, 5
    model = EquivariantVelocityField(n_species, hidden_dim=64, n_layers=4).to(device)
    model.load_state_dict(torch.load("checkpoint.pt", map_location=device))
    model.eval()

    species = torch.randint(0, n_species, (n_atoms,))
    feat = torch.nn.functional.one_hot(species, n_species).float().to(device)

    x = ode_sample(model, feat, n_atoms, n_steps=200, device=device)
    print(x)
    torch.save(x, "sample.pt")


if __name__ == "__main__":
    main()
