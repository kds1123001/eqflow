import torch

#i am very pro at py
def synthetic_conformers(n_samples, n_atoms, n_species=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    species = torch.randint(0, n_species, (n_samples, n_atoms), generator=g)
    feat = torch.nn.functional.one_hot(species, n_species).float()

    base = torch.randn(n_atoms, 3, generator=g)
    coords = []
    for i in range(n_samples):
        noise = torch.randn(n_atoms, 3, generator=g) * 0.15
        scale = 0.8 + 0.4 * torch.rand(1, generator=g).item()
        coords.append((base + noise) * scale)
    coords = torch.stack(coords, dim=0)
    coords = coords - coords.mean(dim=1, keepdim=True)
    return coords, feat
#MI BOMBOCLAT
