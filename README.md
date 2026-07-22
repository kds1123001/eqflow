# eqfm — Equivariant Flow Matching over SE(3)/SO(3)

Conditional flow matching where the learned probability path is structurally
guaranteed SE(3)-equivariant, not just trained toward it.

## Core idea

Standard CFM (Lipman et al.) regresses a vector field `v_theta(x, t)` toward
a target field `u_t(x | x1) = x1 - x0` along a straight-line path
`x_t = (1-t) x0 + t x1`. This repo makes the *architecture* of `v_theta`
satisfy:

```
v_theta(R x + b, t) = R v_theta(x, t)
```

for any rotation `R in SO(3)` and translation `b`. Two ingredients give this
for free instead of via data augmentation:

1. **Translation invariance**: everything is computed in the centroid frame
   (`x - mean(x)`), and the network only ever moves coordinates relative to
   that frame.
2. **Rotation equivariance**: the velocity field is built from an EGNN-style
   message passing scheme (Satorras et al., E(n)-GNN) where messages depend
   only on pairwise distances (rotation invariant scalars), and coordinate
   updates are relative displacement vectors scaled by those messages
   (rotation equivariant vectors). No coordinates are ever fed through a
   plain MLP; only invariant scalars are.

Because the vector field is equivariant and the base noise distribution
(isotropic Gaussian, centered) is invariant, the entire generated probability
path is provably SE(3)-invariant — rotating/translating the sampled noise
rotates/translates the generated structure identically, with no drift in
distributional validity.

`eqfm/test_equivariance.py` checks this numerically: sample a random `R, b`,
compare `v(Rx+b)` against `R v(x)` directly on an untrained network (the
equivariance is architectural, so it holds before any training).

## Honesty scope

What's actually proven here vs. what's just plausible-sounding:

- **Proven, numerically**: the velocity field is SE(3)-equivariant. This is
  checked directly in `test_equivariance.py` on an untrained network, so
  it's an architectural fact, not a training outcome. This is the one claim
  in this repo you don't have to take on faith.
- **Standard, not novel**: the CFM loss and straight-line conditional path
  are the vanilla Lipman et al. formulation. The EGNN backbone is Satorras
  et al.'s architecture, unmodified in its core mechanism. The contribution
  here is wiring the two together and verifying the composition, not a new
  method.
- **Not validated**: the model has only been trained on synthetic, randomly
  perturbed point clouds — not real molecular conformers, not real protein
  structures. No claim is made about sample quality, diversity, or
  physical plausibility on real data. Loss curves in this repo are smoke
  tests that the training loop runs, not evidence the model learns anything
  useful.
- **Not benchmarked**: no comparison against non-equivariant baselines, no
  standard datasets (QM9, GEOM-drugs), no metrics (validity, uniqueness,
  energy). None of that infrastructure exists yet — see `ISSUES.md`.
- **Known simplification**: the network is O(3)-equivariant, not strictly
  SO(3) — it can't distinguish a structure from its mirror image. For
  chiral molecules this is a real gap, not a rounding error.
- **Scale untested**: EGNN here uses fully-connected pairwise edges, which
  is O(n²) per layer. Fine for the ~16-atom demo, untested at protein or
  large-molecule scale where a cutoff radius or sparse graph is needed.

Short version: the symmetry claim is real and checked. Everything else —
whether this generates good molecules — is unverified and should be treated
as a starting scaffold, not a result, and yes I am VERY smart and clever, now you cant go whining about "OH MR. YOU DIDN'T CLARIFY IT", yes I did SAMANTHA.

## Files

- `eqfm/egnn.py` — EGNN velocity field, `EquivariantVelocityField`
- `eqfm/flow_matching.py` — conditional path sampling + CFM loss + ODE sampler
- `eqfm/data.py` — synthetic multi-atom point cloud generator (swap for QM9 /
  GEOM-drugs / custom trajectory data)
- `eqfm/train.py` — training loop
- `eqfm/sample.py` — Euler ODE integration from noise to data
- `eqfm/test_equivariance.py` — numerical SE(3) equivariance certificate

## Usage

```
pip install -r requirements.txt
cd eqfm
python train.py
python sample.py
python test_equivariance.py
```

## Swapping in real data

`data.synthetic_conformers` returns `(coords [N,A,3], node_feat [N,A,F])`.
Replace with actual 3D point clouds (molecular conformers via RDKit
`GetConformer`, protein backbone atoms, multi-body trajectory snapshots) —
the model and loss are agnostic to what the point cloud represents, they
only assume the target distribution is itself SE(3)-invariant (true of any
raw physical coordinate data once centered).

## Extending

- Swap the straight-line CFM path for the optimal-transport conditional path
  or a Riemannian path (e.g. geodesic on the torus/sphere for a periodic
  domain like dihedral angles).
- Add O(3) reflection handling if chirality shouldn't matter (as-is the
  network is O(3)-equivariant, not just SO(3), since it never uses a
  chirality-sensitive feature like a triple product; add one if handedness
  should matter).
- Batch the training loop properly (currently one point cloud per step for
  clarity; variable atom counts across a batch need padding/masking or a
  sparse graph batcher like PyG).

  ## credits
  - no stnkin LLM was used
  -all credit goes TO MEEEE
