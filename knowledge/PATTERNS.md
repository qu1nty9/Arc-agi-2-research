# Pattern Library

## Rigid Whole-Grid Symmetry

- Entire output is a rotation or reflection of the input, optionally with a consistent color remap.
- Representative solved tasks from `exp_001`: `3c9b0459`, `67a3c6ac`, `74dd1130`.

## Identity Plus Color Remap

- Geometry is unchanged and colors are reassigned globally.
- Representative solved tasks from `exp_001`: `0d3d703e`, `b1948b0a`, `c8f0f002`, `d511f180`.

## Same-Shape Local Editing

- Grid size stays fixed, but only selected regions are edited, inserted, erased, or recolored.
- Representative failures for rigid baselines: `009d5c81`, `03560426`, `1b60fb0c`.

## Anchor-Conditioned Transformation

- One color or object appears to mark where another structure should be copied, removed, or recolored.
- This pattern is a strong candidate for the next experiment family.

## Repeated Train Output

- Some tasks admit a fallback where one exact train output repeats often enough to be worth proposing directly.
- This is weak as a solver, but useful as a second Kaggle attempt.

## Shape-Regime Split

- Roughly 68% of tasks are same-shape across train pairs, but most still are not whole-grid symmetry tasks.
- Shape preservation is therefore a useful routing feature, but not a sufficient solver assumption.
