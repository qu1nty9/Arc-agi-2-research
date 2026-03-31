# Method

## System Framing

We treat ARC-AGI-2 as an iterative research problem rather than a single-model fitting exercise. Each experiment defines a task family, states explicit hypotheses, implements a general symbolic or hybrid method, measures exact-match performance, and records both successful and failed assumptions.

## Experiment 001 Method

The first method is a symbolic whole-grid baseline intended to calibrate the lower bound of useful structure in ARC-AGI-2.

### Hypothesis Family

- HYP-001: identity transform plus bijective color remap.
- HYP-002: single D4 rigid transform plus bijective color remap.

### Procedure

- For each task, fit one transform hypothesis across all train pairs.
- Infer a bijective color mapping from transformed input cells to output cells.
- Require compatibility of the mapping across every train pair.
- Apply the fitted transform and color mapping to every test input.
- Evaluate by exact-match task accuracy and exact-match output accuracy on both training and evaluation splits.

### Motivation

This baseline is cheap, interpretable, and useful as a calibration point. If it performs well, it reveals a large global-symmetry regime. If it performs poorly, that negative result motivates richer object-centric reasoning.

## Experiment 002 Method

The second method packages the first symbolic solver into a Kaggle-valid two-attempt submission baseline.

### Attempt Design

- Attempt 1 uses the rigid-transform solver from `exp_001`, with copy-input fallback.
- Attempt 2 uses an adaptive train-output fallback:
- Reuse an exact repeated train output when one exists.
- Otherwise emit a majority-color fill over the most common train output shape.

### Motivation

This does not claim strong reasoning ability. Its role is to create a valid, reproducible first leaderboard submission while measuring how much pure submission diversification helps.
