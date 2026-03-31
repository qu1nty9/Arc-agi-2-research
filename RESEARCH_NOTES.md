# Research Notes

> Logging mode note as of 2026-03-31: this file is now milestone-only.
> Detailed per-experiment logs live in `research_log/exp_XXX.md`.

## Project Understanding

### Goals

- Build an autonomous research system for ARC-AGI-2 rather than a single one-off solver.
- Prioritize general reasoning, reusable abstractions, and interpretable methods.
- Maintain complete experiment logs and evolve them into a publishable paper trail.

### Research Philosophy

- Start with analysis, then hypotheses, then implementation, then measurement.
- Prefer symbolic or pattern-based explanations before heavier search or learned systems.
- Treat failure as knowledge: every experiment must clarify what class of reasoning is missing.

### Current Repository State

- Core research intent is clearly documented in [README.md](/Users/yaroslav/Documents/Kaggle/ARC_Prize_2026/README.md) and [RULES.md](/Users/yaroslav/Documents/Kaggle/ARC_Prize_2026/RULES.md).
- Dataset files for training, evaluation, and test are present locally.
- Existing first-party code is minimal; most working code in the repository is third-party reference material under `data/third_parties_datasets/DarkAGICompressARC`.
- `knowledge/`, `paper/`, and `research_log/` were not populated before this pass, so the first experiments need to establish the project memory from scratch.

### Dataset Observations

- Training split: 1000 tasks, 3232 train pairs, 1076 test outputs.
- Evaluation split: 120 tasks, 358 train pairs, 172 test outputs.
- Test split: 240 tasks, 767 train pairs, 259 test outputs.
- Roughly 68% of both training and evaluation tasks preserve input/output shape across train pairs.

### Research Gaps

- No implemented solver framework existed in `src/`.
- No experiment history or paper drafts existed yet.
- The project had hypotheses and templates described in prose, but not turned into executable baselines.
- There is still no task-family classifier, object extractor, or symbolic search engine.

## Initial Research Plan

### Task Types To Start With

- Same-shape tasks first, because they remove output-size inference and let us isolate transformation logic.
- Low-color and few-object tasks next, because they are easier to explain with symbolic rules.
- Tasks with obvious whole-grid symmetry are the first calibration set for a baseline.
- Immediate follow-up family: same-shape but local object edits, since the first baseline is expected to miss those.

### Strategies To Prioritize

- Pattern-based symbolic baselines first.
- Object-centric symbolic reasoning second.
- Search-based composition only after we have a small library of trusted primitives.
- Hybrid strategy later: classifier routes a task to a small symbolic program search space.

### Hypotheses Worth Testing First

- HYP-001: Some ARC tasks are identity plus a bijective color remap.
- HYP-002: Some ARC tasks are a single whole-grid D4 transform plus a bijective color remap.
- HYP-003: Most failures after HYP-002 will require local object-centric edits rather than whole-grid symmetry.
- HYP-004: A small symbolic DSL over connected components, bounding boxes, and anchors should outperform rigid whole-grid baselines on same-shape tasks.

### Success Metrics

- Exact task accuracy on training and evaluation splits.
- Exact output accuracy, since some tasks contain multiple test outputs.
- Generalization gap between training and evaluation.
- Coverage by task family, not just aggregate score.
- Quality of reusable abstractions extracted from both successes and failures.

## Experiment exp_001

### Task Understanding

- Representative solved tasks such as `3c9b0459`, `67a3c6ac`, and `74dd1130` are consistent with a single rigid whole-grid transform.
- Representative failures such as `009d5c81`, `03560426`, and `1b60fb0c` preserve overall grid shape but require content-aware local editing, deletion, insertion, or region filling.
- This makes `exp_001` a calibration experiment: test whether cheap whole-grid reasoning covers a meaningful ARC slice before moving to richer symbolic structure.

### Hypotheses Tested

- HYP-001: Identity transform plus bijective color remap.
- HYP-002: One rigid D4 transform plus bijective color remap.

### Results

- HYP-001 training task accuracy: 4 / 1000 = 0.0040.
- HYP-001 evaluation task accuracy: 0 / 120 = 0.0000.
- HYP-002 training task accuracy: 10 / 1000 = 0.0100.
- HYP-002 evaluation task accuracy: 0 / 120 = 0.0000.
- Solved training tasks under HYP-002: `0d3d703e`, `3c9b0459`, `6150a2bd`, `67a3c6ac`, `68b16354`, `74dd1130`, `9dfd6313`, `b1948b0a`, `c8f0f002`, `d511f180`.

### Reflection

- The baseline is worth keeping as a fast proposal generator, but it is far too weak as a primary solver.
- Whole-grid rigid symmetry explains only a tiny subset of ARC-AGI-2 despite the large same-shape fraction.
- Zero evaluation solves means the baseline does not generalize as a meaningful standalone strategy.
- The next research step should focus on local object-centric programs, especially insertion, masking, filling, and anchor-conditioned recoloring.

## Experiment exp_002

### Goal

- Turn the first symbolic baseline into a Kaggle-valid two-attempt submission generator.
- Improve output-level coverage without introducing heavy search or any task-specific hardcoding.

### Submission Strategy

- Attempt 1: `exp_001` rigid-transform baseline, with copy-input fallback when no rigid hypothesis fits.
- Attempt 2: adaptive fallback.
- If an exact train output repeats, reuse that output for every test example.
- Otherwise, fill the most common train output shape with the most common train output color.

### Results

- Training task accuracy: 11 / 1000 = 0.0110.
- Training output accuracy: 15 / 1076 = 0.0139.
- Evaluation task accuracy: 0 / 120 = 0.0000.
- Evaluation output accuracy: 0 / 172 = 0.0000.
- Additional fully solved training task beyond `exp_001`: `e872b94a`.

### Interpretation

- A second attempt does help as a Kaggle submission primitive, even when the fallback is very simple.
- The gain is small but real on training outputs, which makes this a useful first public baseline.
- The unchanged evaluation score confirms that the bottleneck is still missing object-centric reasoning, not submission formatting.
