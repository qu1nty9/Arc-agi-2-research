# Experiments

## exp_001: Whole-Grid Rigid Transform Baseline

### Setup

- Splits evaluated: training and evaluation.
- Metrics: exact task accuracy and exact output accuracy.
- Hypotheses: HYP-001 and HYP-002.

### Results

| Hypothesis | Training Task Acc | Training Output Acc | Evaluation Task Acc | Evaluation Output Acc |
| --- | --- | --- | --- | --- |
| HYP-001 | 0.0040 | 0.0037 | 0.0000 | 0.0000 |
| HYP-002 | 0.0100 | 0.0093 | 0.0000 | 0.0000 |

### Interpretation

- Whole-grid rigid transformations exist but form only a small subset of the benchmark.
- Expanding from identity to the full D4 family improves training coverage from 4 to 10 tasks.
- The absence of evaluation solves indicates that this family is not a strong standalone generalization strategy.

## exp_002: First Kaggle Two-Attempt Baseline

### Setup

- Attempt 1: rigid transform plus color remap, else copy input.
- Attempt 2: repeated train output if available, else majority-shape majority-color fill.
- Artifact: self-contained Kaggle notebook plus CLI submission generator.

### Results

| Baseline | Training Task Acc | Training Output Acc | Evaluation Task Acc | Evaluation Output Acc |
| --- | --- | --- | --- | --- |
| exp_002 two-attempt baseline | 0.0110 | 0.0139 | 0.0000 | 0.0000 |

### Interpretation

- Submission diversification produces a measurable but small gain on training outputs.
- The validation score remains unchanged, so the extra attempt improves coverage more than reasoning.
