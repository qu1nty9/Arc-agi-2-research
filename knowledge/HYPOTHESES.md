# Hypotheses

## HYP-001

### Description

Some ARC tasks can be solved by leaving geometry unchanged and applying a single bijective color remap.

### Motivation

This is the cheapest non-trivial baseline for same-shape tasks and establishes whether color-role reassignment alone has meaningful coverage.

### Expected Outcome

Small but non-zero coverage on training; weak generalization on evaluation.

### Status

Tested in `exp_001`. Weakly supported.

## HYP-002

### Description

Some ARC tasks can be solved by one rigid D4 whole-grid transform plus a bijective color remap.

### Motivation

ARC includes global symmetry tasks, so a whole-grid rigid-transform solver is a natural first symbolic baseline.

### Expected Outcome

Better coverage than HYP-001, but still limited.

### Status

Tested in `exp_001`. Supported only as a narrow baseline.

## HYP-003

### Description

Most same-shape failures after HYP-002 require local, object-centric edits rather than whole-grid symmetry.

### Motivation

Early failures such as `009d5c81`, `03560426`, and `1b60fb0c` preserve shape but change content selectively.

### Expected Outcome

Object extraction plus local symbolic operators should outperform rigid baselines on same-shape tasks.

### Status

Active.

## HYP-004

### Description

A small symbolic DSL over connected components, anchors, bounding boxes, and fills can provide meaningful gains before broad search is introduced.

### Motivation

This keeps interpretability high while expanding beyond whole-grid transforms.

### Expected Outcome

Noticeable lift on same-shape local-edit tasks with manageable search cost.

### Status

Planned.

## HYP-005

### Description

A two-attempt submission that combines rigid symbolic reasoning with a cheap train-output fallback should outperform a one-attempt rigid baseline on output-level Kaggle scoring.

### Motivation

Kaggle scoring rewards any correct attempt among two guesses, so a modestly diverse second proposal can increase coverage even when both proposals are weak individually.

### Expected Outcome

Small but measurable improvement in training output accuracy; unclear validation transfer.

### Status

Tested in `exp_002`. Weakly supported.
