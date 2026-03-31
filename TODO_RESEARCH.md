# Research TODO

## Ideas

- Build an object-centric symbolic solver over connected components and bounding boxes.
- Add a task-family classifier to route tasks by shape-change, object count, and color-role structure.
- Create compact task visualizers for train/test pair inspection during experiments.
- Add a proposal stack that can return two diverse attempts for leaderboard submissions.

## Hypotheses To Test

- A connected-component DSL can solve same-shape local edit tasks that defeat rigid transforms.
- Marker or anchor colors often specify where to insert, erase, or recolor another object.
- Background-aware flood or fill operations are needed for tasks like `1b60fb0c`.
- Relative-position rules between objects will matter more than raw pixel transforms.

## Improvements

- Track experiment outputs in machine-readable JSON alongside markdown logs.
- Add task-cluster summaries so each experiment is tested on a coherent family, not a random mix.
- Separate proposal generation from scoring so future search can rank multiple candidate programs.
- Record per-task failure modes in a structured schema.
- Replace the `exp_002` adaptive fallback with component-aware candidate generation.

## Open Questions

- What is the smallest symbolic primitive set that captures the largest fraction of same-shape tasks?
- How should the system infer object roles such as marker, payload, frame, and background?
- When should the pipeline switch from direct pattern matching to explicit search?
- Which task families are most likely to transfer from training to evaluation?
- How should two Kaggle attempts be diversified so the second guess is meaningful rather than decorative?
