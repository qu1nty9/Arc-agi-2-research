# Insights

- The repository started with a clear research philosophy but almost no accumulated experimental memory.
- A symbolic baseline was necessary before moving into richer search or learning approaches.
- Whole-grid rigid transforms are present in ARC-AGI-2, but they are rare: `exp_001` solved 10 / 1000 training tasks and 0 / 120 evaluation tasks.
- A two-attempt Kaggle wrapper improves the training baseline to 11 / 1000 solved tasks and 15 / 1076 solved outputs, but evaluation remains at zero.
- The large same-shape fraction in the dataset does not imply that same-shape tasks are globally transformable.
- Early failure cases point toward local, object-centric reasoning as the next highest-value direction.
- Negative results are still reusable: the rigid-transform solver can remain as a fast early filter or candidate generator.
