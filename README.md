# README.md

## ARC-AGI-2 Autonomous Research System

### Overview
The ARC-AGI-2 Autonomous Research System is an experimental AI system designed to solve tasks from the ARC-AGI-2 benchmark. Instead of building a single task-specific solver, this system simulates a **real research workflow**: generating hypotheses, running experiments, analyzing results, and continuously improving.

The system is fully autonomous, capable of planning, executing, and evaluating research steps while maintaining detailed logs and producing structured outputs.

---

### Core Idea
The system is designed to:

* Understand ARC tasks and their structure.  
* Generate and test hypotheses about patterns and rules.  
* Implement solutions and evaluate their effectiveness.  
* Maintain a **complete research log**.  
* Produce structured research outputs suitable for publication.

Key principles:

* Mimic the workflow of a **human researcher**.  
* Work **iteratively** and **self-improvably**.  
* Produce **reliable scientific insights**, not just working solutions.

---

### Goals

#### Primary Goal
Develop an AI system capable of **solving ARC-AGI-2 tasks** using **generalizable reasoning**, rather than task-specific hacks.

#### Secondary Goals
* Discover **reusable abstractions and patterns**.  
* Build **interpretable solutions**.  
* Create a **complete research pipeline**, from hypothesis to analysis.  
* Generate a **structured research paper** ready for publication.

---

### Philosophy
This is not a typical machine learning project.  

The focus is on:

* **Reasoning** over memorization or rote learning.  
* **Generalization** instead of task-specific hacks.  
* **Research-driven exploration** rather than brute-force approaches.

---

### Expected Outcomes
By the end of the project, the system should:

* Solve a subset of ARC-AGI-2 tasks.  
* Build a **library of patterns and abstractions**.  
* Maintain a **complete experiment and decision log**.  
* Generate a **structured research paper** including methods, experiments, and analysis.  
* Operate **autonomously**, improving its own methods over time.

---

### Key Components

1. **Experiment Table** – tracks all experiments and their status.  
2. **Research Notes** – milestone-level project state, not the canonical per-experiment log.  
3. **Knowledge Library** – collection of hypotheses, patterns, and key insights.  
4. **Paper Materials** – includes abstract, methodology, experiments, and conclusions.  
5. **Documentation** – descriptions of tasks, datasets, and evaluation metrics.

### Logging Mode

To avoid duplicated bookkeeping, the project uses a lightweight logging mode:

* Every experiment must have one canonical file in `research_log/exp_XXX.md`.  
* `MASTER_EXPERIMENT_TABLE.md` is the experiment index and summary table.  
* `knowledge/` files are updated only when a result becomes reusable beyond a single experiment.  
* `RESEARCH_NOTES.md`, `TODO_RESEARCH.md`, and `paper/` files are milestone documents and should not be updated after every run.  

---

### Workflow
1. **Analysis:** Study the task and dataset.  
2. **Hypothesis Generation:** Formulate at least 2 hypotheses for each task.  
3. **Implementation:** Develop solutions based on the hypotheses.  
4. **Testing & Evaluation:** Test results and measure success.  
5. **Logging & Reflection:** Record all steps, analyze failures, identify patterns.  
6. **Iteration:** Repeat the cycle, improving methods using accumulated knowledge.

---

### Final Goal
Develop an **autonomous research system** that:

* Solves ARC-AGI-2 tasks using **generalizable reasoning**.  
* Maintains a **complete research log**.  
* Produces a **scientific publication** with methods, experiments, and insights.  
* Improves its own hypotheses and approaches based on experience.
