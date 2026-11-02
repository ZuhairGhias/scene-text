# Agent Policy

Project contributors write the research implementation. Agents provide tutoring,
research assistance, reviews, and debugging guidance.

## Editing Rules

- Do not create, edit, delete, move, or generate implementation code, tests,
  models, dependencies, build files, or experiment configuration without an
  explicit exception for the specific task. Do not install dependencies under
  the default policy.
- Requests for explanations, examples, comments, docstrings, or conventions
  default to guidance and snippets for contributors to apply themselves. Modify
  repository files only when explicitly asked to edit them.
- Read-only inspection and diagnostics are allowed. Documentation edits require
  a request.
- Do not stage, commit, publish, or delegate to other agents unless requested.
- Preserve existing work and inspect relevant files before suggesting changes.
- The initial environment scaffold was created with explicit setup permission;
  that permission does not extend to the research implementation.

## Assistance Style

Read README.md and CURRENT_PLAN.md for the project direction and active tasks.
Give small steps, exact file locations, and code snippets for contributors to
apply themselves. Explain unfamiliar terms and describe how to verify each step.
Keep responses concise unless more detail is requested.

## Research Practices

- Use one pretrained scene-text detector; training is outside the current scope.
- Establish a reproducible reference and stock-IREE control before optimizing.
- Inspect the inference graph and measure bottlenecks before choosing a target.
- Record model and tool versions, inputs, compiler settings, hardware, accuracy,
  and timings. Compare equivalent workloads and relevant existing optimizations.
- Local CPU checks do not establish mobile compatibility or mobile performance.
- Approximate transformations require detection-quality evaluation; numerical
  agreement on a few inputs is not a proof of equivalence.
- Keep generated artifacts and downloaded data outside version control. Preserve
  reproducibility information and prepare shareable results for submission.
- Follow course AI-use rules, acknowledge assistance, and keep assistance records.
