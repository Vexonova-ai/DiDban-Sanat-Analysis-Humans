# Repository instructions

- Write repository code comments and documentation in professional English. Localize
  dashboard copy in the centralized Persian catalog and preserve API keys, model
  labels, stored filenames, and other technical identifiers.
- Use Python 3.12 and uv; preserve PyTorch 2.9.0 and compatible torchvision 0.24.0.
- Follow docs/development_guide.md for local wheel installation. Never replace a local
  PyTorch build through an unqualified sync. Do not download another distribution
  without explicit authorization when a local wheel is required.
- Preserve exact shared fields and interface signatures. Breaking contract changes
  require a dedicated pull request and project leader approval.
- Respect docs/module_responsibilities.md ownership boundaries. Phase 0 contains
  infrastructure only; feature implementations require a subsequent assigned task.
- Use type hints, meaningful docstrings, object-oriented design, and SOLID principles.
- Add relevant tests and run pytest, Ruff lint, and Ruff format checks before completion.
- Avoid unrelated changes and unnecessary dependencies. Keep fakes under tests only.
- Never commit private data, embeddings, results, weights, credentials, or personal paths.
- Use Conventional Commits. Branch from develop and open feature pull requests into
  develop. Release pull requests target main from develop in this repository. Link the
  issue or milestone, pass the required GitHub Actions checks, and resolve review
  conversations before merging. Direct pushes, force pushes, and deletion are blocked
  on both protected branches. Require applicable reviews and project leader approval.
  Never use a branch-protection or review bypass. Merge into main only after the
  project leader personally reviews the dashboard and explicitly authorizes the merge.
  A release or tag requires separate authorization.
- Use only Vexonova-ai/DiDban-Sanat-Analysis-Humans and keep the original checkout
  as the primary workspace. Reuse existing issues, branches, and pull requests.
  Preserve valuable work before proposing cleanup. Do not delete directories or
  remote repositories without explicit user approval.
- Verify dashboard work in a real browser on desktop and mobile. Keep the Persian
  layout RTL, isolate technical values LTR, and verify retained images against the
  corresponding person and source-frame records.
- Follow docs/git_workflow.md and docs/repository_permissions.md for the release-source
  check rollout and verified branch protections.
- Do not implement facial recognition or persistent cross-video identity databases.
- Keep identities anonymous and scoped to one video; exclude demographic inference.
- For the human analytics upgrade, follow `docs/UPGRADE_PLAN.md` and record decisions,
  validation results, limitations, and the next phase in `docs/PROGRESS.md`. Complete
  only the currently authorized phase and stop at its checkpoint. Use the shared
  pipeline for dashboard, CLI, and benchmarks; preserve ordered bounded stages.
- Keep sensitive image retention configurable and preserve source-frame provenance.
  Distinguish processing throughput, latency, and playback FPS in measurements.
- Report incomplete functionality and failed validation honestly.
