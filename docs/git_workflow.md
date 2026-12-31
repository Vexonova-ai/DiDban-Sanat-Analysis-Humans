# Git and GitHub workflow

Open feature and documentation PRs into `develop`. When the release changes and
documentation have been reviewed and merged, open a PR from this repository's
`develop` branch to `main`. Link the issues and verify the release head against the
[release checklist](FEATURE_RELEASE.md#validation-and-promotion).

A **repository** stores files and their history. **Clone** creates a local copy. A
**branch** names a line of development. The **working tree** contains editable files.
**Staging** selects changes for the next **commit**, a named snapshot. **Push** uploads
commits. **Fetch** updates remote references without changing files. **Pull** fetches
and integrates; use `--ff-only` to avoid unexpected merges. **Merge** combines histories.
A **pull request** proposes integration and supplies CI and **code review**, where
teammates inspect correctness and maintainability. A **merge conflict** needs manual
reconciliation of incompatible edits.

`main` holds stable releases. `develop` integrates reviewed feature work. Start a new
branch from `develop` for each assigned issue and use Conventional Commits (`feat:`,
`fix:`, `test:`, `docs:`, `chore:`) and English descriptions.

```powershell
git clone https://github.com/Vexonova-ai/DiDban-Sanat-Analysis-Humans.git
cd DiDban-Sanat-Analysis-Humans
git switch develop
git pull --ff-only origin develop
```

Follow the [uv setup](development_guide.md) for the existing environment. Use the issue
title, ownership, and scope to name and plan the branch. Use the existing GitHub labels
and release milestone to track dependencies and validation.

```powershell
git switch -c feature/person-artifacts
git status
git diff
uv run --no-sync pytest -v
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
git add src/storage/
# Also stage the specific relevant test and documentation files you changed.
git diff --cached
git commit -m "feat: group per-person artifacts"
git push -u origin feature/person-artifacts
gh pr create --base develop
```

Before synchronization, inspect status. Commit coherent work to your feature branch
or deliberately preserve it separately. Never discard or stash another person's work.
With a clean tree:

```powershell
git fetch origin
git merge origin/develop
```

For conflicts, inspect status, reconcile both intentions, remove conflict markers,
test, stage resolved files and commit the merge. Ask the owner if semantics are unclear.
`git merge --abort` abandons an in-progress merge; begin from a clean tree to preserve
earlier work. Do not use destructive resets or force pushes as shortcuts.

Link the issue, explain validation, request code-owner review, resolve conversations,
and wait for the required `infrastructure` check. Developer PRs require project leader
approval. The leader's individual PR-only exception applies to review. Breaking
contracts need a dedicated PR, the `breaking-change` label, migration notes, and
project leader approval.

## Release promotion

When the milestone is ready, open a PR from this repository's `develop` branch to
`main`. Link the milestone, summarize the shipped changes and validation, and request
review. Check `infrastructure` and, after activation, `release-source` before a
maintainer merges the PR. Use a merge commit to preserve the release ancestry.
If the next promotion needs to catch up with `main` for strict CI, bring its ancestry
into `develop` through a reviewed PR. See the [protection settings and rollout steps](repository_permissions.md).
