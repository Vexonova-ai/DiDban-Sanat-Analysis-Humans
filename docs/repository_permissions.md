# Repository review and merge permissions

This policy applies only to this repository's main and develop branches. Repository
visibility remains public. No organization policy, membership, collaborator role or
unrelated repository was changed.

## Before correction

Both branches used classic protection: one review approval including administrators,
no code-owner requirement, strict infrastructure CI, resolved conversations, and no
force pushes or deletion. There was no leader review exception. No applicable inherited
rulesets were returned. More than one account has administrator access, so a broad
administrator bypass would not isolate the leader.

## Corrected configuration

| Ruleset | Enforcement | Bypass |
| --- | --- | --- |
| Required CI - no bypass (28262951) | Up-to-date infrastructure check from GitHub Actions | None |
| Pull requests and branch safety - no bypass (28262952) | PR required, resolved conversations, no force push/deletion | None |
| Leader approval - leader PR-only bypass (28262953) | One approval, code-owner approval, dismiss stale reviews | Only the project leader's individual account, for PRs only |

The leader can create and merge their own PRs without another developer's approval,
review developer PRs and manage repository settings. Required CI still applies.
Developers work on feature branches and target develop. They require leader approval,
cannot bypass reviews, and cannot push directly, force-push or delete protected branches.
Existing administrator accounts retain settings access; no new administrative role
was granted. Administrators can edit settings, so policy administration remains a
trusted privilege; their current merge policy grants no blanket bypass.

Classic protections still enforce administrators, resolved conversations and the
existing force-push/deletion restrictions. Their duplicate review and CI requirements
were migrated to the rulesets above, eliminating the overlapping review requirement.
The universal PR rule requires zero approvals, no code-owner review and no extra
approval for unattributed changes; it cannot reintroduce another-reviewer requirements.

## CODEOWNERS activation

The .github/CODEOWNERS file assigns every path, including itself, to the project
leader. GitHub evaluates CODEOWNERS from the PR's base branch. The file is present on
both `main` and `develop`. The temporary leader-only update guard was retired after
activation. Developers can merge their approved PRs after all required checks pass.

The ordinary PR review summary may still display `REVIEW_REQUIRED` because it reports
the rule's default requirement. The individual bypass applies only to the review ruleset.

## Release-source check rollout

The Release Source Policy workflow runs from the base branch on PRs to `main`. It
publishes `release-source` to GitHub's test merge commit and accepts only `develop` in
this repository. `publish-release-source` is the workflow job that publishes the check.

1. Review the workflow on `develop`, then promote it to `main` in the usual release PR.
2. Verify in GitHub Actions that a PR from this repository's `develop` publishes a
   successful `release-source` check. Verify a draft PR from a feature branch publishes
   a failing check and confirm that both checks are associated with their test merge
   commits and were created by the GitHub Actions app. A fork's `develop` is ineligible.
3. If verification passes, add a main-only branch ruleset requiring `release-source`
   from the verified GitHub Actions integration, with no bypass actors. Keep the
   existing shared `infrastructure` ruleset. Verify the effective rules on both branches.

## Organization visibility limitation

The repository endpoint with includes_parents=true and the effective-rules endpoints
reported no inherited rulesets. Listing all organization rulesets returned HTTP 404
and explicitly required the unavailable admin:org token scope. Organization-wide
inventory therefore remains unavailable; no organization policy was changed or weakened.
