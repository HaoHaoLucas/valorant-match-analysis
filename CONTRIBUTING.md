# Development workflow

This project uses [GitHub Flow](https://docs.github.com/en/get-started/using-github/github-flow). Keep `main` ready for use and submit changes through short-lived branches and pull requests.

## Branches and commits

Branch names use `<type>/<short-kebab-description>` with exactly these ten prefixes:

| Prefix | Purpose | Example |
|---|---|---|
| `feature/` | New features | `feature/automatic-identity-binding` |
| `fix/` | Ordinary bug fixes | `fix/trajectory-frame-timestamps` |
| `hotfix/` | Urgent fixes | `hotfix/replay-startup-crash` |
| `refactor/` | Code restructuring | `refactor/hud-reader` |
| `docs/` | Documentation | `docs/hud-review-guide` |
| `test/` | Add or update tests | `test/trajectory-recovery` |
| `perf/` | Performance improvements | `perf/frame-decoding` |
| `experiment/` | Technical experiments and prototypes | `experiment/identity-model` |
| `chore/` | Engineering configuration and dependency maintenance | `chore/repository-cleanup` |
| `release/` | Release preparation | `release/v0-2-0` |

Do not create `codex/`, `feat/`, `bug/`, `ci/` or `build/` branches. These prefixes classify short-lived tasks; `release/` does not introduce a separate long-lived integration branch or replace GitHub Flow.

Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) for commit messages and PR titles: `type(scope): description`, with an optional scope. The allowed commit types remain `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `ci`, `build` and `perf`. Branch prefixes and commit types are separate: a `feature/` branch normally uses `feat:`, a `hotfix/` branch uses `fix:`, and release preparation commonly uses `chore(release):`. Choose experiment commit types by the actual change. The branch format is a project convention, not a requirement of the Conventional Commits specification.

## One task, one worktree

Two chats using the same directory share files, the staging index and checked-out branch. Separate branches alone do not provide concurrent editing isolation in one directory. Each concurrent task must use its own worktree and branch.

Reuse a task's worktree for all follow-up messages. Start new tasks from the published branch. For code-only tasks, use a sparse checkout to avoid materializing all replay data. Example for a **new, empty** worktree:

```powershell
git -C . fetch origin
git -C . worktree list
git -C . worktree add --no-checkout -b feature/example ../vlr-worktrees/example origin/main
git -C ../vlr-worktrees/example sparse-checkout set --cone .github src tests web docs
git -C ../vlr-worktrees/example read-tree -mu HEAD
git -C ../vlr-worktrees/example branch --unset-upstream
```

Use the new worktree as the working directory for all edits, staging and tests. Worktrees share Git objects and branch references, but have separate checked-out files and indexes. They do not isolate processes, service ports, external databases or absolute output paths: use separate output/cache directories and ports as well. Do not reset, clean, switch branches in, or stage changes from another task's directory.

Ignored video, model and review data is not automatically copied into a new worktree. Supply only the inputs the task needs; do not let tests write to another task's evidence directories.

Git history and object storage are shared, while the selected tracked working files are checked out separately. On the 2026-11-16 cleanup snapshot, tracked blob sizes total about 4.60 GiB, of which 4.57 GiB is canonical RIB data; the root files plus `.github`, `src`, `tests`, `web` and `docs` total about 25 MiB. These are content sizes, not measured filesystem allocation, and exclude installed dependencies and materialized LFS payloads. Full checkout has a significant cost here; sparse code-only checkout avoids most of it.

Add only data required by a task with `git sparse-checkout add <directory>`. Cone mode also includes files immediately in ancestor directories, so inspect the selection before adding a broad data path. Do not narrow sparse rules on populated worktrees with ignored evidence: Git can remove ignored files in excluded directories. This setup recipe is for new worktrees and does not convert another active checkout. See [worktree](https://git-scm.com/docs/git-worktree) and [sparse checkout](https://git-scm.com/docs/git-sparse-checkout) documentation.

Base new work on the current `origin/main`. Do not merge archived or pre-migration history into this repository; port reviewed source changes onto the current published history instead.

## Submit and review

1. Make a focused change and run relevant checks in the task worktree.
2. Review explicitly scoped diffs. Stage named files; avoid `git add .` and repository-wide diff/status scans (see [storage rules](docs/GIT_LFS_STORAGE.md)).
3. Commit with a Conventional Commit message and push the task branch: `git push -u origin HEAD`.
4. Open a PR into `main`, describe the behavior change, validation and material limitations. The PR convention check validates the branch name and PR title; it is not a substitute for functional tests or review.
5. Review the final diff and resolve failed checks before merging through the PR. Use a Conventional Commit title for a squash merge. Do not push task changes directly to `main`.
6. Retire the task branch/worktree only after merge and after preserving any uncommitted work or local review records. Never clean another active task's worktree.

These are repository workflow requirements. A passing convention check alone does not configure GitHub branch protection or prevent direct pushes by administrators.

## Data and cleanup

Keep canonical RIB downloads and curated configuration. Non-final large files, model candidates, generated trajectory batches and caches remain local. Publication of final artifacts needs an explicit version and purpose; consult [storage rules](docs/GIT_LFS_STORAGE.md).

Personal assistant instructions (`AGENTS.md`, `AGENTS.override.md`, `.codex/`) are local-only and must not be committed. Keep personal usernames, home directories and machine-specific absolute paths out of shared documentation and scripts. Use relative paths, environment variables or explicit command-line arguments instead. The project data contract is documented in [RIB_DATA_FORMAT.md](docs/RIB_DATA_FORMAT.md).

Do not delete a module merely because it is old or an experiment: check imports, CLI/documentation references and replacements first. Removing generated files from Git must preserve local human review evidence. Explain meaningful retirements and replacements in the relevant pull request.
