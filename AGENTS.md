# Project Agent Rules (`gemma-decision`)

Project-local rules for `agy`, swarm/teamwork subagents, and Mistral Vibe CLI.

## 1. Mistral Vibe CLI Default Configuration

- CLI binary: `vibe` (installed via `uv tool install mistral-vibe`).
- Default model: `mistral-5-flash` (configured in `.vibe/config.toml` and
  `~/.vibe/config.toml`).
- Auth: uses `$MISTRAL_API_KEY` from the environment; never print or commit
  API keys or `.env` files.
- Trust: pass `--trust` when invoking `vibe -p` from a fresh git worktree
  (`workspace: "share"` or `--worktree` auto-trusts its own worktree).

## 2. Scoped Vibe Delegation (Swarm & Teamwork Subagents)

**Recursion guard:** If `VIBE_SESSION=1` is set in the environment, you are
already running inside Vibe — do NOT invoke `vibe` recursively.

When running as an `agy` swarm or teamwork subagent (Executioner, Reviewer,
or Auditor), offload tightly scoped checks and bounded work to `vibe -p`:

- **Read-only scoped checks** (diff audits, bug/edge-case scans, prompt lint,
  contract checks, AST/readability review):
  ```sh
  vibe -p "<scoped check prompt with explicit files/SHA>" \
    --enabled-tools read_file \
    --max-turns 6 --time-limit 120 --output text --trust
  ```
  Run shell/search commands (e.g. `rg`, `git diff`, `pytest path::test_fn`)
  yourself and inline the output in the prompt, or add `--enabled-tools bash`
  with `--auto-approve` when bounded read-only shell inspection is required. Do
  not enable `edit` or `write_file` during review checks.

- **Scoped implementation work** (small disjoint file edits, targeted PBT
  additions, focused refactors within the subteam's owned blast radius):
  ```sh
  vibe -p "<task, exact owned files, acceptance test command>" \
    --max-turns 12 --time-limit 300 --output text --auto-approve --trust
  ```
  Always specify the exact files Vibe may modify, forbid cross-cutting edits,
  and verify the resulting `git diff` and selective tests before committing.

- **Model override:** `mistral-5-flash` is the default. Use `--thinking high`
  only for tricky reasoning checks; keep `--thinking low` (default) for fast
  scoped passes. Never invoke Vibe with unbounded turns or no `--time-limit`.

- **Escalation:** If `vibe` exits non-zero (codes `1`, `2`, `3`), handle the
  task directly in the subagent or report the failure on the board; do not
  loop blindly on retries.

## 3. Repository Discipline

- Keep diffs minimal and atomic; do not touch unrelated datasets, weights, or
  benchmark artifacts.
- Respect Python AST/readability limits (`<=20L/fn`, `<=500L/file`, no dense
  one-liners) and use `hypothesis` for non-trivial transformations.
