# Anonymous Scan Report

## Summary

This directory is an anonymous artifact skeleton derived from the local research workspace and cleaned for reviewer-facing use.

## Current status

- `src/`, `include/`, and `tests/` passed the targeted scan for:
  - `zyu`
  - `/home/`
  - `overleaf`
  - Overleaf token strings
- After pruning helper scripts, the retained publishable tree also passes the same targeted scan.
- Targeted hit count in core code and test drivers: `0`
- Targeted hit count in the retained helper scripts and tools: `0`

## Main findings

### Safe for the current anonymous baseline

- Core implementation files appear free of direct personal path leaks.
- Test drivers mostly rely on command-line arguments rather than hardcoded local paths.

### Ready for the current anonymous baseline

- The retained tree matches the current minimal review workflow.
- Reviewer-facing scripts and top-level documentation have been pruned to the kept build/search/streaming paths only.

### Removed during minimization

- plotting scripts
- result aggregation scripts
- parameter sweep scripts
- local comparison utilities tied to historical result directories
- helper scripts that referenced sibling repositories or fixed local absolute paths

## Highest-priority cleanup targets

1. Add a small reproducibility note describing expected dataset layout.
2. Initialize a fresh git repository here instead of reusing workspace history.
3. Double-check the final commit excludes ignored local planning files and build outputs.

## Recommended minimal first public commit

- `src/`
- `include/`
- `tests/`
- `thirdparty/`
- `CMakeLists.txt`
- `README.md`
- the retained minimal runner scripts and conversion tools

## Notes

- `task_plan.md` and `notes.md` are ignored via `.gitignore` and should not be committed.
- A fresh git repository should be initialized here instead of reusing the main workspace history.
