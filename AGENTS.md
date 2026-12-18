# Notes for AI agents developing IDC

Read [README.md](README.md) for what the package does, its workflow and its scope.
This file lists only the rules for changing the code.

## Design
- If `docs/design/IDC_API_SPEC.org` exists in your working copy, follow it.
  It is a local design specification and may be absent from the public repository.

## Compatibility
- Do not remove or rename low-level functions or any name in `idc.__all__`.
  The manuscript reproduction scripts import them.
- Add new options as keyword arguments whose defaults keep the current results.
- Keep normalization in the high-level API. Pass data to the low-level functions
  with `upstream_transform="identity"`: `LeaveGeneOutScores.from_compact_state`
  supports only the identity transform.

## Tests
- Any change that could alter results under the defaults needs a test showing the
  output matches the output from before the change (see `tests/test_within_donor_dl.py`,
  which compares against `tests/data/dl_core_baseline.json`).
- Run the tests:

  ```bash
  pip install -e '.[test]'
  pytest
  ```

## Git
- Do not create git commits or tags, and do not push.
