# racing² - evidence for the ante-post review of 28 Dec 2026

- `findings.json`: the seven reviews (defects and ideas) and the two verifiers' verdicts, as returned.
- `scripts/own_check.py <data folder>`: the zero-cost check, on the repository's own code.
- `scripts/verify_qa/`, `scripts/verify_edge/`: the verifiers' scripts. Run from the repository root with the artifact
  of run 52258298161 unpacked in `review/data/` and the scripts in `review/verify_qa/` and `review/verify_edge/`.
  Some of `verify_edge` also reads the reviewers' own output files, which are not kept here.
