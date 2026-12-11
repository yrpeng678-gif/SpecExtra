# Pre-publication checklist

This is a repository preparation snapshot, not a claim of public release or full manuscript reproducibility.

- [ ] Create the GitHub repository as **Private** initially.
- [ ] Revoke and replace both original hard-coded API credentials. Never commit them, including in Git history.
- [ ] Add the two missing author-trained checkpoints through an approved distribution mechanism and document their versions/checksums.
- [ ] Add the separate IVE and CMS implementations and document how they connect to SpecExtra, if they are part of the paper's released workflow.
- [ ] Verify the full pipeline using a representative PDF, live APIs, actual weights and the original research environment; record dependency versions.
- [ ] Publish approved benchmark labels, metrics scripts, data schema and representative examples, subject to copyright and data-use permissions.
- [ ] Agree on authorship, license, third-party redistribution obligations and institutional IP policy.
- [ ] Review the entire Git history for secrets, copyrighted files and unpublished sensitive data before changing visibility.
- [ ] Tag an author-approved release, archive it and add the actual DOI and citation information.

## Changes made in repository preparation

- Preserved original extraction, chemical parsing and card generation algorithms, prompt strings, and Python module layout.
- Replaced live API credentials and machine-specific Windows paths with `.env` / environment settings and repository-relative defaults.
- Added validation for single versus batch input, a standalone Step 4 CLI, and a local upstream checkpoint fallback before download.
- Removed original bytecode caches, model download metadata, historical test output and third-party binary checkpoint from this package; the original archive remains unchanged.
- Updated only the old PXRD test stub to satisfy the existing versioned renderer contract; production validation was not weakened.
- Added documentation, dependency lists, Git ignore rules, and a lightweight CI workflow. No license or publication date was assumed.

## Verification status

All 23 Python files parsed successfully. The 14 supplied offline regression tests passed after the test fixture update. The original archive failed one of those 14 tests for an obsolete PXRD fixture. The main CLI help command was checked. Full GPU/model inference and live provider calls were not performed; the required custom checkpoints and original environment were not supplied.
