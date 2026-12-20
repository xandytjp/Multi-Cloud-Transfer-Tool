# Self-Contained Notebook with Cell-Level Pytest Harness

When a notebook is opened directly in Google Colab from GitHub, Colab loads only the notebook document and does not clone companion Python modules from the repository into the runtime. We decided to keep the notebook 100% self-contained with pure Python helper functions inside its code cells, and verify behavior locally through a single `pytest` harness that loads and executes those cell-defined functions directly from the notebook JSON.

## Considered Options

- **Extract helper logic into an external Python package imported by the notebook**: Rejected because it would force every Colab session to run an extra `git clone` or `pip install` step before running any cell, breaking one-click GitHub-to-Colab usability.
- **Test only manually in live Colab sessions**: Rejected because manual testing cannot reliably cover path-conversion edge cases, flag-override deduplication, conflict sanitization, or regression checks across edits.

## Consequences

- Every modified code cell keeps pure validation and command-building logic cleanly separated from top-level Colab execution so the test harness can import and test the exact code that runs in Colab without network or runtime side effects.
