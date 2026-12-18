# Test set frozen

- File: `data/test_labeled.csv`, 161 complaints, labeled by hand by the project author (with notes on ambiguous cases).
- SHA-256: `7aa7ac7c2b055fded27c0bd78c3dd38eb8b67842081d48dc04bdf99c74cb1071`
- Frozen on: 2026-12-18. The file is not changed after it was pushed to GitHub.

To check that the test set has not been changed:

    shasum -a 256 data/test_labeled.csv
