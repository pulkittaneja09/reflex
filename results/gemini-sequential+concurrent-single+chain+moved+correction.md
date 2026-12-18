| agent | scenario | success | first correct click (median) | task done (median) | wrong clicks | model calls / task |
|---|---|---|---|---|---|---|
| sequential | correction | 1/5 |  1.98s |  1.98s | 4 | 1.0 |
| sequential | moved | 1/5 |  2.24s |  2.24s | 0 | 1.0 |
| sequential | chain | 2/5 |  2.12s |  2.12s | 3 | 1.0 |
| sequential | single | 5/5 |  2.12s |  2.12s | 0 | 1.0 |
| concurrent | correction | 0/5 |  1.35s |  1.35s | 5 | 1.4 |
| concurrent | moved | 5/5 |  2.76s |  2.76s | 0 | 2.0 |
| concurrent | chain | 2/5 |  1.22s |  1.84s | 3 | 1.0 |
| concurrent | single | 5/5 |  1.13s |  1.13s | 0 | 1.0 |
