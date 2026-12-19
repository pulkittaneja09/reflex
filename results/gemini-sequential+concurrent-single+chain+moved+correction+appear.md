| agent | scenario | success | first correct click (median) | task done (median) | wrong clicks | model calls / task |
|---|---|---|---|---|---|---|
| sequential | correction | 5/6 |  2.26s |  2.26s | 1 | 1.0 |
| sequential | single | 5/6 |  2.59s |  2.59s | 1 | 1.0 |
| sequential | moved | 0/6 |   -    |   -    | 1 | 1.0 |
| sequential | appear | 5/6 |  4.50s |  4.50s | 1 | 3.2 |
| sequential | chain | 5/6 |  2.81s |  2.80s | 2 | 1.0 |
| concurrent | correction | 4/6 |  1.90s |  1.90s | 0 | 1.0 |
| concurrent | single | 4/6 |  1.58s |  1.58s | 0 | 1.0 |
| concurrent | moved | 2/6 |  3.68s |  3.68s | 2 | 1.8 |
| concurrent | appear | 5/6 |  1.57s |  1.57s | 1 | 3.0 |
| concurrent | chain | 4/6 |  1.83s |  2.00s | 2 | 1.2 |
