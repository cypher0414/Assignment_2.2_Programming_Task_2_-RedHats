## Loop vs vectorised

**Environment**
- python: 3.12.8
- numpy: 2.0.2
- platform: Windows-11-10.0.26200-SP0
- processor: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel
- cpu_count: 32
- seed: 0

| case | n | baseline | loop (ms) | vectorised (ms) | speed-up | results match |
|---|---:|---|---:|---:|---:|:---:|
| best split (6 features, 3 classes) | 200 | python loops | 2.421 | 0.679 | 3.6x | yes |
| best split (6 features, 3 classes) | 1,000 | python loops | 12.476 | 1.892 | 6.6x | yes |
| best split (6 features, 3 classes) | 5,000 | python loops | 62.969 | 11.407 | 5.5x | yes |
| tree fit (max_depth=6) | 500 | loop split search | 27.791 | 9.471 | 2.9x | yes |
| tree fit (max_depth=6) | 2,000 | loop split search | 138.741 | 28.166 | 4.9x | yes |
| tree predict (depth 8) | 10,000 | row-by-row traversal | 7.650 | 2.005 | 3.8x | yes |
| tree predict (depth 8) | 100,000 | row-by-row traversal | 71.922 | 25.921 | 2.8x | yes |
| streaming confusion matrix (k=5, chunks of 500) | 10,000 | dict counting | 3.130 | 1.295 | 2.4x | yes |
| streaming histogram (32 bins, chunks of 500) | 10,000 | bisect per value | 4.396 | 1.476 | 3.0x | yes |
| streaming confusion matrix (k=5, chunks of 500) | 100,000 | dict counting | 30.667 | 11.371 | 2.7x | yes |
| streaming histogram (32 bins, chunks of 500) | 100,000 | bisect per value | 42.493 | 12.100 | 3.5x | yes |

## buffer_size sweep

| buffer_size | chunks | first_scored_chunk | prequential_accuracy | mean_chunk_accuracy | worst_rolling_accuracy | n_retrains | total_retrain_s | mean_retrain_ms | peak_memory_kib |
|---|---|---|---|---|---|---|---|---|---|
| 100 | 120 | 1 | 0.7623 | 0.7623 | 0.652 | 120 | 0.4167 | 3.472 | 3.7 |
| 250 | 120 | 3 | 0.8095 | 0.8095 | 0.651 | 40 | 0.2856 | 7.14 | 17.3 |
| 500 | 120 | 5 | 0.8007 | 0.8007 | 0.58 | 24 | 0.2386 | 9.943 | 28.8 |
| 1000 | 120 | 10 | 0.7475 | 0.7475 | 0.333 | 12 | 0.209 | 17.414 | 58.1 |
| 2000 | 120 | 20 | 0.6204 | 0.6204 | 0.307 | 6 | 0.1879 | 31.322 | 112.9 |
| 4000 | 120 | 40 | 0.405 | 0.405 | 0.306 | 3 | 0.1448 | 48.255 | 222.9 |
