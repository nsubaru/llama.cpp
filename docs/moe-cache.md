# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`, but not when they are mmap'd (the default). The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. With fixed admission, the device uploads every miss until the cache is full. The best share depends on the machine, the model and the cache size.

## Adaptive cache admission

An application can call `llama_set_moe_cache_adaptive_admission(true)` to change admission at the next target graph. The setting defaults to off and requires a positive CPU miss share. With adaptive admission enabled, the fixed CPU share remains the normal budget once the cache fills. Additional low-reuse misses can run on the CPU during warm-up and after the cache fills, up to three quarters of each lookup's misses rounded up. The policy uses ClassLRU's decayed frequency and raises the admission cutoff when the next eviction victim has stronger reuse. It reuses the existing CPU route and GPU slots, so switching the policy preserves live context state and cache memory reservations.

## CPU expert groups

An application can call `ggml_cpu_set_moe_expert_groups(true)` to schedule CPU-resident experts and CPU-served cache misses in two last-level-cache domains on Windows. The setting defaults to off. llama.cpp snapshots it before each target graph, so an application can change it while the context remains loaded. Use a strict threadpool mask covering both L3 domains for generation and batch work. Each domain pulls row chunks from its local queue and can take queued chunks from the other domain when its queue is exhausted. Small target batches of fewer than eight positions use this path while the GPU works on its experts. Other batches and threadpool layouts use the ordinary kernels.

## Picking the arguments

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.
