# DeepSeek-V4.1-Flash-1214 DS3: dual-socket 2+2 A100 fast profile

Standalone serving recipe for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
on one TP4 replica of four A100 80GB PCIe cards split across two CPU sockets (2+2), 1M-token context, Docker-based
serving. It is based on the upstream
[dsv41-flash-a100-recipe](https://github.com/darkmaniac7/dsv41-flash-a100-recipe) at v4.1 (commit `31e77faf`) and adds
the dual-socket profile, host-mapped collectives, short-prompt prefill CUDA graphs, NUMA pinning and automatic warm-up.

The full upstream recipe documentation (engine image, model/Engram preparation, OpenUncensored overlay, security
notes, single-root profiles, quality benchmarks and troubleshooting) is preserved in [README-upstream.md](README-upstream.md).
This README describes the DS3 profile and how to run it.

## What DS3 adds

1. **Dual-socket topology profile** (`PREFILL_PROFILE=ds2`, see [ds2/README.md](ds2/README.md)):
   - `serve.sh` detects a two-socket GPU layout from `nvidia-smi topo -m` (`SYS` cells between GPU rows) and refuses
     the single-root `pg1`/`x1` profiles there unless `ALLOW_DUAL_SOCKET_P2P=1` is set.
   - NCCL uses `NCCL_P2P_LEVEL=PHB` (P2P inside each socket pair, shared memory across sockets);
     `VLLM_DSV41_DUAL_SOCKET=1` and `ds2/out/dsv41_opt_profile.py` keep flat cross-socket P2P paths off.
2. **Host-mapped shared mailboxes** (`VLLM_DSV41_DUAL_SOCKET_HOST_MAILBOX=1`):
   - `all_reduce.py`, `all_gather.py` and `markov_symm.py` (in `ds2/`) and `dsv41_tree_runtime.py` (in `ds3/`) place
     their mailbox buffers in `/dev/shm` and register the mapped host memory with `cudaHostRegister` instead of using
     GPU symmetric memory. Mailboxes are per-rank 2 MiB-aligned slices.
3. **Host-memory collectives**:
   - TwoShot all-reduce: `VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=force`, `VLLM_DSV41_AMPERE_AR_HDB=0`,
     `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS=193`, `VLLM_DSV41_AMPERE_AR_ONESHOT_ROWS=2`;
   - Column gathers (Engram WKV and lm-head logits) on the host mailbox instead of NCCL SHM:
     `VLLM_DSV41_AMPERE_COLUMN_GATHER_MAX_ROW_BYTES=0`, `VLLM_DSV41_AMPERE_AG_MAX_ROWS=32`,
     `VLLM_DSV41_AMPERE_AG_MAX_BYTES=4194304`.
4. **Prefill CUDA graphs for short prompts** (`PREFILL_CUDAGRAPH=1`): `cudagraph_mode=FULL_AND_PIECEWISE` with
   capture sizes `[16,32,48,64,80,96,128,192,256]`, removing CPU launch overhead from short requests.
5. **NUMA pinning**: after `/health`, `serve.sh` pins each `VLLM::Worker_TP*` process to the CPU affinity of its
   GPU's NUMA node from `nvidia-smi topo -m`.
6. **Memory and warm-up**:
   - `RAM_TIER_GIB=0` leaves RAM for the 189 GiB Engram tables in the host page cache;
   - `serve.sh start` warms the Engram tables into page cache before `docker run`, waits for `/health`, warms the
     page cache again, runs `warm_pte.py` (one ~64K-token prefill to populate `/engram-shm` PTEs) and runs a final
     page-cache pass before writing the READY marker.
   - Startup inside Docker uses `--security-opt apparmor=unconfined` in `serve.sh` and in the native build
     containers (`*/native/build_native.sh`), which is required when running inside an unprivileged LXC container and
     is harmless on a normal Docker host.

The upstream v4.1 stack itself is included: sampled-only Tree-DSpark (`KS=5,7,9`), PLD `k=32`, static compressor
rings, `LMHEAD_INT8=both` defaults and hybrid Engram prefill/stability patches.

## Measured results

Single-stream benchmark on a dual-socket host, 2026-12-27. Environment: 4x NVIDIA A100 80GB PCIe (2 GPUs per socket),
dual-socket Xeon E5-2698 v4, 136 GiB memory available to the serving environment, 180 W power limit, SM clock locked at
1410 MHz, memory clock 1512 MHz, Engram tables on NVMe with page cache warm. Numbers are from
[`bench/bench_compare.py`](bench/bench_compare.py); raw output is in
[`ds3/bench/results-20261227.txt`](ds3/bench/results-20261227.txt).

| Test | DS3 (this repository) |
|---|---:|
| decode1 (200 tokens), 3 runs | **222.5 tok/s** mean (221.4-224.7) |
| decode2 (250 tokens), 3 runs | **226.3 tok/s** mean (209.2-247.2) |
| seeded 250/300-token runs, T=0.2, 9 runs | **229.1 tok/s** mean, median 230.5, min 218.9, max 240.7; **9/9 > 200** |
| T=1.0, 300 tokens, 4 runs | **209.8 tok/s** mean (199.5-218.5) |
| greedy code, 300 tokens | **355.5 tok/s** |
| prefill 2540 tokens (warm) | **12,660 tok/s** (cold 5,268 tok/s) |
| startup | `/health` about 5 min 20 s; READY about 7 min 50 s including warm passes |
| 64K PTE warm-up | HTTP 200, 72,007 prompt tokens, 12.63 s (5,700 tok/s) |

Reference profiles measured in the same series on the same hardware (not part of this repository):

| Profile | decode1 | decode2 | seeded T=0.2 mean | T=1.0 | greedy code | prefill warm |
|---|---:|---:|---:|---:|---:|---:|
| safe v3 stock | 151.5 | 150.2 | 156.3 | 147.2 | 208.8 | 8,138 tok/s |
| DS2 v3 host-mailbox | 172.1 | 172.0 | 183.9 | 177.6 | 285.9 | 8,837 tok/s |
| **DS3 v4.1 host-mailbox + prefill CG** | **222.5** | **226.3** | **229.1** | **209.8** | **355.5** | **12,660 tok/s** |

These numbers are not directly comparable to the upstream README's tables: the upstream measurements used 300 W
cards with overclocked HBM/core on a single-root EPYC platform, while DS3 was measured at 180 W with stock memory
clock and SM locked at 1410 MHz on a dual-socket platform.

## Quick start

```bash
git clone https://github.com/MOPO3KO/dsv41-flash-a100-recipe-ds3.git
cd dsv41-flash-a100-recipe-ds3
cp serve.env.example serve.env    # edit MODEL_DIR, ENGRAM_DIR, R1_PORT, etc.

./build_engine_patches.sh         # builds f4, m16, pg1, v3, cherry, v4
./build_engine_patches.sh ds2     # builds the dual-socket patch set

./serve.sh dry-run r1             # validate settings and show the docker command
./serve.sh start r1               # start on port 8001, with automatic warm-up
./serve.sh status r1
./serve.sh stop r1
```

Useful environment settings from `serve.env.example`:

- `PREFILL_PROFILE=ds2`, `SPEC_PROFILE=v4`, `CHERRY_PROFILE=auto` - DS3 engine stack;
- `PREFILL_CUDAGRAPH=1` - short-prompt prefill CUDA graphs;
- `EXTRA_ENV` - host-mailbox, TwoShot, column-gather and NCCL flags (copied verbatim in `serve.env.example`);
- `PUBLISH_ADDR=127.0.0.1` by default. For a network-reachable address set `API_KEY_FILE` to a file containing an API
  key (or set `ALLOW_NO_AUTH=1` only on an isolated test network);
- `WARM_PTE=1` - automatic 64K PTE warm-up. Keep it on for DS3; on the safe v3-stock profile without PG1 headroom the
  72K prefill can exhaust 80 GB VRAM, so set `WARM_PTE=0` there.

Warm-up details: `./serve.sh start r1` performs the complete sequence automatically. The first `/health` takes about
5 minutes because the engine loads the checkpoint; then `serve.sh` runs the two page-cache passes and the 64K PTE
warm-up before marking the replica READY. `python3 warm_pte.py HOST PORT SERVED_MODEL_NAME` can also be run manually
against an already healthy server.

## Repository layout

| Path | Contents |
|---|---|
| `serve.sh`, `serve.env.example`, `warm_pte.py` | launcher, example configuration, 64K PTE warm-up script |
| `ds2/` | dual-socket topology guard and host-mapped collective patches (`MANIFEST`, `diffs/`, `README.md`) |
| `ds3/` | Tree-DSpark host-mailbox diff and DS3 benchmark output (`diffs/`, `bench/`, `README.md`) |
| `bench/` | upstream benchmark notes and `bench_compare.py` used for the table above |
| `v4/`, `v3/`, `cherry/`, `f4/`, `m16/`, `pg1/` | upstream engine patch sets with native sources and MANIFESTs |
| `README-upstream.md` | full upstream recipe documentation |
| `LICENSE`, `NOTICE` | Apache-2.0 license and attribution notices |

## Requirements and notes

- 4x A100 80GB PCIe (SM80) GPUs in a 2+2 dual-socket layout, Docker with NVIDIA Container Toolkit, Python 3, `curl`.
- Engine image `dsv41-sm80-hostkv:d79c4c9` built from
  [domrockt/dsv41-sm80-hostkv](https://github.com/domrockt/dsv41-sm80-hostkv) at commit `d79c4c9`; see
  [README-upstream.md](README-upstream.md) for image and model setup.
- Checkpoint plus ~189 GiB Engram tables on NVMe; plan at least 136 GiB RAM available to the serving environment for
  page cache (measured), more RAM keeps more of the Engram tables cached.
- `build_engine_patches.sh` reads originals from the engine image and compiles native extensions in a CPU-only
  container; resulting `*/out/` directories are gitignored and must be built on the target image.
- The recipe does not include model weights. Model and overlay licenses and attribution are listed in
  [NOTICE](NOTICE) and [LICENSE](LICENSE); the upstream base recipe is by `darkmaniac7`.
