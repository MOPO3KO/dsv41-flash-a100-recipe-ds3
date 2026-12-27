# DS3 overlay: Tree-DSpark host mailbox and benchmark notes

This directory contains the DS3-specific additions on top of the upstream v4.1 recipe and the DS2 profile:

- `diffs/tree_runtime.host_mailbox.diff` - replaces the Tree-DSpark symmetric-memory mailbox with a
  `/dev/shm/dsv41_ds2_tree_mailbox` host-mapped shared mailbox when
  `VLLM_DSV41_DUAL_SOCKET_HOST_MAILBOX=1`. Each TP rank owns a 2 MiB-aligned slice; rank 0 creates the file
  in `/dev/shm` inside the container, every rank maps it and registers it with `cudaHostRegister`, and the
  existing Lamport exchange protocol uses those host pointers. Without the flag the upstream symmetric-memory
  path is used unchanged.
- `diffs/v4_extra_MANIFEST` - the updated `v4/extra/MANIFEST` checksums for the patched
  `v4/extra/dsv41_tree_runtime.py` and the unchanged `v4/extra/dsv41_pld.py`. The actual file used by
  `build_engine_patches.sh` is `v4/extra/MANIFEST` in the parent directory.
- `bench/results-20261227.txt` - raw results of the common single-stream benchmark on the DS3 profile.

The rest of the DS3 configuration lives in `serve.sh` and `serve.env.example`:

1. `SPEC_PROFILE=v4`, `PREFILL_PROFILE=ds2`, `CHERRY_PROFILE=auto` - upstream v4.1 stack (sampled-only
   Tree-DSpark, PLD `k=32`, static compressor rings) on the dual-socket profile.
2. Host-mapped mailboxes for `all_reduce.py`, `all_gather.py`, `markov_symm.py` (DS2) and Tree-DSpark (DS3).
3. TwoShot host-memory all-reduce: `VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=force`,
   `VLLM_DSV41_AMPERE_AR_HDB=0`, `VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS=193`,
   `VLLM_DSV41_AMPERE_AR_ONESHOT_ROWS=2`.
4. Column gathers on the host mailbox: `VLLM_DSV41_AMPERE_COLUMN_GATHER_MAX_ROW_BYTES=0`,
   `VLLM_DSV41_AMPERE_AG_MAX_ROWS=32`, `VLLM_DSV41_AMPERE_AG_MAX_BYTES=4194304`.
   This moves the 12.8 KB Engram WKV and 64.6 KB lm-head logits gathers from NCCL SHM to the host-mapped
   `AmpereAllGather`.
5. Prefill CUDA graphs for short prompts: `PREFILL_CUDAGRAPH=1` selects `cudagraph_mode=FULL_AND_PIECEWISE`
   and capture sizes `[16,32,48,64,80,96,128,192,256]`, removing CPU launch overhead from short requests.
6. NUMA pinning: after `/health`, `serve.sh` pins each `VLLM::Worker_TP*` process to the CPU affinity of its
   GPU's NUMA node (from `nvidia-smi topo -m`).
7. Automatic warm-up: `serve.sh start` reads the Engram tables into page cache before `docker run`, waits for
   `/health`, runs a second page-cache pass, runs `warm_pte.py` (one ~64K-token prefill), and runs a final
   page-cache pass before writing the READY marker. `RAM_TIER_GIB=0` leaves host RAM for the page cache.

The measured DS3 results and hardware conditions are in the top-level [README](../README.md); the raw
benchmark output is in `bench/results-20261227.txt`.
