# DS2 profile: dual-socket 2+2 topology guard and host-mapped collectives

`PREFILL_PROFILE=ds2` is the dual-socket profile of the recipe. It is additive:
the single-root profiles (`pg1`, `x1`, `stock`) remain available.

## What it does

- `serve.sh` detects a two-socket GPU topology from `nvidia-smi topo -m`: any `SYS` cell between GPU rows means the
  4-GPU set spans both sockets. `TOPOLOGY_PROFILE=auto` (default) selects `dual-socket` there.
- On a dual-socket host it refuses `PREFILL_PROFILE=pg1` / `x1` unless `ALLOW_DUAL_SOCKET_P2P=1` is set:
  `NCCL_P2P_LEVEL=SYS` makes a 4-GPU BAR1 P2P ring through QPI collapse (about 25 ms for a 4 MiB all-reduce
  instead of under 1 ms through host shared memory).
- `ds2` sets:
  - `NCCL_P2P_LEVEL=PHB` - NCCL uses P2P only inside each socket pair and SHM across sockets;
  - `NCCL_PROTO=Simple NCCL_MAX_NCHANNELS=4 VLLM_DSV41_ENGRAM_HOSTFUNC_THREADS=16`;
  - `VLLM_DSV41_DUAL_SOCKET=1` and zeroes `VLLM_DSV41_AMPERE_PCIE_COLLECTIVES`,
    `VLLM_DSV41_MARKOV_SYMM_MEM`, `VLLM_DSV41_PREFILL_DMA_RING`, `VLLM_DSV41_PREFILL_ROW_SHARD` -
    the engine's flat cross-socket P2P paths stay off;
  - mounts `ds2/out/dsv41_opt_profile.py`, which enforces the same guard in
    `vllm.dsv41_opt_profile.apply()` when `VLLM_DSV41_DUAL_SOCKET=1`.

## Host-mapped shared mailbox mode

On a dual-socket Xeon E5 v4 host, GPU-to-GPU BAR1 stores across sockets are slow, while pinned host memory
(`cudaHostRegister` on a `/dev/shm` mmap) is reachable from every rank. With
`VLLM_DSV41_DUAL_SOCKET_HOST_MAILBOX=1` the custom collectives use per-rank 2 MiB-aligned slices in shared host
memory instead of `torch.distributed._symmetric_memory` GPU mailboxes:

- `all_reduce.py`: `AmpereAllReduce` mailbox in `/dev/shm/dsv41_ds2_ampere_mailbox`;
- `all_gather.py`: `AmpereAllGather` mailboxes in `/dev/shm/dsv41_ds2_ag_*`;
- `markov_symm.py`: `MarkovSymmExchange` mailbox in `/dev/shm/dsv41_ds2_markov_20_0`;
- Tree-DSpark (DS3 overlay): `/dev/shm/dsv41_ds2_tree_mailbox`.

`NCCL_P2P_DISABLE=1` keeps the remaining NCCL collectives on host shared memory. The host-mailbox path is
enabled by the DS3 `EXTRA_ENV` in `serve.env.example`; without that flag DS2 is a topology-safe baseline.

## Build and run

```bash
./build_engine_patches.sh ds2
./serve.sh start r1
```

`serve.env.example` already selects `PREFILL_PROFILE=ds2` and includes the DS3 host-mailbox flags.

## Measured reference result

On a dual-socket Xeon E5-2698 v4 (2+2 A100 80GB PCIe), 180 W power limit, SM 1410 MHz, 136 GiB memory,
the DS2 v3 host-mailbox profile (with the DS3 flags) averaged 172.1 tok/s on the 200-token decode test
and 172.0 tok/s on the 250-token decode test; see the top-level [README](../README.md) for the full
comparison table. The DS3 profile (`SPEC_PROFILE=v4`, host mailbox, prefill CUDA graphs) is the faster
configuration on the same hardware.
