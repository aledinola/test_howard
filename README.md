# Howard VFI GPU Benchmark (MATLAB)

This repository benchmarks two versions of value function iteration (VFI) with Howard policy improvement for an Aiyagari-style problem on the GPU:

- `fun_vfi_howard_interp1.m`: uses `interp1` in Howard policy evaluation.
- `fun_vfi_howard_manual_precomp.m`: uses manual interpolation with precomputed indices/weights.

The main script, `main.m`, builds grids and parameters, moves data to GPU, runs warm-up calls, times both solvers with `gputimeit`, compares solution differences, and plots the policy function.

## Requirements

- MATLAB with Parallel Computing Toolbox (GPU support)
- [VFIToolkit-matlab](https://github.com/vfitoolkit/VFIToolkit-matlab) on your MATLAB path
- Project functions available on path:
  - `fun_vfi_howard_interp1.m`
  - `fun_vfi_howard_manual_precomp.m`
  - `Aiyagari1994_ReturnFn.m`
  - `veclinspace.m`

## Run

1. Open MATLAB in this folder.
2. Update the `addpath(...)` line in `main.m` if your VFIToolkit location differs.
3. Run:

```matlab
main
```

## What `main.m` reports

- GPU runtime of both methods (seconds)
- Speed ratio (`interp1/manual`)
- Max absolute difference between value/policy outputs
- A policy plot for low and high productivity states

## Notes

- Timing uses `gputimeit` (appropriate for GPU workloads).
- The script includes warm-up runs to reduce first-call/JIT timing bias.
