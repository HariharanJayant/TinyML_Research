# Additional measurements

Files behind Tables 2 to 6, Figure 1 and Appendix B of the revised manuscript. `run_experiment.py` is unchanged and still produces Table 1.

| File | Purpose |
| :--- | :--- |
| `run_extended.py` | Network sizes, per-tensor INT8, per-layer sparsity, repeated x86 latency |
| `make_figure.py` | Figure 1 |
| `results_extended.json` | All raw results of the additional measurements |
| `analyzer_output.txt` | TensorFlow Lite Model Analyzer output |

`run_extended.py` creates an `extended/` folder when it runs, with one JSON file for each step and the exported models of each network size. That folder is not included in this repository.

## Run

```bash
pip install -r requirements.txt matplotlib
TF_USE_LEGACY_KERAS=1 python run_experiment.py
python run_extended.py single
for s in "6 4" "12 8" "24 16" "48 32" "96 64"; do python run_extended.py sweep $s; done
python run_extended.py sizes
python run_extended.py latency
python run_extended.py latency_sweep
```

`python run_extended.py merge` collects the files in `extended/` into `results_extended.json`, and `python make_figure.py` draws Figure 1. Keep a copy of `results_extended.json` before you run `merge`: it overwrites the file, and the emulated Cortex-M results would be lost.

## Emulated Cortex-M cores

The test program for the emulated Cortex-M3 and Cortex-M4F cores is not included in this repository, so Table 6 cannot be reproduced from these files alone. The raw results are in `results_extended.json` under `cortex_m_emulated`. The measurements used QEMU and tflite-micro (commit `0afb6241d6e1e08e2f09efc4db2ba9eda538794c`) with the CMSIS-NN kernels. The library was built with:

```bash
cd tflite-micro
for a in cortex-m3 cortex-m4+fp; do
  make -j2 -f tensorflow/lite/micro/tools/make/Makefile TARGET=cortex_m_generic TARGET_ARCH=$a \
    OPTIMIZED_KERNEL_DIR=cmsis_nn TARGET_TOOLCHAIN_ROOT=/usr/bin/ BUILD_TYPE=release microlite
done
```

The results from the emulator are memory use and executed instructions. They are not latencies and say nothing about power consumption.
