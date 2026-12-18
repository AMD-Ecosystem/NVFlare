General process
---------------

1. Fork <https://github.com/AMD-Ecosystem/nvflare> and follow the guidelines in the [upstream CONTRIBUTING file](https://github.com/NVIDIA/NVFlare/blob/main/CONTRIBUTING.md).
2. Make your changes on a topic branch.
3. Validate on at least one supported AMD Instinct™ GPU (see below), then open a PR.

AMD ROCm requirements for a contribution
----------------------------------------

* Validate on at least one supported AMD Instinct GPU (`gfx942` or `gfx950`).
* Run the documented test suite and ensure that your changes don't introduce any regressions.
* Confirm that the ROCm-specific changes still dispatch a real GPU op (a tiny matmul) on your AMD Instinct GPU.

Running tests
-------------

```bash
pytest tests/unit_test/fuel/utils/gpu_utils_test.py \
      tests/unit_test/app_common/resource_managers \
      tests/unit_test/app_common/resource_consumers
```
