General process
---------------

*Applies to: Linux*

1. Fork <https://github.com/AMD-Ecosystem/nvflare> and follow the upstream CONTRIBUTING.
2. Make your change on a topic branch.
3. Validate on at least one AMD Instinct GPU (see below), then open a PR.

AMD ROCm requirements for a contribution
----------------------------------------

* Validate on >= 1 Instinct GPU (gfx942 or gfx950).
* Run the documented test suite; do not regress it.
* Confirm the AMD/ROCm-specific changes still dispatch a real GPU op (a tiny matmul) on your Instinct GPU.

Running tests
-------------

```bash
pytest gpu_utils_test + app_common/resource_managers + resource_consumers (venv, pip install -e .)
```
