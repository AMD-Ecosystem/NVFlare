.. SPDX-FileCopyrightText: Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. meta::
   :description: NVFlare on ROCm is a framework-transparent enablement of the upstream project on PyTorch for ROCm for AMD Instinct GPUs.
   :keywords: ROCm-LS, life sciences, NVFlare on ROCm installation, install NVFlare for AMD ROCm

.. _installing-nvflare:

*****************************
Installing NVFlare on ROCm
*****************************

To install NVFlare on ROCm, you have the following options:

- :ref:`Build from source <nvflare-source-install>` (recommended)
- :ref:`Install using package manager <nvflare-package-install>`

Both options install into the same virtual environment and share the setup in
:ref:`Setting up the environment <nvflare-env-setup>`. These steps run directly on the GPU host;
no container is required.

System requirements
===================

.. list-table::
   :header-rows: 1

   * - ROCm version
     - Ubuntu and Python version
     - AMD Instinct GPU
     - PyTorch for ROCm version
   * - 10.0.0
     - | Ubuntu 24.04 (Python 3.12) or 
       | Ubuntu 26.04 (Python 3.14)
     - MI300X or MI355X
     - 2.13.0

For the complete list of dependencies, see the ``setup.cfg`` file.

Preflight checks
================

These two checks require no installation. Complete them before :ref:`Setting up the environment <nvflare-env-setup>`, which downloads roughly 12 GB.

1. Check that an AMD GPU is present and that ``rocm-smi`` is reachable:

   .. code-block:: bash

      command -v rocm-smi >/dev/null && rocm-smi --showid --csv 2>/dev/null || echo "no rocm-smi on PATH"

   .. code-block:: none

      device,Device Name,Device ID,Device Rev,Subsystem ID,GUID
      card0,AMD Instinct MI300X,0x74a1,0x00,0x74a1,23018

   NVFlare enumerates AMD GPUs by running the ``rocm-smi`` *executable*, not through a Python
   binding, so it must be resolvable on ``PATH`` at the time NVFlare runs. A host without a system-level ``rocm-smi`` is not blocked: step 3 of :ref:`Setting up the environment <nvflare-env-setup>` installs ``rocm-smi`` into the virtual environment as part of the ROCm SDK wheels. What matters is that ``rocm-smi`` (or ``amd-smi``) is available from one source or the other before you rely on GPU-aware scheduling: see
   :ref:`Confirm NVFlare discovers the AMD GPU <nvflare-confirm-gpu>`.

2. Check that the target filesystem has room:

   .. code-block:: bash

      df -h ~

   The environment grows to roughly 12 GB once the ROCm SDK, PyTorch, and NVFlare are installed.

.. _nvflare-env-setup:

Setting up the environment
==========================

The ROCm runtime that PyTorch uses is installed from Python wheels into the virtual environment,
so the host does **not** need a system ROCm tree. A host that already has ``/opt/rocm`` is fine;
the steps below bind PyTorch to the wheel-installed SDK instead, and
:ref:`Verify installation <nvflare-verify>` checks that this actually happened.

1. Install the system dependencies.

   .. code-block:: bash

      sudo apt-get update && \
      sudo apt-get install -y --no-install-recommends \
        python3-venv python3-pip python3-dev \
        build-essential git \
        libgomp1 libstdc++-13-dev

2. Create and activate the virtual environment.

   .. code-block:: bash

      python3 -m venv ~/nvflare-rocm-venv
      source ~/nvflare-rocm-venv/bin/activate
      pip install --upgrade pip

3. Install PyTorch for ROCm.

   .. code-block:: bash

      pip install \
          --index-url https://stable.repo.amd.com/rocm/whl-next/ \
          "rocm[libraries,devel,device-gfx942,device-gfx950]==10.0.*" \
          "torch[device-gfx942,device-gfx950]" \
          "torchvision[device-gfx942,device-gfx950]"

      rocm-sdk init

   This downloads roughly 12 GB and takes about 3 minutes on the validation host. ``pip`` prints
   nothing at all while it resolves the dependency set, which can last a couple of minutes; that
   silence is normal, not a hang.

   .. note::

      The ``devel`` extra is required. Without it PyTorch silently falls back to whatever
      ``/opt/rocm`` the host carries; the install succeeds, every metadata check passes, and the
      *first kernel launch* fails with ``hipErrorInvalidImage``. See
      :ref:`Verify installation <nvflare-verify>`.

4. Create an environment file next to the venv and source it.

   NVFlare and PyTorch need several variables set in every shell that runs them. Keeping them in
   one file avoids manually re-exporting them:

   .. code-block:: bash

      cat > "$VIRTUAL_ENV/rocm-env.sh" <<'EOF'
      # Source this after activating the venv: source "$VIRTUAL_ENV/rocm-env.sh"
      ROCM_PATH="$(rocm-sdk path --root)"; export ROCM_PATH
      export ROCM_HOME="$ROCM_PATH"
      ROCM_LIBRARIES_PATH="$(python3 -c 'import _rocm_sdk_libraries, os; print(os.path.dirname(_rocm_sdk_libraries.__file__))')"
      export ROCM_LIBRARIES_PATH
      export PATH="$ROCM_PATH/bin:$PATH"
      export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib:$ROCM_PATH/lib/llvm/lib:$ROCM_LIBRARIES_PATH/lib:$LD_LIBRARY_PATH"
      export AMDGPU_TARGETS="gfx942"
      export OMP_NUM_THREADS=1
      EOF

      source "$VIRTUAL_ENV/rocm-env.sh"

   Source it in every new shell, after activating the venv:

   .. code-block:: bash

      source ~/nvflare-rocm-venv/bin/activate
      source "$VIRTUAL_ENV/rocm-env.sh"

   .. note::

      - For MI300X, set ``AMDGPU_TARGETS=gfx942``. For MI355X, set ``AMDGPU_TARGETS=gfx950``.
        Confirm the value against your own card with
        ``python -c "import torch; print(torch.cuda.get_device_properties(0).gcnArchName)"``
        rather than inferring it from the marketing name. Set ``OMP_NUM_THREADS=1`` to suppress
        OpenMP warnings during setup.

      - ``ROCM_PATH`` must be the *devel* root that ``rocm-sdk path --root`` prints
        (``.../site-packages/_rocm_sdk_devel``), not ``_rocm_sdk_core``. Both roots exist in the
        venv; only the devel root carries the headers, the unversioned library symlinks, and the
        full ``bin/`` the ROCm tools expect.

        NVFlare's GPU discovery needs a ``rocm-smi`` on ``PATH``, but it does not depend on this
        export: the ``rocm-sdk-core`` wheel installs a ``rocm-smi`` console script into
        ``<venv>/bin``, so activating the venv is already enough. A system ``rocm-smi`` or ``amd-smi`` from a host
        ROCm install satisfies the requirement too. Whichever provides it, confirm it before relying
        on GPU-aware scheduling. See :ref:`Confirm NVFlare discovers the AMD GPU <nvflare-confirm-gpu>`.

5. Confirm the GPUs are visible to PyTorch before installing NVFlare.

   .. code-block:: bash

      python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"

   .. note::

      PyTorch for ROCm exposes AMD GPUs through the ``cuda`` device namespace. ``torch.cuda.is_available()`` returning ``True`` means PyTorch sees the AMD GPU through HIP/ROCm. No code change is needed in NVFlare jobs: ``torch.device("cuda")`` in client training code works unchanged on AMD hardware.

.. _nvflare-source-install:

Building from source
====================

NVFlare is a pure Python package, so the source build compiles no device code and needs no ROCm
toolchain; the ROCm dependency stays entirely in the ML framework. Build from source when you
need to modify the fork itself. For a plain install, the AMD-published wheel described under
:ref:`Installing using package manager <nvflare-package-install>` carries the same ``rocm-smi``
GPU discovery and is the recommended path.

1. Clone NVFlare on ROCm repository.

   .. code-block:: bash

      git clone --branch amd-develop https://github.com/AMD-Ecosystem/nvflare.git
      cd nvflare

2. Install build dependencies and build a wheel.

   .. code-block:: bash

      pip install build

      NVFL_RELEASE=1 python3 -m build --wheel
      pip install dist/nvflare-*.whl

   The wheel file is generated under the ``dist`` directory. The build takes about 20 seconds;
   installing it and its dependencies takes about another 30 seconds.

   .. note::

      - ``NVFL_RELEASE=1`` selects the package name ``nvflare``. Without it, ``setup.py`` builds
        the same code under the name ``nvflare-nightly``, which installs alongside rather than over
        an existing ``nvflare``.

      - The built version string looks like ``0+untagged.3327.ge19c02c`` because the fork carries
        no release tags for Versioneer to describe. The package contents are unaffected, but
        ``nvflare --version`` cannot be used to infer the upstream release the fork is based on.
        Use ``git log`` for that.

      - ``pip install -e .`` works too and is convenient while modifying NVFlare itself. Note that
        Python running with the repository root as the working directory imports the local
        ``nvflare/`` source tree regardless of what is installed, which is a common source of
        confusion when verifying a wheel. Run verification commands from another directory.

3. **Optional:** Install optional dependencies based on the workload.

   Name the built wheel, not ``nvflare``, so that pip resolves the extras against your source
   build instead of pulling the upstream package from PyPI over it:

   .. code-block:: bash

      # Homomorphic encryption / private set intersection
      pip install "$(ls dist/nvflare-*.whl)[HE,PSI]"

      # Experiment tracking (MLflow, Weights & Biases, TensorBoard)
      pip install "$(ls dist/nvflare-*.whl)[TRACKING]"

   .. note::

      Do not install the ``PT``, ``SKLEARN``, or ``app_opt`` extras before PyTorch for ROCm. The
      ``PT`` extra lists ``torch`` and ``torchvision`` without an index pin, so on a machine that
      does not already have them pip resolves them from PyPI. On the validation host, ``pip install "nvflare[PT]"`` into a clean environment resolved ``torch 2.14.1`` plus ``nvidia-cublas``, ``nvidia-cudnn-cu13``, and the rest of the CUDA runtime—none of which can see the AMD GPU. Installing the same extras after step 3 of :ref:`Setting up the environment <nvflare-env-setup>` instead resolves against the ROCm build already present, so it changes nothing.

.. _nvflare-package-install:

Installing using package manager
=================================

NVFlare publishes to PyPI, and AMD publishes a second wheel on top of it. Two package-manager options are available below: an AMD-published wheel with ROCm-aware GPU discovery (recommended), or the plain upstream PyPI wheel, which has none. For a build-from-source alternative, see :ref:`Building from source <nvflare-source-install>`.

**Install from AMD PyPI (recommended)**

The AMD index serves the ``nvflare`` wheel but not its dependencies, so install the dependency
closure from upstream PyPI at the matching version first, then install the AMD wheel over it:

.. code-block:: bash

   pip install nvflare==2.8.1

   pip install --no-deps --force-reinstall nvflare \
       --index-url https://stable.repo.amd.com/rocm/whl-next/ \
       --extra-index-url=https://pypi.amd.com/rocm-10.0.0/simple/

.. note::

   Both steps are required:

   - ``--no-deps`` alone leaves NVFlare unimportable. ``nvflare --version`` then exits 1 with
     ``ModuleNotFoundError: No module named 'msgpack'``.
   - Dropping ``--no-deps`` fails to resolve, because neither AMD index serves the dependencies
     (``Could not find a version that satisfies the requirement cryptography>=45.0.0``).
   - Adding ``https://pypi.org/simple`` as a third index is not a fix either. Upstream publishes
     newer NVFlare releases than this one, so `pip` would resolve ``nvflare`` itself from upstream
     and silently drop the AMD build along with its GPU discovery.

   Pinning step 1 and passing ``--no-deps --force-reinstall`` in step 2 keeps the AMD wheel in
   place while its dependencies come from upstream.

This wheel includes the ROCm discovery fallback in ``nvflare/fuel/utils/gpu_utils.py``, so
``get_host_gpu_ids()`` and ``get_host_gpu_memory_total()`` correctly enumerate AMD GPUs via
``rocm-smi`` (preferred) or the ``amd-smi`` fallback, and ``GPUResourceManager``,
``nvflare simulator --gpu``, and ``nvflare poc start -gpu`` all work as expected.

**Upstream PyPI (no AMD GPU discovery)**

.. code-block:: bash

   pip install nvflare

The upstream wheel has no AMD GPU discovery. ``nvflare/fuel/utils/gpu_utils.py`` on PyPI (checked
against ``nvflare 2.8.1``) queries ``nvidia-smi`` only, so on an AMD host ``get_host_gpu_ids()``
and ``get_host_gpu_memory_total()`` both return ``[]``. The consequences vary: some fail immediately with a clear error, others fail silently and surface only later:

- ``GPUResourceManager``, used by POC mode and provisioned deployments, raises
  ``ValueError: num_of_gpus specified (1) exceeds available GPUs: 0.``
- ``nvflare simulator --gpu <ids>`` *skips* its validation when the host GPU list is empty, so a
  wrong GPU ID is accepted and surfaces much later as
  ``RuntimeError: No CUDA GPUs are available`` inside the clients.
- ``nvflare poc start -gpu <ids>`` has no host list to validate against, so
  ``client_gpu_assignments()`` cannot map clients onto GPUs.

Training itself is unaffected: PyTorch locates the GPU independently of NVFlare, so client code
that calls ``torch.device("cuda")`` still trains on the AMD GPU. Only NVFlare's GPU-aware
*scheduling* degrades.

Use AMD PyPI above, or :ref:`Building from source <nvflare-source-install>`, for the AMD-enabled
discovery path.

.. _nvflare-verify:

Verify installation
===================

Run these checks in a shell with the venv activated and ``rocm-env.sh`` sourced, from a directory
other than the NVFlare source tree.

.. code-block:: bash

   nvflare --version

Installed from AMD PyPI, this reports the release version:

.. code-block:: none

   NVFlare version is 2.8.1

A source build reports a PEP 440 local version rather than the bare release
version: ``amd-develop`` sits a few commits past the ``2.8.1`` tag, so
Versioneer appends the distance and commit hash.

.. code-block:: text

   NVFlare version is 2.8.1+6.gfae61ddc

The suffix tracks the branch tip and will differ from the value shown here.

.. code-block:: python

   import torch
   import nvflare

   print(f"NVFlare package: {nvflare.__file__}")
   print(f"PyTorch version: {torch.__version__}")
   print(f"ROCm available: {torch.version.hip is not None}")
   print(f"GPU available: {torch.cuda.is_available()}")
   if torch.cuda.is_available():
       print(f"GPU: {torch.cuda.get_device_name(0)}")

   # Launch an actual kernel. The checks above only read metadata and are all
   # true even when PyTorch has fallen back to a mismatched system ROCm
   # runtime -- that fails here with ``hipErrorInvalidImage``.
   x = torch.arange(1024, dtype=torch.float32, device="cuda")
   assert (x * 2.0 + 1.0).sum().item() == 1048576.0
   print("Kernel launch: OK")

.. code-block:: none

   NVFlare package: /home/<user>/nvflare-rocm-venv/lib/python3.12/site-packages/nvflare/__init__.py
   PyTorch version: 2.13.0+rocm10.0.0
   ROCm available: True
   GPU available: True
   GPU: AMD Instinct MI300X
   Kernel launch: OK

.. note::

   PyTorch must load its HIP runtime from the ``rocm`` wheels installed in step 3 of
   :ref:`Setting up the environment <nvflare-env-setup>`, not from a system ROCm tree. An
   incomplete SDK install—most often omitting ``devel`` from the ``rocm[...]`` extras—leaves
   PyTorch to fall back to whatever ``/opt/rocm`` the host happens to carry. The fallback installs
   cleanly, reports ``ROCm available: True``, lists the right architecture in
   ``torch.cuda.get_arch_list()``, and then fails on the *first kernel launch* with
   ``hipErrorInvalidImage``. Confirm the SDK is complete and that PyTorch binds to it:

   .. code-block:: bash

      rocm-sdk path --root
      ldd "$(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))')/lib/libtorch_hip.so" \
          | grep amdhip

   ``rocm-sdk path --root`` must print a ``_rocm_sdk_devel`` path rather than an error, and
   ``libamdhip64.so`` must resolve underneath it:

   .. code-block:: none

      libamdhip64.so.7 => .../site-packages/_rocm_sdk_devel/lib/libamdhip64.so.7

   A resolution to ``/opt/rocm*`` means the fallback has occurred. Reinstall with the ``devel``
   extra from step 3 and re-source ``rocm-env.sh``.

   Note that ``torch.__version__`` reports the *SDK* version it was built against
   (``2.13.0+rocm10.0.0``) while ``torch.version.hip`` reports the HIP runtime version
   (``7.15.26333``). The two are numbered independently; a difference between them is not a
   mismatch and is not worth acting on.

.. _nvflare-confirm-gpu:

Confirm NVFlare discovers the AMD GPU
======================================

The checks above confirm that *PyTorch* can reach the GPU. NVFlare's GPU discovery is a separate
code path: it runs the ``rocm-smi`` executable and parses its CSV output, which is how
``nvflare simulator --gpu``, ``nvflare poc start -gpu``, and ``GPUResourceManager`` learn which GPUs
exist and how much VRAM each has. Run the following checks:

.. code-block:: python

   from nvflare.fuel.utils import gpu_utils as g

   print("has_nvidia_smi:", g.has_nvidia_smi())
   print("has_rocm_smi:  ", g.has_rocm_smi())
   print("GPU ids:       ", g.get_host_gpu_ids())
   print("VRAM total MiB:", g.get_host_gpu_memory_total())
   print("VRAM free MiB: ", g.get_host_gpu_memory_free())

On an MI300X, this prints:

.. code-block:: none

   has_nvidia_smi: False
   has_rocm_smi:   True
   GPU ids:        [0]
   VRAM total MiB: [196592]
   VRAM free MiB:  [196308]

Then confirm that ``GPUResourceManager``—the scheduler component used by production-mode and POC deployments—accepts the discovered GPUs:

.. code-block:: bash

   python3 -c "
   from nvflare.app_common.resource_managers.gpu_resource_manager import GPUResourceManager
   GPUResourceManager(num_of_gpus=1, mem_per_gpu_in_GiB=16)
   print('GPUResourceManager: OK')"

An empty ``GPU ids`` list means ``rocm-smi`` (or ``amd-smi``) is not on ``PATH`` or you are running the upstream
wheel. See :ref:`Troubleshooting NVFlare <nvflare-troubleshooting>`.

.. note::

   - The AMD NVFlare fork includes unit tests for AMD GPU discovery. Run these tests from the cloned source repository:

     .. code-block:: bash

        pip install pytest
        python3 -m pytest tests/unit_test/fuel/utils/gpu_utils_test.py -q

     .. code-block:: none

        34 passed in 0.45s

   - To validate that NVFlare actually runs a federation on the AMD GPU, see
     :doc:`/how-to/running-nvflare`. To troubleshoot installation or GPU discovery issues, see
     :doc:`/how-to/troubleshooting`.
