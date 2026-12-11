.. SPDX-FileCopyrightText: Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. meta::
   :description: Troubleshooting NVFlare on ROCm: GPU discovery failures, kernel launch errors, scheduler issues, and more.
   :keywords: ROCm-LS, life sciences, NVFlare on ROCm troubleshooting, NVFlare AMD GPU errors

.. _nvflare-troubleshooting:

***************************
Troubleshooting NVFlare
***************************

Each of the following entries describes an issue and its fix. For issues where NVFlare cannot see
the AMD GPU, start with the GPU discovery section.

GPU discovery
=============

**Issue:** ``get_host_gpu_ids()`` returns ``[]`` on a host with AMD GPUs.

**Fix:** Two distinct causes, each fixed differently:

1. ``rocm-smi`` is not on ``PATH``. Check with ``command -v rocm-smi``, then activate the venv
   or install the host ROCm tools.
2. You are running the upstream PyPI wheel, which queries ``nvidia-smi`` only. Confirm with
   ``python3 -c "from nvflare.fuel.utils import gpu_utils as g; print(hasattr(g, 'has_rocm_smi'))"``.
   A ``False`` means the AMD discovery code is absent. See
   :ref:`Building from source <nvflare-source-install>`.

----

**Issue:** ``RuntimeError: rocm-smi VRAM 'used' column not found in header``

**Fix:** The VRAM used column was absent from ``rocm-smi`` output on that node. Check whether your
build carries the fix:

.. code-block:: bash

   python3 -c "
   import inspect
   from nvflare.fuel.utils import gpu_utils as g
   print('fixed' if 'required' in inspect.signature(g._rocm_mem_col).parameters else 'needs upgrade')
   "

----

**Issue:** ``ERROR - These GPUs are not available: ['1']``

**Fix:** The simulator validated ``--gpu`` against the GPU IDs ``rocm-smi`` reported and your
request was not a subset. List the real IDs with ``rocm-smi --showid --csv``.

----

**Issue:** ``RuntimeError: No CUDA GPUs are available`` in the client logs

**Fix:** The client process was handed a ``CUDA_VISIBLE_DEVICES`` value that matches no device.
Fix GPU discovery first (``rocm-smi --showid --csv``), then pass an ID from that list.

----

**Issue:** A run succeeds but the GPU stays idle.

**Fix:** Two distinct causes, each fixed differently:

- The job selected a CPU-only code path. ``examples/hello-world/hello-pt`` pins the CPU for its
  default synthetic dataset; pass ``--dataset cifar10``.
- The client code guards on ``torch.cuda.is_available()`` and silently fell back. Prefer an
  unconditional ``torch.device("cuda")`` in verification scripts so a broken GPU path fails
  loudly.

----

**Issue:** First kernel launch fails with ``hipErrorInvalidImage``.

**Fix:** Two causes, and they need opposite responses:

1. PyTorch fell back to a system ROCm tree instead of the wheel-installed SDK. See the note under
   :ref:`Verify installation <nvflare-verify>`. Fixable.
2. The GPU's architecture has no compiled kernels in this wheel. Check the arch:

   .. code-block:: bash

      python -c "import torch; print(torch.cuda.get_device_properties(0).gcnArchName)"
      python -c "import torch; print(torch.cuda.get_arch_list())"

----

**Issue:** ``WARNING: AMD GPU device(s) is/are in a low-power state``

**Fix:** Emitted by ``rocm-smi`` on an idle host. It goes to stderr and does not corrupt the CSV
NVFlare parses from stdout. It does not indicate a problem.

----

**Issue:** ``CUDA_VISIBLE_DEVICES`` on an AMD host

**Fix:** NVFlare sets ``CUDA_VISIBLE_DEVICES`` on client processes to implement ``--gpu`` and
``GPUResourceManager`` allocations. This is correct on ROCm: PyTorch for ROCm honors
``CUDA_VISIBLE_DEVICES`` with no translation to ``HIP_VISIBLE_DEVICES`` needed.

Scheduler and deployment
========================

**Issue:** ``ValueError: num_of_gpus specified (N) exceeds available GPUs: 0.``

**Fix:** ``GPUResourceManager`` got an empty GPU list. Fix GPU discovery first. As a deliberate
escape hatch, ``GPUResourceManager`` also accepts ``ignore_host=True``, which skips host
validation. Do not use it to work around a missing ``rocm-smi``.

----

**Issue:** A production job stays ``SUBMITTED`` and never starts.

**Fix:** Check the scheduler's verdict:

.. code-block:: bash

   grep "Try to schedule job" $P/localhost/log.txt

Anything other than ``(scheduled)`` names the blocking site. The usual cause is that the job
declares a ``resource_spec`` while the sites still carry the default ``num_of_gpus: 0``.

----

**Issue:** A remote client never appears in the server's client list.

**Fix:** Work through the three layers from the client machine:

.. code-block:: bash

   getent hosts <server-name>                                    # 1. resolution
   timeout 5 bash -c "echo > /dev/tcp/<server-name>/<fed_port>" # 2. reachability
   grep target startup/fed_client.json                           # 3. what it is dialing

----

**Issue:** Two machines running clients from a shared filesystem interfere with each other.

**Fix:** Point each client's runtime workspace at node-local disk:

.. code-block:: bash

   NVFL_WORKSPACE=/tmp/nvflare-$USER/$SITE $P/$SITE/startup/sub_start.sh

General
=======

**Issue:** A command appears to hang and prints nothing.

**Fix:** Python buffers stdout when it is not writing to a terminal. Rerun unbuffered:

.. code-block:: bash

   python3 -u verify_nvflare_rocm.py > /tmp/nvflare-run.log 2>&1 &
   tail -f /tmp/nvflare-run.log

Client-side ``print()`` output is also captured by NVFlare's ``TaskScriptRunner`` and written to
the per-site log, not always echoed to the terminal:

.. code-block:: bash

   tail -f /tmp/nvflare/simulation/<job-name>/site-1/log.txt

----

**Issue:** ``stop_fl.sh`` appears to do nothing.

**Fix:** It is interactive and blocks on a ``read`` prompt when run from a script. Prefer the
admin API:

.. code-block:: python

   session.api.do_command("shutdown client")
   session.api.do_command("shutdown all")

----

**Issue:** ``AttributeError: 'NoneType' object has no attribute 'is_empty'`` on the server

**Fix:** The server could not materialize initial weights. The model must be a named ``nn.Module``
subclass with a no-argument constructor, defined in a module the job ships. A bare
``nn.Sequential(...)`` instance will not work. Wrap it in a class, as ``TinyNet`` does above.

----

**Issue:** A fix in the source tree does not take effect.

**Fix:** Check which copy of NVFlare is running:

.. code-block:: bash

   python3 -c "import nvflare; print(nvflare.__file__)"
   pip show nvflare | grep -E "Location|Editable"

Make it unambiguous:

.. code-block:: bash

   python3 -m pip install -e .        # location points at the working tree
   export PYTHONPATH=/path/to/nvflare # or force the tree ahead of site-packages
