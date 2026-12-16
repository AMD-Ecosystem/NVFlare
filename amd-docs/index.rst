.. SPDX-FileCopyrightText: Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. meta::
  :description: NVFlare on ROCm documentation.
  :keywords: ROCm-LS, life sciences, NVFlare for AMD ROCm documentation, AMD NVFlare

.. _index:

**********************************
NVFlare on ROCm documentation
**********************************

.. important::

  NVFlare on ROCm is in an early access state. Running production workloads with the component is not recommended.

NVFlare on ROCm is a framework-transparent enablement of `NVFLARE <https://github.com/NVIDIA/NVFlare>`_ on
`PyTorch for ROCm <https://pytorch.org/blog/pytorch-for-amd-rocm-platform-now-available-as-python-package/>`_:
All GPU work is delegated to the ROCm-enabled PyTorch build with no new GPU kernels and no change to the public API.
For the life-sciences domain it delivers GPU-accelerated, privacy-preserving multi-site medical AI
(with MONAI integration) on ROCm, so users can run NVFlare on AMD Instinct™ GPUs without code changes.

The code is open and hosted at `<https://github.com/AMD-Ecosystem/nvflare>`_.

The documentation is structured as follows:

.. grid:: 2
  :gutter: 3

  .. grid-item-card:: Install

    * :doc:`install/installation`

  .. grid-item-card:: How to

    * :doc:`Run NVFlare on ROCm </how-to/running-nvflare>`
    * :doc:`Troubleshoot NVFlare </how-to/troubleshooting>`

  .. grid-item-card:: Reference

    * :doc:`Supported features and limitations <reference/supported-features-limitations>`
    * `NVFlare upstream documentation <https://nvflare.readthedocs.io/en/main/>`_

To contribute to NVFlare on ROCm, refer to
`Contributing to NVFlare on ROCm <https://github.com/AMD-Ecosystem/nvflare/blob/amd-develop/CONTRIBUTING.md>`_.

You can find licensing information on the
:doc:`Licensing <license>` page.
