.. SPDX-FileCopyrightText: Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. meta::
   :description: Supported functionality and limitations of NVFlare on ROCm for AMD Instinct GPUs.
   :keywords: ROCm-LS, life sciences, NVFlare on ROCm support, NVFlare AMD GPU limitations

.. _nvflare-features:

************************************
Supported features and limitations
************************************
This page summarizes what works out of the box for NVFlare for ROCm on AMD Instinct™ GPUs, and some limitations. 

What is supported
=================

NVFlare 2.8.1 on AMD Instinct GPUs supports the full feature set of upstream NVFlare 2.8.x, including:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Feature
     - Behavior on ROCm
   * - Federated averaging (FedAvg)
     - Standard server aggregation; aggregation runs on CPU, same as upstream.
   * - FedProx, FedOpt, Scaffold, Ditto algorithms
     - Identical to upstream; loss penalty and optimizer adjustments are CPU-side
   * - PyTorch model training
     - Runs on ROCm-enabled PyTorch; no code changes required
   * - Differential privacy
     - Noise injection is framework-side; works unchanged on ROCm
   * - Homomorphic encryption (HE)
     - CPU-side; unaffected by GPU backend
   * - Private Set Intersection (PSI)
     - CPU-side; unaffected by GPU backend
   * - NVFlare simulator (single-machine multi-process)
     - ``--gpu`` flag routes to AMD GPUs via ``CUDA_VISIBLE_DEVICES``
   * - POC mode (multi-process, single machine)
     - Validated end-to-end on MI300X and MI355X
   * - Production mode (multi-machine)
     - Validated end-to-end on MI300X and MI355X
   * - MONAI integration
     - GPU-accelerated MONAI training jobs run unchanged on ROCm

.. note::

   These features work unchanged because NVFlare touches the GPU directly in only one place:
   ``nvflare/fuel/utils/gpu_utils.py``, extended to discover AMD GPUs via ``rocm-smi`` and to set
   ``CUDA_VISIBLE_DEVICES`` for client processes. NVFlare itself introduces zero new GPU kernels —
   all GPU compute is handled by the ROCm-enabled PyTorch build.
GPU surfaces
============

NVFlare on ROCm introduces zero new GPU kernels. All GPU compute is handled by
the ROCm-enabled PyTorch build that ships with ROCm. The only ROCm-specific
additions in this repository are:

- ``nvflare/fuel/utils/gpu_utils.py`` — extended to discover AMD GPUs via
  ``rocm-smi`` and to set ``CUDA_VISIBLE_DEVICES`` for client processes.

Not supported
=================

NVIDIA-signed container images are not supported. They require rebuilding on a ROCm base image.
