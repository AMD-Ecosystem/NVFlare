.. SPDX-FileCopyrightText: Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. meta::
   :description: How to run NVFlare on AMD Instinct GPUs using simulator, POC, and production deployment modes.
   :keywords: ROCm-LS, life sciences, NVFlare on ROCm, run NVFlare, federated learning AMD GPU

.. _nvflare-running:

****************************
Running NVFlare on ROCm
****************************

This page covers validating and running NVFlare federations on AMD Instinct™ GPUs across the
three deployment modes: simulator, POC, and production. All commands assume you have completed
:doc:`/install/installation` and have the venv activated with ``rocm-env.sh`` sourced.

.. _nvflare-validate-gpu:

Validate NVFlare on the AMD GPU
================================

The installation checks prove that ``nvflare`` imports, that PyTorch reaches the GPU, and that
NVFlare can enumerate it. They do not run a federation. This check does, and it needs no dataset
download, which makes it useful on an air-gapped host or to isolate a problem from the data pipeline.

Save the two files below in the same directory. They run two simulated clients, both training on
the AMD GPU, for three rounds of FedAvg on synthetic data.

``verify_client_rocm.py`` — the client-side training script NVFlare ships to each site. Every
later section reuses it unchanged:

.. code-block:: python

   """Client-side training for the NVFlare-on-ROCm check: trains on the AMD GPU."""

   import os
   import socket

   import torch
   import torch.nn as nn

   import nvflare.client as flare

   LOCAL_STEPS = 20


   class TinyNet(nn.Module):
       def __init__(self):
           super().__init__()
           self.net = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 4))

       def forward(self, x):
           return self.net(x)


   def make_model():
       return TinyNet()


   def make_data(partition_id, device):
       teacher = torch.randn(32, 4, generator=torch.Generator().manual_seed(0))
       x = torch.randn(512, 32, generator=torch.Generator().manual_seed(partition_id))
       return x.to(device), (x @ teacher).argmax(dim=1).to(device)


   def accuracy(model, x, y):
       model.eval()
       with torch.no_grad():
           return (model(x).argmax(dim=1) == y).float().mean().item()


   def main():
       flare.init()
       site = flare.system_info()["site_name"]
       partition_id = int(site.split("-")[-1])

       device = torch.device("cuda")
       model = make_model().to(device)
       x, y = make_data(partition_id, device)
       criterion = nn.CrossEntropyLoss()

       while flare.is_running():
           input_model = flare.receive()
           model.load_state_dict(input_model.params)
           global_accuracy = accuracy(model, x, y)

           model.train()
           optimiser = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
           for _ in range(LOCAL_STEPS):
               optimiser.zero_grad()
               loss = criterion(model(x), y)
               loss.backward()
               optimiser.step()

           visible = os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("ROCR_VISIBLE_DEVICES") or "unset"
           print(
               f"site={site} host={socket.gethostname().split('.')[0]} "
               f"round={input_model.current_round} "
               f"trained on {x.device} (physical gpu {visible}) / {torch.cuda.get_device_name(0)} "
               f"loss={loss.item():.4f} global_accuracy={global_accuracy:.4f}"
           )

           flare.send(
               flare.FLModel(
                   params={k: v.detach().cpu() for k, v in model.state_dict().items()},
                   metrics={"accuracy": global_accuracy},
                   meta={"NUM_STEPS_CURRENT_ROUND": LOCAL_STEPS},
               )
           )


   if __name__ == "__main__":
       main()

``verify_nvflare_rocm.py`` — the job that builds the federation and checks the result:

.. code-block:: python

   """Minimal NVFlare-on-ROCm check: two clients train on the AMD GPU."""

   from pathlib import Path

   import torch
   from verify_client_rocm import accuracy, make_data, make_model

   from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
   from nvflare.recipe import SimEnv

   NUM_CLIENTS, NUM_ROUNDS = 2, 3


   def main():
       initial_model = make_model()

       recipe = FedAvgRecipe(
           name="verify-rocm",
           min_clients=NUM_CLIENTS,
           num_rounds=NUM_ROUNDS,
           model=initial_model,
           train_script="verify_client_rocm.py",
       )
       env = SimEnv(num_clients=NUM_CLIENTS, gpu_config="0")
       run = recipe.execute(env)
       workspace = Path(run.get_result())
       print(f"\nWorkspace: {workspace}")

       global_model = workspace / "server" / "simulate_job" / "app_server" / "FL_global_model.pt"
       final_model = make_model()
       final_model.load_state_dict(torch.load(global_model, weights_only=False)["model"])
       x, y = make_data(0, torch.device("cpu"))
       before, after = accuracy(initial_model, x, y), accuracy(final_model, x, y)
       print(f"Global model accuracy: {before:.4f} -> {after:.4f}")
       assert after > before, "model did not learn -- check the GPU path"
       print("NVFlare on ROCm: OK")


   if __name__ == "__main__":
       main()

.. code-block:: bash

   python3 -u verify_nvflare_rocm.py

The run takes roughly 35 seconds. Abridged output from an MI300X:

.. code-block:: none

   2026-10-15 01:03:24,930 - INFO - site=site-2 round=2 trained on cuda:0 / AMD Instinct MI300X loss=0.1012 global_accuracy=0.9551

   ============================= RUN SUMMARY ==============================

     NVIDIA FLARE · verify-rocm
     Simulation · 2 clients

     ✓ Completed                                                   33.7s

     Training · aggregated client metrics

     Round        accuracy
     1             0.19043
     2            0.833984
     3            0.952148

     Results   /tmp/nvflare/simulation/verify-rocm

   Workspace: /tmp/nvflare/simulation/verify-rocm
   Global model accuracy: 0.2324 -> 0.9082
   NVFlare on ROCm: OK

The check passes when the per-site lines show ``cuda:0`` / ``AMD Instinct <model>`` **and** the script prints ``NVFlare on ROCm: OK``.

.. note::

   The model is initialized without a fixed seed, so the exact before/after accuracy numbers differ from run to run; only the improvement is asserted.

   Client training runs on the GPU while FedAvg aggregation runs on the CPU in the server process.
   This is the standard NVFlare behavior, not an ROCm limitation.

The same job also runs through the ``nvflare simulator`` CLI:

.. code-block:: bash

   python3 verify_nvflare_rocm.py --export --export-dir ./fl_job
   nvflare simulator -w /tmp/nvflare/sim-cli -n 2 -t 2 --gpu 0 fl_job/verify-rocm

The output should look similar to: 

.. code-block:: none

   2026-10-15 01:05:56,711 - INFO - site=site-1 round=2 trained on cuda:0 / AMD Instinct MI300X loss=0.0973 global_accuracy=0.9746

.. note::

   Pass ``-t`` explicitly when you pass ``--gpu``. Without it, the simulator logs ``The number of threads is not provided. Set it to default: 1`` and runs the clients sequentially instead of in parallel. On the validation host, the job above took ~75 s running sequentially versus ~29 s with ``-t 2``.

Run an end-to-end federated learning smoke test
================================================

Use the bundled PyTorch quickstart example to confirm that NVFlare drives real training on the
AMD GPU.

1. Check that the example runs at all, using its offline synthetic dataset:

   .. code-block:: bash

      cd examples/hello-world/hello-pt
      python3 -u job.py --num_rounds 2

   This finishes in about 35 seconds and ends with ``Simulation completed successfully.``

2. Prepare the CIFAR-10 dataset.

   .. code-block:: bash

      python3 prepare_data.py --data_root /tmp/nvflare/data

   The first run downloads CIFAR-10 (~170 MB) from ``cs.toronto.edu`` into
   ``/tmp/nvflare/data``.

   .. note::

      If the download fails with ``RuntimeError: File not found or corrupted.``, fetch the
      archive manually and let ``prepare_data.py`` extract it:

      .. code-block:: bash

         curl -L -o /tmp/nvflare/data/cifar-10-python.tar.gz \
             https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
         md5sum /tmp/nvflare/data/cifar-10-python.tar.gz   # c58f30108f718f92721af3b95e74349a
         python3 prepare_data.py --data_root /tmp/nvflare/data

      Keep the ``-L`` flag: that URL redirects and the server does not support range requests, so
      a truncated download cannot be resumed; delete the partial file and start over.

      On an air-gapped host, use
      :ref:`Validate NVFlare on the AMD GPU <nvflare-validate-gpu>` instead — it exercises the
      same GPU path on synthetic data with no download.

3. Run the job against CIFAR-10.

   .. code-block:: bash

      python3 -u job.py --dataset cifar10 --num_rounds 2

   Two simulated clients train on CIFAR-10 for two rounds. The run takes about 70 seconds on an
   MI300X and ends with ``Simulation completed successfully.``

   .. note::

      The ``--dataset cifar10`` flag is what puts this example on the GPU. The default
      ``--dataset synthetic`` path pins ``torch.device("cpu")`` deliberately, so that the
      zero-argument quickstart behaves identically on every developer machine. A synthetic run that
      completes successfully tells you nothing about the GPU.

4. Confirm that the clients are really using the GPU.

   While the job is in flight, list the processes holding a GPU context:

   .. code-block:: bash

      rocm-smi --showpids

   Two ``python3`` entries with non-zero ``VRAM USED`` is the proof. A CPU fallback would leave
   ``gpuagent`` alone in the table.

   Each per-site log also carries the training output, so you can also check there for a confirmation:

   .. code-block:: bash

      grep -h "Accuracy of the network" /tmp/nvflare/simulation/hello-pt/site-*/log.txt | head

Validate POC mode
=================

POC mode is the first step up from the simulator: real provisioning with a root CA and per-site
TLS certificates, a long-running server process, and one long-running process per client. It uses
the same architecture as production, collapsed onto a single host.

1. Make sure no CLI-managed POC deployment is running:

   .. code-block:: bash

      nvflare poc stop

   ``PocEnv`` provisions *and* starts its own deployment, so there is deliberately no
   ``nvflare poc prepare`` / ``nvflare poc start`` step here.

2. Save the following script next to ``verify_client_rocm.py`` and run it:

   .. code-block:: python

      """NVFlare-on-ROCm check against a POC deployment."""

      from verify_client_rocm import make_model

      from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
      from nvflare.recipe import PocEnv

      NUM_CLIENTS, NUM_ROUNDS = 2, 3


      def main():
          recipe = FedAvgRecipe(
              name="verify-rocm-poc",
              min_clients=NUM_CLIENTS,
              num_rounds=NUM_ROUNDS,
              model=make_model(),
              train_script="verify_client_rocm.py",
          )
          env = PocEnv(num_clients=NUM_CLIENTS, gpu_ids=[0])
          run = recipe.execute(env)
          print(f"job_id={run.get_job_id()}")
          print(f"status={run.get_status()}")


      if __name__ == "__main__":
          main()

   .. code-block:: bash

      python3 -u verify_poc_rocm.py

   The per-site logs carry the proof that both sites trained on the AMD GPU:

   .. code-block:: none

      site=site-1 round=0 trained on cuda:0 / AMD Instinct MI300X loss=0.5567 global_accuracy=0.2285
      site=site-1 round=2 trained on cuda:0 / AMD Instinct MI300X loss=0.1033 global_accuracy=0.9590
      site=site-2 round=2 trained on cuda:0 / AMD Instinct MI300X loss=0.0992 global_accuracy=0.9590

   On MI355X (gfx950), the output looks like this:

   .. code-block:: none

      site=site-1 host=smci355-ccs-aus-n15-21 round=2 trained on cuda:0 (physical gpu 0) / AMD Instinct MI355X loss=0.0938 global_accuracy=0.9746
      site=site-2 host=smci355-ccs-aus-n15-21 round=2 trained on cuda:0 (physical gpu 0) / AMD Instinct MI355X loss=0.0943 global_accuracy=0.9688

3. While the job runs, confirm the GPU is being used:

   .. code-block:: bash

      rocm-smi --showpids
      ps -o pid,args -p $(pgrep -d, -f "runner_process|worker_process")

4. Stop the deployment when done. Point the CLI at the recipe workspace:

   .. code-block:: bash

      ls -d /tmp/nvflare/poc.recipe-*
      NVFLARE_POC_WORKSPACE=/tmp/nvflare/poc.recipe-<id> nvflare poc stop

   .. note::

      ``PocEnv`` manages its own POC deployment under a sibling ``poc.recipe-<id>`` workspace, and
      refuses to start if a CLI-managed deployment is live. This is why step 1 stops any CLI
      deployment instead of starting one.

Validate production mode
========================

Production mode is what an actual deployment uses: participants are provisioned from a
``project.yml`` into separate startup kits, each distributed to its own machine, and every
connection is mutually authenticated TLS against a project root CA. The following steps run all
participants on one host.

1. Write a ``project.yml``. The server's participant name must be a hostname the clients can
   resolve, because it is also the CN in the server certificate:

   .. code-block:: yaml

      api_version: 3
      name: amd_prod_project
      description: Single-host production-mode validation of NVFlare on AMD ROCm

      participants:
        - name: localhost
          type: server
          org: amd
          fed_learn_port: 8102
          admin_port: 8103
        - name: site-1
          type: client
          org: amd
        - name: site-2
          type: client
          org: amd
        - name: admin@amd.com
          type: admin
          org: amd
          role: project_admin

      builders:
        - path: nvflare.lighter.impl.workspace.WorkspaceBuilder
          args:
            template_file:
              - master_template.yml
        - path: nvflare.lighter.impl.static_file.StaticFileBuilder
          args:
            config_folder: config
        - path: nvflare.lighter.impl.cert.CertBuilder
        - path: nvflare.lighter.impl.signature.SignatureBuilder

2. Provision, then run the preflight check:

   .. code-block:: bash

      nvflare provision -p project.yml -w "$PWD/workspace"
      nvflare preflight_check -p "$PWD/workspace/amd_prod_project/prod_00/localhost"

3. Start the server, then both clients:

   .. code-block:: bash

      P="$PWD/workspace/amd_prod_project/prod_00"
      $P/localhost/startup/start.sh
      $P/site-1/startup/start.sh
      $P/site-2/startup/start.sh

4. Submit the federation through ``ProdEnv``:

   .. code-block:: python

      """NVFlare-on-ROCm check against a provisioned production deployment."""

      from verify_client_rocm import make_model

      from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
      from nvflare.recipe import ProdEnv

      ADMIN_KIT = "./workspace/amd_prod_project/prod_00/admin@amd.com"
      NUM_CLIENTS, NUM_ROUNDS = 2, 3


      def main():
          recipe = FedAvgRecipe(
              name="verify-rocm-prod",
              min_clients=NUM_CLIENTS,
              num_rounds=NUM_ROUNDS,
              model=make_model(),
              train_script="verify_client_rocm.py",
          )
          env = ProdEnv(startup_kit_location=ADMIN_KIT, username="admin@amd.com")
          run = recipe.execute(env)
          print(f"job_id={run.get_job_id()}")
          print(f"status={run.get_status()}")


      if __name__ == "__main__":
          main()

   .. code-block:: bash

      python3 -u verify_prod_rocm.py

   ``status=RUNNING`` is expected: ``ProdEnv`` submits the job and returns rather than blocking.
   Watch the per-site logs for the result:

   .. code-block:: bash

      grep -h "trained on" $P/site-*/<job-id>/log.txt

   .. code-block:: none

      site=site-1 round=2 trained on cuda:0 / AMD Instinct MI300X loss=0.0946 global_accuracy=0.9609
      site=site-2 round=2 trained on cuda:0 / AMD Instinct MI300X loss=0.0987 global_accuracy=0.9609

   On MI355X (gfx950), the output looks like this:

   .. code-block:: none

      site=site-1 host=smci355-ccs-aus-n15-21 round=2 trained on cuda:0 (physical gpu 0) / AMD Instinct MI355X loss=0.0868 global_accuracy=0.9688
      site=site-2 host=smci355-ccs-aus-n15-21 round=2 trained on cuda:0 (physical gpu 0) / AMD Instinct MI355X loss=0.0929 global_accuracy=0.9668

5. Enable ``GPUResourceManager`` per site. Copy and edit ``resources.json``:

   .. code-block:: bash

      cp $P/site-1/local/resources.json.default $P/site-1/local/resources.json

   Set the ``resource_manager`` component args:

   .. code-block:: json

      {
        "id": "resource_manager",
        "path": "nvflare.app_common.resource_managers.gpu_resource_manager.GPUResourceManager",
        "args": {
          "num_of_gpus": 1,
          "mem_per_gpu_in_GiB": 16,
          "expiration_period": 300
        }
      }

   Repeat for ``site-2``, then restart both clients.

6. Shut down the deployment:

   .. code-block:: python

      session.api.do_command("shutdown client")
      session.api.do_command("shutdown all")

Validate across machines
========================

This section repeats the production run with the server on one machine and each client on a
machine of its own, using three machines in total, each an MI300X node.

1. Provision a project whose server participant is the server's **FQDN**, not ``localhost``.
   That name is written into every client's ``fed_client.json`` as the connect address *and*
   becomes the CN of the server certificate.

2. From a client machine, verify name resolution and port reachability:

   .. code-block:: bash

      getent hosts <server-fqdn>
      for p in 8202 8203; do
        timeout 5 bash -c "echo > /dev/tcp/<server-fqdn>/$p" \
          && echo "port $p OPEN" || echo "port $p BLOCKED"
      done

3. Start the server on its machine and each client on its own. Set ``NVFL_WORKSPACE`` so each
   client's runtime workspace is node-local:

   .. code-block:: bash

      # on the server machine
      $P/<server-fqdn>/startup/start.sh

      # on each client machine (SITE=site-1 or site-2)
      NVFL_WORKSPACE=/tmp/nvflare-xm/$SITE $P/$SITE/startup/sub_start.sh

4. Submit the same recipe used for the single-host run, changing only
   ``startup_kit_location``. The train script prints its hostname, so each site's log names
   the machine its GPU work ran on:

   .. code-block:: none

      site=site-1 host=ctr-cx63-mi300x-12 round=2 trained on cuda:0 / AMD Instinct MI300X loss=0.0922 global_accuracy=0.9609
      site=site-2 host=ctr-cx71-mi300x-02 round=2 trained on cuda:0 / AMD Instinct MI300X loss=0.0995 global_accuracy=0.9492

5. Enable ``GPUResourceManager`` on each client machine. Each machine edits its own
   ``local/resources.json``:

   .. code-block:: bash

      sed -e 's/"num_of_gpus": 0/"num_of_gpus": 1/' \
          -e 's/"mem_per_gpu_in_GiB": 0/"mem_per_gpu_in_GiB": 16/' \
          local/resources.json.default > local/resources.json
      touch "$NVFL_WORKSPACE/restart.fl"

Validate multiple GPUs on one machine
======================================

This section uses a node with two MI300X cards to exercise the multi-row parsing and per-client
GPU assignment paths.

On a batch scheduler, request both GPUs explicitly:

.. code-block:: bash

   #SBATCH --gres=gpu:gfx942-mi300x:2

1. Confirm that the CSV has two data rows and that NVFlare parses both:

   .. code-block:: bash

      rocm-smi --showmeminfo vram --csv
      python -c "
      from nvflare.fuel.utils.gpu_utils import get_host_gpu_ids, get_host_gpu_memory_total, get_host_gpu_memory_free
      print('ids  :', get_host_gpu_ids())
      print('total:', get_host_gpu_memory_total(), 'MiB')
      print('free :', get_host_gpu_memory_free(), 'MiB')
      "

   The lists must have one entry per card.

2. Run the simulator with one client per GPU:

   .. code-block:: python

      env = SimEnv(num_clients=2, gpu_config="0,1", workspace_root="/tmp/nvflare/sim-multigpu")

   Here is the expected output showing two different physical IDs on one hostname:

   .. code-block:: none

      site=site-1 host=ctr-cx63-mi300x-12 round=2 trained on cuda:0 (physical gpu 0) / AMD Instinct MI300X loss=0.0914 global_accuracy=0.9648
      site=site-2 host=ctr-cx63-mi300x-12 round=2 trained on cuda:0 (physical gpu 1) / AMD Instinct MI300X loss=0.0942 global_accuracy=0.9727
      status=FINISHED:COMPLETED
