# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
import json
from unittest.mock import patch

import pytest

from nvflare.fuel.utils import gpu_utils

_MIB = 1024 * 1024

# Captured real rocm-smi CSV fixtures (ROCm 10.x). VRAM is in BYTES per card;
# the shim converts to MiB (nvidia-smi contract) and computes free = total - used.
ROCM_SHOWID_CSV = [
    "device,Device Name,Device ID,Device Rev,Subsystem ID,GUID",
    "card0,AMD Instinct MI300X,0x74a1,0x00,0x74a1,28851",
    "card1,AMD Instinct MI300X,0x74a1,0x00,0x74a1,28852",
]

ROCM_MEMINFO_CSV = [
    "device,VRAM Total Memory (B),VRAM Total Used Memory (B)",
    "card0,206141652992,464486400",
    "card1,206141652992,1052266496",
]

# Same data but with the Used column emitted BEFORE the Total column -- exercises
# the header-driven, order-tolerant, exclusive total/used column matching.
ROCM_MEMINFO_CSV_REORDERED = [
    "device,VRAM Total Used Memory (B),VRAM Total Memory (B)",
    "card0,464486400,206141652992",
    "card1,1052266496,206141652992",
]

# Captured from an MI300A node (APU, unified memory): rocm-smi reports no Used
# column at all. Requiring it unconditionally used to make
# get_host_gpu_memory_total() raise, which stopped GPUResourceManager -- and so
# the whole FL client -- from starting on that hardware.
ROCM_MEMINFO_CSV_NO_USED = [
    "device,VRAM Total Memory (B)",
    "card0,101114220544",
]

# 101114220544 B // (1024*1024) = 96430 MiB.
EXPECTED_APU_TOTAL_MIB = [96430]

# 206141652992 B // (1024*1024) = 196592 MiB (per card).
EXPECTED_TOTAL_MIB = [196592, 196592]
# free = (total - used) // MiB.
EXPECTED_FREE_MIB = [
    (206141652992 - 464486400) // _MIB,  # 196149
    (206141652992 - 1052266496) // _MIB,  # 195568
]

NVIDIA_INDEX_CSV = ["index", "0", "1"]
NVIDIA_MEM_TOTAL_CSV = ["memory.total [MiB]", "40960 MiB", "40960 MiB"]
NVIDIA_MEM_FREE_CSV = ["memory.free [MiB]", "40000 MiB", "39000 MiB"]

# Captured real `amd-smi list --json` / `amd-smi metric --json --mem-usage`
# output shapes live on this machine (MI210, amd-smi 26.1.0, ROCm 7.1.0).
AMDSMI_LIST_JSON = [
    {"gpu": 0, "bdf": "0000:83:00.0", "uuid": "uuid-0", "kfd_id": 1, "node_id": 1, "partition_id": 0},
    {"gpu": 1, "bdf": "0000:84:00.0", "uuid": "uuid-1", "kfd_id": 2, "node_id": 2, "partition_id": 0},
]

AMDSMI_MEM_USAGE_JSON = {
    "gpu_data": [
        {
            "gpu": 0,
            "mem_usage": {
                "total_vram": {"value": 65520, "unit": "MB"},
                "used_vram": {"value": 12, "unit": "MB"},
                "free_vram": {"value": 65508, "unit": "MB"},
            },
        },
        {
            "gpu": 1,
            "mem_usage": {
                "total_vram": {"value": 65520, "unit": "MB"},
                "used_vram": {"value": 20000, "unit": "MB"},
                "free_vram": {"value": 45520, "unit": "MB"},
            },
        },
    ]
}


class TestNvidiaPathUnchanged:
    """When nvidia-smi is present the NVIDIA path is used unchanged."""

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=True)
    @patch.object(gpu_utils, "use_nvidia_smi", return_value=NVIDIA_INDEX_CSV)
    def test_get_host_gpu_ids_nvidia(self, mock_smi, mock_has):
        assert gpu_utils.get_host_gpu_ids() == [0, 1]

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=True)
    @patch.object(gpu_utils, "use_nvidia_smi", return_value=NVIDIA_MEM_TOTAL_CSV)
    def test_get_host_gpu_memory_total_nvidia(self, mock_smi, mock_has):
        assert gpu_utils.get_host_gpu_memory_total() == [40960, 40960]

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=True)
    @patch.object(gpu_utils, "use_nvidia_smi", return_value=NVIDIA_MEM_FREE_CSV)
    def test_get_host_gpu_memory_free_nvidia(self, mock_smi, mock_has):
        assert gpu_utils.get_host_gpu_memory_free() == [40000, 39000]


class TestNoVendorFallback:
    """With neither nvidia-smi nor rocm-smi present, all queries return []."""

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=False)
    def test_ids_empty_when_no_vendor(self, mock_rocm, mock_amd, mock_nvidia):
        assert gpu_utils.get_host_gpu_ids() == []

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=False)
    def test_total_empty_when_no_vendor(self, mock_rocm, mock_amd, mock_nvidia):
        assert gpu_utils.get_host_gpu_memory_total() == []

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=False)
    def test_free_empty_when_no_vendor(self, mock_rocm, mock_amd, mock_nvidia):
        assert gpu_utils.get_host_gpu_memory_free() == []


class TestRocmPath:
    """When only rocm-smi is present the AMD path enumerates indices + MiB."""

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=True)
    @patch.object(gpu_utils, "use_rocm_smi", return_value=ROCM_SHOWID_CSV)
    def test_get_host_gpu_ids_rocm(self, mock_smi, mock_rocm, mock_amd, mock_nvidia):
        assert gpu_utils.get_host_gpu_ids() == [0, 1]

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=True)
    @patch.object(gpu_utils, "use_rocm_smi", return_value=ROCM_MEMINFO_CSV)
    def test_get_host_gpu_memory_total_rocm_bytes_to_mib(self, mock_smi, mock_rocm, mock_amd, mock_nvidia):
        assert gpu_utils.get_host_gpu_memory_total() == EXPECTED_TOTAL_MIB

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=True)
    @patch.object(gpu_utils, "use_rocm_smi", return_value=ROCM_MEMINFO_CSV_REORDERED)
    def test_get_host_gpu_memory_free_rocm_total_minus_used(self, mock_smi, mock_rocm, mock_amd, mock_nvidia):
        # Column order is reversed (Used before Total): exclusive matching must
        # still resolve total=Total-column, used=Used-column so free is correct.
        assert gpu_utils.get_host_gpu_memory_free() == EXPECTED_FREE_MIB

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=True)
    @patch.object(gpu_utils, "use_rocm_smi", return_value=ROCM_MEMINFO_CSV_NO_USED)
    def test_total_works_without_used_column(self, mock_smi, mock_rocm, mock_amd, mock_nvidia):
        # MI300A reports no Used column; total does not need it and must not raise.
        assert gpu_utils.get_host_gpu_memory_total() == EXPECTED_APU_TOTAL_MIB

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=True)
    @patch.object(gpu_utils, "use_rocm_smi", return_value=ROCM_MEMINFO_CSV_NO_USED)
    def test_free_falls_back_to_total_without_used_column(self, mock_smi, mock_rocm, mock_amd, mock_nvidia):
        # No usage figure available -> report free == total rather than failing,
        # so the resource consumer keeps working instead of taking the job down.
        assert gpu_utils.get_host_gpu_memory_free() == EXPECTED_APU_TOTAL_MIB

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=True)
    def test_ids_fallback_to_meminfo_when_showid_empty(self, mock_rocm, mock_amd, mock_nvidia):
        # --showid yields no card rows -> fall back to the meminfo card rows.
        def _fake(args):
            if "--showid" in args:
                return ["device,Device Name"]  # header only, no cards
            return ROCM_MEMINFO_CSV

        with patch.object(gpu_utils, "use_rocm_smi", side_effect=_fake):
            assert gpu_utils.get_host_gpu_ids() == [0, 1]

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=True)
    @patch.object(gpu_utils, "use_rocm_smi", return_value=ROCM_MEMINFO_CSV)
    def test_rocm_unit_must_be_mib(self, mock_smi, mock_rocm, mock_amd, mock_nvidia):
        with pytest.raises(RuntimeError):
            gpu_utils.get_host_gpu_memory_total(unit="GiB")


class TestAmdSmiPath:
    """When amd-smi is present and rocm-smi is not, the amd-smi JSON path is used."""

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=True)
    @patch.object(gpu_utils, "use_amd_smi", return_value=AMDSMI_LIST_JSON)
    def test_get_host_gpu_ids_amdsmi(self, mock_use, mock_amd, mock_rocm, mock_nvidia):
        assert gpu_utils.get_host_gpu_ids() == [0, 1]

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=True)
    @patch.object(gpu_utils, "use_amd_smi", return_value=AMDSMI_MEM_USAGE_JSON)
    def test_get_host_gpu_memory_total_amdsmi(self, mock_use, mock_amd, mock_rocm, mock_nvidia):
        assert gpu_utils.get_host_gpu_memory_total() == [65520, 65520]

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=True)
    @patch.object(gpu_utils, "use_amd_smi", return_value=AMDSMI_MEM_USAGE_JSON)
    def test_get_host_gpu_memory_free_amdsmi_native(self, mock_use, mock_amd, mock_rocm, mock_nvidia):
        # amd-smi reports free_vram natively -- no total-minus-used arithmetic.
        assert gpu_utils.get_host_gpu_memory_free() == [65508, 45520]

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=True)
    @patch.object(gpu_utils, "use_amd_smi", return_value=[])
    def test_amdsmi_rc255_no_gpu_is_empty_not_error(self, mock_use, mock_amd, mock_rocm, mock_nvidia):
        # use_amd_smi already translates amd-smi's rc==255 "no GPU" exit into [];
        # the public entry points must pass that through, not raise.
        assert gpu_utils.get_host_gpu_ids() == []

    @patch.object(gpu_utils, "has_amd_smi", return_value=True)
    @patch("subprocess.run")
    def test_use_amd_smi_rc255_returns_empty_list(self, mock_run, mock_has):
        mock_run.return_value.returncode = 255
        mock_run.return_value.stdout = ""
        assert gpu_utils.use_amd_smi(["list", "--json"]) == []

    @patch.object(gpu_utils, "has_amd_smi", return_value=True)
    @patch("subprocess.run")
    def test_use_amd_smi_raises_on_other_nonzero_rc(self, mock_run, mock_has):
        mock_run.return_value.returncode = 1
        mock_run.return_value.stderr = "boom"
        with pytest.raises(Exception):
            gpu_utils.use_amd_smi(["list", "--json"])

    @patch.object(gpu_utils, "has_amd_smi", return_value=False)
    def test_use_amd_smi_none_when_absent(self, mock_has):
        assert gpu_utils.use_amd_smi(["list", "--json"]) is None


class TestVendorPreference:
    """nvidia-smi > rocm-smi > amd-smi when multiple tools are present."""

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=True)
    @patch.object(gpu_utils, "has_amd_smi", return_value=True)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=True)
    @patch.object(gpu_utils, "use_nvidia_smi", return_value=NVIDIA_INDEX_CSV)
    @patch.object(gpu_utils, "use_rocm_smi")
    def test_nvidia_preferred_when_both_present(
        self, mock_rocm_smi, mock_nvidia_smi, mock_has_rocm, mock_has_amd, mock_has_nvidia
    ):
        assert gpu_utils.get_host_gpu_ids() == [0, 1]
        mock_rocm_smi.assert_not_called()

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=True)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=True)
    @patch.object(gpu_utils, "use_rocm_smi", return_value=ROCM_SHOWID_CSV)
    @patch.object(gpu_utils, "use_amd_smi")
    def test_rocmsmi_preferred_over_amd_smi_when_both_present(
        self, mock_use_amd, mock_use_rocm, mock_has_rocm, mock_has_amd, mock_has_nvidia
    ):
        # rocm-smi is a standalone CLI with no in-process Python bindings, so it
        # cannot hit the libamd_smi.so load failures amd-smi's ctypes bindings
        # can when called from a process that already has ROCm/HIP libraries
        # loaded (e.g. via torch) -- so it is tried first, with amd-smi kept as
        # a fallback.
        assert gpu_utils.get_host_gpu_ids() == [0, 1]
        mock_use_amd.assert_not_called()


class TestRocmSmiRealBody:
    """Exercises the real has_rocm_smi()/use_rocm_smi() bodies instead of mocking them out.

    Every other test class in this file mocks these two functions directly, so their
    real implementations (the shutil.which probe and the subprocess.run wrapper) never
    actually run under coverage.
    """

    @patch("shutil.which", return_value="/usr/bin/rocm-smi")
    def test_has_rocm_smi_true(self, mock_which):
        assert gpu_utils.has_rocm_smi() is True

    @patch("shutil.which", return_value=None)
    def test_has_rocm_smi_false(self, mock_which):
        assert gpu_utils.has_rocm_smi() is False

    @patch.object(gpu_utils, "has_rocm_smi", return_value=True)
    @patch("subprocess.run")
    def test_use_rocm_smi_success(self, mock_run, mock_has):
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = "line1\nline2"
        assert gpu_utils.use_rocm_smi(["--showid", "--csv"]) == ["line1", "line2"]

    @patch.object(gpu_utils, "has_rocm_smi", return_value=True)
    @patch("subprocess.run")
    def test_use_rocm_smi_raises_on_nonzero_rc(self, mock_run, mock_has):
        mock_run.return_value.returncode = 1
        mock_run.return_value.stderr = "boom"
        with pytest.raises(Exception):
            gpu_utils.use_rocm_smi(["--showid"])

    @patch.object(gpu_utils, "has_rocm_smi", return_value=False)
    def test_use_rocm_smi_none_when_absent(self, mock_has):
        assert gpu_utils.use_rocm_smi(["--showid"]) is None


class TestAmdSmiRealBody:
    """Exercises the real has_amd_smi()/use_amd_smi() bodies instead of mocking them out.

    TestAmdSmiPath above mocks use_amd_smi() directly for every case except rc==255
    and rc>0, so the real has_amd_smi() shutil.which probe and use_amd_smi()'s
    rc==0 JSON success/JSONDecodeError branches never actually ran under coverage.
    """

    @patch("shutil.which", return_value="/usr/bin/amd-smi")
    def test_has_amd_smi_true(self, mock_which):
        assert gpu_utils.has_amd_smi() is True

    @patch("shutil.which", return_value=None)
    def test_has_amd_smi_false(self, mock_which):
        assert gpu_utils.has_amd_smi() is False

    @patch.object(gpu_utils, "has_amd_smi", return_value=True)
    @patch("subprocess.run")
    def test_use_amd_smi_success_parses_json(self, mock_run, mock_has):
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = json.dumps(AMDSMI_LIST_JSON)
        assert gpu_utils.use_amd_smi(["list", "--json"]) == AMDSMI_LIST_JSON

    @patch.object(gpu_utils, "has_amd_smi", return_value=True)
    @patch("subprocess.run")
    def test_use_amd_smi_raises_on_malformed_json(self, mock_run, mock_has):
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = "not valid json"
        with pytest.raises(Exception):
            gpu_utils.use_amd_smi(["list", "--json"])


class TestInternalHelpersEdgeCases:
    """Edge-case branches in the CSV/column helpers that the higher-level tests above never hit."""

    def test_rocm_csv_rows_empty_lines(self):
        assert gpu_utils._rocm_csv_rows([]) == (None, [])

    def test_rocm_mem_col_missing_required_raises(self):
        with pytest.raises(RuntimeError):
            gpu_utils._rocm_mem_col(["device", "SomethingElse"], "total")

    @patch.object(gpu_utils, "has_nvidia_smi", return_value=False)
    @patch.object(gpu_utils, "has_amd_smi", return_value=False)
    @patch.object(gpu_utils, "has_rocm_smi", return_value=True)
    @patch.object(gpu_utils, "use_rocm_smi", return_value=["device,VRAM Total Memory (B)"])
    def test_rocm_gpu_mem_empty_when_no_card_rows(self, mock_smi, mock_rocm, mock_amd, mock_nvidia):
        assert gpu_utils.get_host_gpu_memory_total() == []
