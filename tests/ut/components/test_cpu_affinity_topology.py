# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Topology and planning tests that require no accelerator drivers."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hyper_parallel.components.cpu_affinity import CpuLayout, CpuTopology, auto_from_env, plan_layouts
from hyper_parallel.components.cpu_affinity.npu_topology import resolve_domains
from hyper_parallel.components.cpu_affinity.policy import HotPolicy, Task
from hyper_parallel.trainer.callbacks.cpu_affinity_callback import CpuAffinityCallback


def _host(nodes, width, cache=8):
    total = nodes * width
    return CpuTopology(
        {i: frozenset(range(i * width, (i + 1) * width)) for i in range(nodes)},
        frozenset(range(total)), {i: i // (2 * width) for i in range(total)},
        tuple(frozenset(range(i, min(total, i + cache))) for i in range(0, total, cache)),
    )


class PlannerTest(unittest.TestCase):
    def test_a5(self):
        host = _host(4, 48)
        domains = [host.nodes[i] for i in (3, 3, 1, 1, 1, 1, 3, 3)]
        self.assertEqual(plan_layouts(host, domains, a5=True), [CpuLayout.a5(i) for i in range(8)])

    def test_budgets(self):
        for size, hot, aux, background in [(4, 2, 2, 0), (6, 3, 3, 0), (8, 3, 5, 0), (12, 6, 6, 0),
                                           (16, 6, 8, 2), (24, 6, 6, 12), (32, 6, 10, 16)]:
            with self.subTest(size=size):
                host = _host(1, size)
                layout, = plan_layouts(host, [host.nodes[0]])
                self.assertEqual((len(layout.hot), len(layout.training) - len(layout.hot), len(layout.background)),
                                 (hot, aux, background))

    def test_uneven_sharing_and_sockets(self):
        host = _host(4, 25)
        layouts = plan_layouts(host, [host.nodes[0], host.nodes[2], host.nodes[0]])
        used = set()
        for rank, layout in enumerate(layouts):
            node = 2 if rank == 1 else 0
            self.assertLessEqual(layout.training, host.nodes[node])
            self.assertLessEqual(layout.background, host.nodes[node + 1])
            self.assertFalse(used & (layout.training | layout.background))
            used.update(layout.training | layout.background)
            self.assertEqual(len({i // 8 for i in layout.hot}), 1)
        self.assertEqual(used, host.available)

    def test_invalid_plans(self):
        host = _host(2, 12)
        for domains in ([host.nodes[0]] * 4, [host.nodes[0], frozenset(range(6, 18))]):
            with self.assertRaises(ValueError):
                plan_layouts(host, domains)

    def test_small_budget(self):
        policy = HotPolicy((1, 2))
        main, acl = Task(1, 1, 1, "python"), Task(1, 2, 1, "acl_thread")
        policy.update(main, {main: (0, 0), acl: (0, 0)})
        policy.update(main, {main: (1, 0), acl: (1, 0)})
        self.assertEqual(policy.selected, {1: main, 2: acl})

    @patch("hyper_parallel.components.cpu_affinity.planner.CpuTopology.discover")
    def test_visible_order(self, discover):
        discover.return_value = _host(2, 12)
        env = dict(LOCAL_RANK="0", LOCAL_WORLD_SIZE="2", ASCEND_RT_VISIBLE_DEVICES="3,1",
                   HP_CPU_AFFINITY_MAP='{"1":"0-11","3":"12-23"}')
        self.assertEqual(auto_from_env(env, 1).training, frozenset(range(12, 24)))
        for devices in ("1", "1,1", "-1,0", "0,2"):
            self.assertIsNone(auto_from_env(dict(env, ASCEND_RT_VISIBLE_DEVICES=devices), 1))

    @patch("hyper_parallel.trainer.callbacks.cpu_affinity_callback.auto_from_env", return_value=None)
    @patch("hyper_parallel.trainer.callbacks.cpu_affinity_callback.CpuAffinity")
    def test_unavailable_auto_skips_callback(self, affinity, _probe):
        callback = CpuAffinityCallback(SimpleNamespace(mesh=None), "auto")
        callback.on_train_begin(None)
        callback.on_step_end(None)
        callback.close()
        affinity.assert_not_called()


class DiscoveryTest(unittest.TestCase):
    @patch("os.sched_getaffinity", return_value={1, 2, 3, 4, 5, 6})
    def test_smt_reserved_and_cpuset(self, _mask):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cpu").mkdir()
            (root / "cpu/online").write_text("0-7")
            (root / "node/node0").mkdir(parents=True)
            (root / "node/node0/cpulist").write_text("0-7")
            for i in range(8):
                base = root / f"cpu/cpu{i}/topology"
                base.mkdir(parents=True)
                (base / "physical_package_id").write_text("0")
                (base / "thread_siblings_list").write_text(f"{i // 2 * 2}-{i // 2 * 2 + 1}")
            self.assertEqual(CpuTopology.discover(123, frozenset({2}), root).available, {1, 4, 6})

    @patch("hyper_parallel.components.cpu_affinity.npu_topology._smi")
    def test_smi(self, smi):
        cpu = _host(2, 16)
        smi.side_effect = ["Phy-ID0 X SYS 0-15\nPhy-ID2 SYS X 16-31", "", "0 0 1 0 Ascend910\n1 0 0 2 Ascend910"]
        self.assertEqual(resolve_domains([0, 1], cpu)[0], [cpu.nodes[1], cpu.nodes[0]])
        smi.side_effect = ["NPU0 X SYS 0-15\nNPU1 SYS X 16-31", "Ascend950", ""]
        self.assertEqual(resolve_domains([1, 0], cpu), ([cpu.nodes[1], cpu.nodes[0]], True))

    @patch("hyper_parallel.components.cpu_affinity.npu_topology._smi")
    def test_pci_or_profile(self, smi):
        cpu = _host(2, 16)
        smi.side_effect = ["Phy-ID2 X SYS", "| 1  2 | 0000:9D:00.0 |", "0 1 0 2 Ascend910"] * 3
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bus = root / "0000:9d:00.0"
            bus.mkdir()
            (bus / "numa_node").write_text("1")
            self.assertEqual(resolve_domains([0], cpu, pci=root)[0], [cpu.nodes[1]])
            (bus / "numa_node").write_text("-1")
            (bus / "local_cpulist").write_text("0-31")
            with self.assertRaises(ValueError):
                resolve_domains([0], cpu, pci=root)
            self.assertEqual(resolve_domains([0], cpu, profile='{"0":"0-15"}', pci=root)[0], [cpu.nodes[0]])
