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
"""Coverage for adaptive placement without accelerator hardware."""

import os
import subprocess
import sys
import time
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from hyper_parallel.components.cpu_affinity import CpuLayout, CpuAffinity, a5_from_env, parse_cpus
from hyper_parallel.components.cpu_affinity.policy import HotPolicy, Task
from hyper_parallel.trainer.callbacks.cpu_affinity_callback import CpuAffinityCallback


class LayoutTest(unittest.TestCase):
    def test_domains(self):
        used = set(range(4))
        for rank in range(8):
            layout = CpuLayout.a5(rank)
            self.assertEqual(len({cpu // 8 for cpu in layout.hot}), 1)
            self.assertEqual(len(layout.training), 12)
            self.assertEqual(len(layout.background), 8 if rank == 2 else 12)
            self.assertTrue(used.isdisjoint(layout.training | layout.background))
            used.update(layout.training | layout.background)
        self.assertEqual(used, set(range(192)))

    def test_invalid(self):
        self.assertEqual(parse_cpus("1-3,8"), {1, 2, 3, 8})
        for value in ("3-1", "-1", "1,,2"):
            with self.assertRaises(ValueError):
                parse_cpus(value)
        with self.assertRaises(ValueError):
            CpuLayout(parse_cpus("0-7"), (1, 2, 3), parse_cpus("7-9"))
        with self.assertRaises(ValueError):
            a5_from_env({})

    @patch("hyper_parallel.components.cpu_affinity.planner._matches_a5", return_value=True)
    @patch("hyper_parallel.components.cpu_affinity.planner.resolve_domains", return_value=([], True))
    @patch("hyper_parallel.components.cpu_affinity.planner.CpuTopology.discover")
    def test_rank(self, _discover, _resolve, check):
        env = dict(LOCAL_WORLD_SIZE="8", LOCAL_RANK="2", RANK="10", WORLD_SIZE="16")
        self.assertEqual(a5_from_env(env), CpuLayout.a5(2))
        check.assert_called_once()
        with self.assertRaises(ValueError):
            a5_from_env(dict(env, ASCEND_RT_VISIBLE_DEVICES="1,0"))
        with self.assertRaises(ValueError):
            a5_from_env(dict(env, RANK="11"))


class PolicyTest(unittest.TestCase):
    def test_promotion_and_reuse(self):
        policy = HotPolicy(tuple(range(6)))
        tasks = [Task(1, tid, 0, name) for tid, name in enumerate(
            ("python", "acl_thread", "pt_autograd_0", "RT_RECYCLE", "release_thread", "python", "acl_thread"), 1)]
        main = tasks[0]
        samples = dict.fromkeys(tasks, (0, 0))
        policy.update(main, samples)
        self.assertFalse(policy.selected)
        samples = {task: (300_000_000, 0) for task in tasks[:-1]}
        samples[tasks[-1]] = (1, 0)
        with patch("pathlib.Path.read_text", return_value="futex_wait_queue"):
            policy.update(main, samples)
        self.assertEqual(policy.selected, dict(enumerate(tasks[:-1])))
        for index in (1, 2):
            samples = dict(samples)
            samples[tasks[-1]] = (index * 500_000_000, 0)
            policy.update(main, samples)
            self.assertEqual(policy.selected[1], tasks[1 if index == 1 else -1])
        policy.prune(set(tasks[:-1]) | {Task(1, 7, 10, "acl_thread")})
        self.assertFalse(policy.selected)

    def test_trainer_registration(self):
        from hyper_parallel.trainer import base

        trainer = SimpleNamespace(
            mesh=SimpleNamespace(dp_cp_mesh=None, sequence_parallel=False),
            model=object(),
            config=SimpleNamespace(
                checkpoint=SimpleNamespace(save_ckpt=True, save_hf_weights=False, restore_from=None),
                stress_detect=SimpleNamespace(op_stress_detect=SimpleNamespace(detection_interval=0)),
            ),
        )
        with ExitStack() as stack:
            for name in ("MoEMonitorCallback", "EnvironMeterCallback", "LoggingCallback", "EvaluateCallback",
                         "GarbageCollectionCallback", "ProfilerCallback", "CheckpointerCallback"):
                stack.enter_context(patch.object(base, name))
            stack.enter_context(patch.object(base, "get_device_type", return_value="npu"))
            stack.enter_context(patch.dict(os.environ, HP_CPU_AFFINITY="a5"))
            base.BaseTrainer._init_callbacks(trainer)
            self.assertIsInstance(trainer._callbacks[-1], CpuAffinityCallback)
            self.assertIs(trainer.cpu_affinity_callback, trainer._callbacks[-1])

    @patch("hyper_parallel.trainer.callbacks.cpu_affinity_callback.a5_from_env")
    @patch("hyper_parallel.trainer.callbacks.cpu_affinity_callback.CpuAffinity")
    def test_callback_restart(self, manager, _layout):
        trainer = SimpleNamespace(mesh=None, profiler_callback=SimpleNamespace(profiler=None))
        callback = CpuAffinityCallback(trainer)
        callback.on_train_begin(None)
        callback.on_step_end(None, loss=1.0)
        manager.return_value.step.assert_called_once_with(profiling=False)
        callback.on_train_begin(None)
        callback.on_train_end(None)
        callback.close()
        self.assertEqual(manager.return_value.close.call_count, 2)


_WORKER = """
import os, threading, time, subprocess, sys
def work(name):
    with open('/proc/thread-self/comm', 'w') as f:
        f.write(name)
    while True:
        time.sleep(0.001)
for name in ['acl_thread', 'pt_autograd_0', 'prof_sample']:
    threading.Thread(target=work, args=(name,), daemon=True).start()
child = subprocess.Popen([sys.executable, '-c',
    "import time; open('/proc/self/comm', 'w').write('pt_data_worker'); print('ready', flush=True); time.sleep(60)"],
    stdout=subprocess.PIPE)
child.stdout.readline()
time.sleep(0.1)
print(child.pid, flush=True)
time.sleep(60)
"""


@unittest.skipUnless(sys.platform == "linux" and len(os.sched_getaffinity(0)) >= 6, "requires six Linux CPUs")
class LiveWorkerTest(unittest.TestCase):
    def setUp(self):
        self.worker = subprocess.Popen([sys.executable, "-c", _WORKER], stdout=subprocess.PIPE, text=True)
        self.addCleanup(self.worker.stdout.close)
        self.addCleanup(self.worker.wait)
        self.addCleanup(self.worker.kill)
        self.child = int(self.worker.stdout.readline())
        self.addCleanup(self._stop_child)
        self.pid = self.worker.pid
        self.cpus = sorted(os.sched_getaffinity(self.pid))
        self.layout = CpuLayout(frozenset(self.cpus[:5]), tuple(self.cpus[:3]), frozenset(self.cpus[5:6]))
        self.tids = {Task.read(self.pid, int(tid)).name: int(tid) for tid in os.listdir(f"/proc/{self.pid}/task")}

    def _stop_child(self):
        try:
            os.kill(self.child, 15)
        except ProcessLookupError:
            pass

    def test_running_worker(self):
        controller = CpuAffinity(self.pid, self.layout)
        controller.step()
        self.assertEqual(os.sched_getaffinity(self.tids["prof_sample"]), self.layout.background)
        self.assertEqual(os.sched_getaffinity(self.child), self.layout.background)
        time.sleep(0.1)
        controller.step()
        controller.step()
        self.assertEqual(controller.hot_threads, dict(zip(self.layout.hot, (
            self.pid, self.tids["acl_thread"], self.tids["pt_autograd_0"]))))
        for cpu, tid in controller.hot_threads.items():
            self.assertEqual(os.sched_getaffinity(tid), {cpu})
        controller.close()
        controller.close()
        self.assertEqual(os.sched_getaffinity(self.child), set(self.cpus))
        for tid in self.tids.values():
            self.assertEqual(os.sched_getaffinity(tid), set(self.cpus))

    def test_partial_failure(self):
        controller = CpuAffinity(self.pid, self.layout)
        real = os.sched_setaffinity
        writes = []

        def fail_second(tid, mask):
            writes.append(tid)
            if len(writes) == 2:
                raise PermissionError
            real(tid, mask)

        with patch("os.sched_setaffinity", side_effect=fail_second), self.assertRaises(PermissionError):
            controller.step()
        for tid in self.tids.values():
            self.assertEqual(os.sched_getaffinity(tid), set(self.cpus))
