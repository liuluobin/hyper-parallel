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
"""Runtime CPU placement scoped to one training worker."""

import logging
import os
import time
from pathlib import Path

from .layout import CpuLayout
from .policy import HotPolicy, Task

_LOG = logging.getLogger(__name__)
_GONE = (ProcessLookupError, FileNotFoundError)


def _collector(name: str) -> bool:
    return name.startswith("MSVP_") or name in ("prof_sample", "DynMonitorProc")


def _tasks(pid: int) -> set[Task]:
    tasks = set()
    for tid in os.listdir(f"/proc/{pid}/task"):
        try:
            tasks.add(Task.read(pid, int(tid)))
        except _GONE:
            continue
    return tasks


def _same_thread(task: Task) -> bool:
    return Task.read(task.pid, task.tid).start == task.start


class CpuAffinity:
    """Sample and bind one local process. Call close on the same controller when done.

    Args:
        pid: Training worker PID in the controller's PID namespace.
        layout: CPU allocation reserved by the caller for this worker.
        all_children: Include unnamed descendants such as asynchronous trace parsers.
    """

    def __init__(self, pid: int, layout: CpuLayout, *, all_children: bool = False) -> None:
        if pid <= 0 or Path(f"/proc/{pid}").stat().st_uid != os.geteuid():
            raise ValueError("Expected a worker PID owned by the current user")
        self.pid = pid
        self.layout = layout
        self.all_children = all_children
        self._main = Task.read(pid, pid)
        self._main.sample()
        if not (layout.training | layout.background) <= os.sched_getaffinity(pid):
            raise ValueError("CPU pools exceed the target main thread's initial allowed CPUs")
        self._policy = HotPolicy(layout.hot)
        self._original: dict[tuple[int, int, int], tuple[Task, set[int]]] = {}
        self._tick = 0
        self._owners: set[Task] = set()
        self._closed = False

    @property
    def hot_threads(self) -> dict[int, int]:
        """Return the current CPU to TID assignment."""
        return {cpu: task.tid for cpu, task in self._policy.selected.items()}

    def _bind(self, task: Task, target: frozenset[int]) -> int:
        before = os.sched_getaffinity(task.tid)
        if before == target or Task.read(task.pid, task.tid) != task:
            return 0
        key = (task.pid, task.tid, task.start)
        self._original.setdefault(key, (task, before))
        os.sched_setaffinity(task.tid, target)
        if os.sched_getaffinity(task.tid) != target:
            raise RuntimeError(f"CPU affinity readback failed for TID {task.tid}")
        return 1

    def _background(self, live: set[Task], full: bool) -> int:
        pool = self.layout.background
        if not pool:
            return 0
        owners = set()
        moved = 0
        parents = [task for task in live if full or task in self._owners or task.tid == self.pid]
        visited = {self.pid}
        while parents:
            parent = parents.pop()
            try:
                children = (parent.path / "children").read_text().split()
                if children and parent.pid == self.pid:
                    owners.add(parent)
            except _GONE:
                continue
            for child in children:
                pid = int(child)
                if pid in visited:
                    continue
                visited.add(pid)
                try:
                    if Path(f"/proc/{pid}").stat().st_uid != os.geteuid():
                        continue
                    leader = Task.read(pid, pid)
                    data = leader.name.startswith("pt_data")
                    if parent.pid == self.pid and not (self.all_children or data or _collector(leader.name)):
                        continue
                    tasks = _tasks(pid)
                    if leader not in tasks or child not in (parent.path / "children").read_text().split():
                        continue
                    parents.extend(tasks)
                    mask = os.sched_getaffinity(pid)
                    target = frozenset(mask) if data and mask <= pool else pool
                    for task in tasks:
                        try:
                            moved += self._bind(task, target)
                        except _GONE:
                            continue
                except _GONE:
                    continue
        self._owners = owners
        return moved

    def step(self, *, profiling: bool = False) -> None:
        """Advance one optimizer step or external timer tick. Roll back on failure."""
        if self._closed:
            raise RuntimeError("CPU placement is closed")
        try:
            self._advance(profiling)
        except (OSError, ValueError, RuntimeError, IndexError):
            self.close()
            raise

    def _advance(self, profiling: bool) -> None:
        start = time.monotonic_ns()
        live = _tasks(self.pid)
        main = next((task for task in live if task.tid == self.pid), None)
        if main is None or main.start != self._main.start:
            raise ProcessLookupError(f"Training worker {self.pid} exited or changed identity")
        self._main = main
        self._tick += 1
        tick = self._tick
        previous = self.hot_threads
        self._policy.prune(live)
        sample = tick in (1, 3, 5, 7, 8, 12) or (tick > 12 and tick % 10 == 0)
        if sample:
            current = {}
            for task in live:
                try:
                    current[task] = task.sample()
                except _GONE:
                    continue
            self._policy.update(self._main, current)
            if tick == 7 and not self._policy.selected:
                _LOG.warning("PID %s has no active ACL/autograd pair, retaining the training pool", self.pid)
        hot = {task: frozenset([cpu]) for cpu, task in self._policy.selected.items()}
        aux = self.layout.training.difference(self._policy.selected)
        moved = 0
        for task in live:
            target = hot.get(task, aux)
            if self.layout.background and _collector(task.name):
                target = self.layout.background
            try:
                moved += self._bind(task, target)
            except _GONE:
                continue
        moved += self._background(live, sample or profiling or tick == 4)
        if sample:
            for key, (task, _) in list(self._original.items()):
                try:
                    if _same_thread(task):
                        continue
                except _GONE:
                    pass
                del self._original[key]
        if moved or previous != self.hot_threads or tick in (1, 3, 12):
            _LOG.info("CPU placement pid=%d tick=%d hot=%s aux=%s moved=%d cost_ns=%d",
                      self.pid, tick, self.hot_threads, sorted(aux), moved, time.monotonic_ns() - start)

    def close(self) -> None:
        """Restore surviving threads to the masks observed before their first change."""
        self._closed = True
        self._policy.prune(set())
        for key, (task, mask) in list(self._original.items()):
            try:
                if _same_thread(task):
                    os.sched_setaffinity(task.tid, mask)
                    if os.sched_getaffinity(task.tid) != mask:
                        raise RuntimeError("Partial CPU mask restoration")
            except _GONE:
                pass
            except (OSError, RuntimeError):
                _LOG.exception("Could not restore CPU affinity for TID %d", task.tid)
                continue
            del self._original[key]
