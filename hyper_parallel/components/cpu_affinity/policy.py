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
"""Select active training threads from pairs of scheduler samples."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    """Thread identity, including kernel start time to detect TID reuse."""

    pid: int
    tid: int
    start: int
    name: str

    @property
    def path(self) -> Path:
        """Return the task path under the owning process."""
        return Path(f"/proc/{self.pid}/task/{self.tid}")

    @classmethod
    def read(cls, pid: int, tid: int) -> "Task":
        """Read comm and field 22 even when comm contains parentheses."""
        stat = Path(f"/proc/{pid}/task/{tid}/stat").read_text()
        comm, fields = stat.rsplit(")", 1)
        return cls(pid, tid, int(fields.split()[19]), comm.split("(", 1)[1])

    def sample(self) -> tuple[int, int]:
        """Return cumulative execution and run queue wait times in nanoseconds."""
        run, wait, *_ = (self.path / "schedstat").read_text().split()
        return int(run), int(wait)


def _worker(task: Task, run: int, wait: int) -> bool:
    if task.name != "python" or run < 200_000_000 or wait * 2 > run:
        return False
    try:
        return (task.path / "wchan").read_text().strip() not in ("", "0", "hrtimer_nanosleep")
    except OSError:
        return False


_ROLES = (("acl_thread", 1), ("pt_autograd_", 1), ("RT_RECYCLE", 50_000_000), ("release_thread", 10_000_000))


class HotPolicy:
    """Keep stable hot slots and require two consecutive challenges to replace a live owner."""

    def __init__(self, slots: tuple[int, ...]) -> None:
        self.slots = slots
        self.selected: dict[int, Task] = {}
        self._pending: dict[int, Task] = {}
        self._previous: dict[Task, tuple[int, int]] = {}

    def prune(self, live: set[Task]) -> None:
        """Release exited threads and drop the entire assignment if a required role vanished."""
        self.selected = {cpu: task for cpu, task in self.selected.items() if task in live}
        if not all(cpu in self.selected for cpu in self.slots[:3]):
            self.selected.clear()
            self._pending.clear()

    def update(self, main: Task, current: dict[Task, tuple[int, int]]) -> None:
        """Select the busiest matching thread per role using only stable identities."""
        previous, self._previous = self._previous, current
        candidates = {}
        for task, (run, wait) in current.items():
            if task == main or task not in previous:
                continue
            run -= previous[task][0]
            wait -= previous[task][1]
            for index, (prefix, threshold) in enumerate(_ROLES, 1):
                if task.name.startswith(prefix) and run >= threshold:
                    break
            else:
                if len(self.slots) < 6 or not _worker(task, run, wait):
                    continue
                index = 5
            if index < len(self.slots):
                candidates.setdefault(self.slots[index], []).append((run, task.tid, task))

        if not self.selected and not all(cpu in candidates for cpu in self.slots[1:3]):
            return
        self.selected[self.slots[0]] = main
        pending = {}
        for cpu, group in candidates.items():
            winner = max(group)[2]
            if cpu not in self.selected or self._pending.get(cpu) == winner:
                self.selected[cpu] = winner
            elif self.selected[cpu] != winner:
                pending[cpu] = winner
        self._pending = pending
