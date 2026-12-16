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
"""Linux CPU domains visible to the target worker."""

import os
from dataclasses import dataclass
from pathlib import Path

from .layout import parse_cpus


@dataclass(frozen=True)
class CpuTopology:
    """Online NUMA domains, effective core representatives, socket and cache membership."""

    nodes: dict[int, frozenset[int]]
    available: frozenset[int]
    sockets: dict[int, int]
    caches: tuple[frozenset[int], ...]

    @classmethod
    def discover(cls, pid: int, reserved: frozenset[int], root: Path = Path("/sys/devices/system")) -> "CpuTopology":
        """Intersect online CPUs with the target mask, using one hardware thread per core."""
        online = parse_cpus((root / "cpu/online").read_text().strip())
        nodes = {int(path.parent.name[4:]): parse_cpus(path.read_text().strip()) & online
                 for path in (root / "node").glob("node[0-9]*/cpulist") if path.read_text().strip()}
        if not nodes or frozenset().union(*nodes.values()) != online or sum(map(len, nodes.values())) != len(online):
            raise ValueError("Incomplete NUMA topology")
        allowed = online.intersection(os.sched_getaffinity(pid)).difference(reserved)
        cores = set()
        sockets = {}
        caches = set()
        for cpu in sorted(allowed):
            base = root / f"cpu/cpu{cpu}"
            siblings = parse_cpus((base / "topology/thread_siblings_list").read_text().strip())
            if siblings & (cores | reserved):
                continue
            cores.add(cpu)
            socket = int((base / "topology/physical_package_id").read_text())
            if socket >= 0:
                sockets[cpu] = socket
            for entry in (base / "cache").glob("index*"):
                if (entry / "level").read_text().strip() == "3":
                    caches.add(parse_cpus((entry / "shared_cpu_list").read_text().strip()))
        if not cores:
            raise ValueError("Empty CPU budget")
        return cls(nodes, frozenset(cores), sockets, tuple(sorted(caches, key=min)))
