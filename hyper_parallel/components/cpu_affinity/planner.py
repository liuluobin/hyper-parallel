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
"""Deterministic per-node CPU planning for Ascend training workers."""

import logging
import os
from typing import Mapping

from .layout import CpuLayout, parse_cpus
from .npu_topology import resolve_domains
from .topology import CpuTopology

_LOG = logging.getLogger(__name__)


def _split(cpus: list[int], ranks: list[int]) -> dict[int, frozenset[int]]:
    width, extra = divmod(len(cpus), len(ranks))
    result = {}
    offset = 0
    for index, rank in enumerate(ranks):
        end = offset + width + int(index < extra)
        result[rank] = frozenset(cpus[offset:end])
        offset = end
    return result


def _ordered(pool: frozenset[int], cpu: CpuTopology) -> list[int]:
    ordered = []
    for cache in cpu.caches:
        ordered.extend(sorted(pool & cache))
        pool = pool - cache
    return ordered + sorted(pool)


def _layout(pool: frozenset[int], spare: frozenset[int], cpu: CpuTopology) -> CpuLayout:
    size = len(pool)
    if size < 4:
        raise ValueError("Fewer than four available physical cores per rank")
    count = 2 if size < 6 else 3 if size < 12 else 6
    groups = [sorted(pool & cache) for cache in cpu.caches]
    best = max(groups, key=len, default=[])
    hot = tuple((best + sorted(pool.difference(best)))[:count])
    if not spare and size >= 16:
        # Reserve a local background pool only when sufficient auxiliary capacity remains.
        width = max(12, size // 2) if size >= 24 else 14
        spare = frozenset(sorted(pool.difference(hot))[width - count:])
        pool = pool - spare
    return CpuLayout(pool, hot, spare)


def _matches_a5(cpu: CpuTopology, domains: list[frozenset[int]]) -> bool:
    if len(domains) != 8 or cpu.available != set(range(192)):
        return False
    if cpu.nodes != {i: frozenset(range(48 * i, 48 * (i + 1))) for i in range(4)}:
        return False
    for rank, domain in enumerate(domains):
        layout = CpuLayout.a5(rank)
        if domain != cpu.nodes[1 if 2 <= rank <= 5 else 3]:
            return False
        if not any(len(cache) == 8 and set(layout.hot) <= cache for cache in cpu.caches):
            return False
        packages = {cpu.sockets.get(core) for core in layout.training | layout.background}
        if None in packages or len(packages) != 1:
            return False
    return True


def plan_layouts(cpu: CpuTopology, domains: list[frozenset[int]], *, a5: bool = False) -> list[CpuLayout]:
    """Plan all local ranks together; reject ambiguous, partly overlapping affinity domains."""
    if not domains:
        raise ValueError("Expected at least one local device")
    if a5 and _matches_a5(cpu, domains):
        return [CpuLayout.a5(rank) for rank in range(8)]
    groups = {}
    occupied = frozenset()
    online = frozenset().union(*cpu.nodes.values())
    for rank, domain in enumerate(domains):
        if not domain or not domain <= online:
            raise ValueError("Invalid CPU affinity domain")
        if domain not in groups and occupied & domain:
            raise ValueError("Partly overlapping affinity domains require an explicit device map")
        groups.setdefault(domain, []).append(rank)
        occupied |= domain
    pools = {}
    for domain, ranks in groups.items():
        pools.update(_split(_ordered(cpu.available & domain, cpu), ranks))
    socket_ranks = {}
    for rank, pool in sorted(pools.items()):
        packages = {cpu.sockets.get(core) for core in pool}
        if len(packages) == 1 and None not in packages:
            socket_ranks.setdefault(next(iter(packages)), []).append(rank)
    spares = {}
    for socket, ranks in socket_ranks.items():
        idle = frozenset(core for core in cpu.available - occupied if cpu.sockets.get(core) == socket)
        if len(idle) >= len(ranks):
            spares.update(_split(_ordered(idle, cpu), ranks))
    return [_layout(pools[i], spares.get(i, frozenset()), cpu) for i in range(len(domains))]


def _devices(env: Mapping[str, str]) -> tuple[int, list[int]]:
    rank = int(env.get("LOCAL_RANK", "-1"))
    size = int(env.get("LOCAL_WORLD_SIZE", "0"))
    if not 0 <= rank < size <= 1024:
        raise ValueError("Missing or inconsistent LOCAL_RANK and LOCAL_WORLD_SIZE")
    if env.get("TASKSET_CPU_AFFINITY") or env.get("CPU_AFFINITY_CONF", "") not in ("", "0", "1,npu_affine:1"):
        raise ValueError("Conflicting external affinity policy")
    visible = env.get("ASCEND_RT_VISIBLE_DEVICES")
    ids = list(range(size)) if visible is None else [int(item) for item in visible.split(",")]
    if len(ids) < size or min(ids) < 0 or len(set(ids)) != len(ids):
        raise ValueError("Invalid or per-worker device remapping")
    return rank, ids[:size]


def auto_from_env(env: Mapping[str, str], pid: int) -> CpuLayout | None:
    """Plan from the worker's environment and effective mask, leaving unknown topologies untouched."""
    try:
        rank, devices = _devices(env)
        reserved = env.get("HP_CPU_AFFINITY_RESERVED", "")
        topology = CpuTopology.discover(pid, parse_cpus(reserved) if reserved else frozenset())
        domains, a5 = resolve_domains(devices, topology, env.get("HP_CPU_AFFINITY_MAP", ""),
                                      env.get("HP_CPU_AFFINITY_PROFILE", ""))
        layouts = plan_layouts(topology, domains, a5=a5 and devices == list(range(8)))
        _LOG.info("CPU affinity pid=%d local_rank=%d device=%d layout=%s", pid, rank, devices[rank], layouts[rank])
        return layouts[rank]
    except (ValueError, OSError, AttributeError) as error:
        _LOG.warning("Skipping automatic CPU affinity for PID %d: %s", pid, error)
        return None


def a5_from_env(env: Mapping[str, str], pid: int | None = None) -> CpuLayout:
    """Validate the target worker's torchrun environment and host before placement."""
    local = int(env.get("LOCAL_RANK", "-1"))
    rank = int(env.get("RANK", "-1"))
    world = int(env.get("WORLD_SIZE", "0"))
    if env.get("LOCAL_WORLD_SIZE") != "8" or world % 8 or not 0 <= rank < world or rank % 8 != local:
        raise ValueError("Expected complete eight-worker nodes with contiguous torchrun ranks")
    devices = "0,1,2,3,4,5,6,7"
    if env.get("ASCEND_RT_VISIBLE_DEVICES", devices) != devices or env.get("TASKSET_CPU_AFFINITY"):
        raise ValueError("Device remapping or external taskset policy detected")
    if env.get("CPU_AFFINITY_CONF", "") not in ("", "0", "1,npu_affine:1"):
        raise ValueError("Conflicting CPU_AFFINITY_CONF")
    topology = CpuTopology.discover(os.getpid() if pid is None else pid, frozenset())
    domains, a5 = resolve_domains(list(range(8)), topology)
    if not a5 or not _matches_a5(topology, domains):
        raise ValueError("Expected the full A5 950DT topology and CPU mask")
    return CpuLayout.a5(local)
