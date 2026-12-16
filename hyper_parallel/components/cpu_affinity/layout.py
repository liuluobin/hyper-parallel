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
"""CPU budgets for one Linux training process."""

import re
from dataclasses import dataclass


def parse_cpus(value: str) -> frozenset[int]:
    """Parse Linux CPU list syntax, including disjoint ranges."""
    cpus = set()
    for part in value.split(","):
        if not re.fullmatch(r"[0-9]+(-[0-9]+)?", part):
            raise ValueError(f"Invalid CPU list: {value}")
        bounds = part.split("-")
        first, last = int(bounds[0]), int(bounds[-1])
        if first > last or last > 65535:
            raise ValueError(f"Invalid CPU range: {part}")
        cpus.update(range(first, last + 1))
    return frozenset(cpus)


@dataclass(frozen=True)
class CpuLayout:
    """Disjoint training and background pools, with ordered hot slots inside training."""

    training: frozenset[int]
    hot: tuple[int, ...]
    background: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        if not 2 <= len(self.hot) <= 6 or len(set(self.hot)) != len(self.hot):
            raise ValueError("Expected 2 to 6 distinct hot CPUs")
        if not set(self.hot) < self.training or self.training & self.background:
            raise ValueError("Reserve auxiliary CPUs and keep background CPUs separate")
        if min(self.training | self.background) < 0:
            raise ValueError("CPU IDs must be nonnegative")

    @classmethod
    def a5(cls, local_rank: int) -> "CpuLayout":
        """Build a 950DT layout after node validation."""
        if not 0 <= local_rank < 8:
            raise ValueError("Expected an eight-device local rank")
        first = (144, 156, 48, 60, 72, 84, 168, 180)[local_rank]
        start = first + (-first % 8) + 1
        return cls(frozenset(range(first, first + 12)), tuple(range(start, start + 6)),
                   frozenset(range(max(4, first - 48), first - 36)))
