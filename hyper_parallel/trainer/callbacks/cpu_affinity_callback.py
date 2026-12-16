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
"""Run adaptive CPU placement on completed optimizer steps."""

import os
from typing import Any

from hyper_parallel.components.cpu_affinity import CpuAffinity, a5_from_env, auto_from_env
from hyper_parallel.trainer.state import TrainerState
from .base import Callback


class CpuAffinityCallback(Callback):
    """Own one placement session per training run, independent of checkpoint step."""

    def __init__(self, trainer: Any, mode: str = "a5") -> None:
        super().__init__(trainer)
        self._mode = mode
        self._placement: CpuAffinity | None = None

    def on_train_begin(self, state: TrainerState, **kwargs: Any) -> None:
        """Reset samples even on in-process worker recovery."""
        self.close()
        pid = os.getpid()
        layout = auto_from_env(os.environ, pid) if self._mode == "auto" else a5_from_env(os.environ)
        if layout is not None:
            self._placement = CpuAffinity(pid, layout)

    def on_step_end(
        self, state: TrainerState, loss: float | None = None, loss_dict: dict[str, Any] | None = None,
        grad_norm: float | None = None, **kwargs: Any,
    ) -> None:
        """Audit child processes while this rank has a live profiler."""
        if self._placement is not None:
            self._placement.step(profiling=self.trainer.profiler_callback.profiler is not None)

    def on_train_end(self, state: TrainerState, **kwargs: Any) -> None:
        """Release the assignment before worker teardown."""
        self.close()

    def close(self) -> None:
        """Restore masks on normal completion and exception cleanup."""
        if self._placement is not None:
            self._placement.close()
            self._placement = None
