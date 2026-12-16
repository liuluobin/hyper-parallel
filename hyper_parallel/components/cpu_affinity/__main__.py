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
"""Attach to a running training worker by PID and restore masks on termination."""

import argparse
import logging
import math
import signal
from pathlib import Path
from threading import Event

from .layout import CpuLayout, parse_cpus
from .manager import CpuAffinity
from .planner import a5_from_env, auto_from_env
from .policy import Task


def main() -> None:
    """Run a foreground controller for one worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True, help="training worker PID, not the launcher")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--auto", action="store_true", help="plan from the worker's NPU and CPU topology")
    parser.add_argument("--device-map", help="JSON map of logical device IDs to CPU lists")
    parser.add_argument("--reserved", help="CPU list excluded from automatic placement")
    mode.add_argument("--a5", action="store_true", help="infer rank from target torchrun environment")
    mode.add_argument("--training", help="reserved training CPU list, e.g. 144-155")
    parser.add_argument("--hot", help="2-6 hot CPUs inside --training")
    parser.add_argument("--background", help="separate CPU list for collectors and data workers")
    parser.add_argument("--all-children", action="store_true", help="move all same-user descendants to background")
    parser.add_argument("--interval", type=float, default=2.0, help="seconds between samples")
    parser.add_argument("--dry-run", action="store_true", help="validate and print layout without writing affinity")
    args = parser.parse_args()
    if args.pid <= 0 or not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("PID and interval must be positive")
    if ((args.a5 or args.auto) and (args.hot or args.background)) or (args.training is not None and not args.hot):
        parser.error("use --auto or --a5 alone or --training with --hot and optional --background")
    if not args.auto and (args.device_map or args.reserved):
        parser.error("--device-map and --reserved require --auto")
    logging.basicConfig(level=logging.INFO)
    target = Task.read(args.pid, args.pid)
    raw = Path(f"/proc/{args.pid}/environ").read_bytes().decode(errors="replace")
    env = dict(entry.split("=", 1) for entry in raw.split("\0") if "=" in entry)
    if env.get("HP_CPU_AFFINITY", env.get("HP_CPU_PLACEMENT")) in ("auto", "a5") and not args.dry_run:
        parser.error("target already configured for Trainer placement")
    if args.auto:
        if args.device_map is not None:
            env["HP_CPU_AFFINITY_MAP"] = args.device_map
        if args.reserved is not None:
            env["HP_CPU_AFFINITY_RESERVED"] = args.reserved
        layout = auto_from_env(env, args.pid)
        if layout is None:
            return
    elif args.a5:
        layout = a5_from_env(env, args.pid)
    else:
        layout = CpuLayout(parse_cpus(args.training), tuple(sorted(parse_cpus(args.hot))),
                           parse_cpus(args.background) if args.background else frozenset())
    if args.all_children and not layout.background:
        parser.error("--all-children requires a background pool")
    placement = CpuAffinity(args.pid, layout, all_children=args.all_children)
    if Task.read(args.pid, args.pid) != target:
        parser.error("target changed during validation")
    print(f"PID {args.pid} {layout}", flush=True)
    if args.dry_run:
        return
    stop = Event()

    def request_stop(_signum, _frame):
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        while not stop.is_set():
            placement.step()
            stop.wait(args.interval)
    except (FileNotFoundError, ProcessLookupError):
        if Path(f"/proc/{args.pid}").exists():
            raise
    finally:
        placement.close()


if __name__ == "__main__":
    main()
