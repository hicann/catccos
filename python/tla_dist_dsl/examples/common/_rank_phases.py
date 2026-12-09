# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Coordinate host phases in the distributed examples and their device tests."""

from contextlib import contextmanager
from math import prod


class RankPhases:
    def __init__(self, dist, world_size):
        self.dist = dist
        self.world_size = world_size
        self._failure = None

    @property
    def usable(self):
        return self._failure is None

    def gather(self, operation, value=None, error=None):
        if not self.usable:
            raise self._failure
        entries = [(operation, value, error)]
        if self.dist is not None:
            entries = [None] * self.world_size
            try:
                self.dist.all_gather_object(entries, (operation, value, error))
            except Exception as exc:
                self._failure = exc
                raise
        failures = [
            f"{phase} failed on rank {rank}: {message}"
            for rank, (phase, _, message) in enumerate(entries)
            if message is not None
        ]
        mismatch = any(phase != entries[0][0] for phase, _, _ in entries)
        if mismatch:
            failures.append(f"rank phases differ: {[phase for phase, _, _ in entries]}")
        if failures:
            failure = RuntimeError("\n".join(failures))
            if mismatch:
                self._failure = failure
            raise failure
        return [value for _, value, _ in entries]

    def run(self, operation, action, *args, uncertain_on_error=False):
        if not self.usable:
            raise self._failure
        result, error = None, None
        try:
            result = action(*args)
        except Exception as exc:  # noqa: BLE001 - send local failures to all ranks
            error = f"{type(exc).__name__}: {exc}"
        try:
            self.gather(operation, error=error)
        except Exception as exc:
            if uncertain_on_error:
                self._failure = exc
            raise
        return result

    def status(self, operation, action, *, uncertain_on_error=False):
        def checked():
            status = action()
            if status != 0:
                raise RuntimeError(f"status {status}")

        self.run(operation, checked, uncertain_on_error=uncertain_on_error)

    def agree(self, operation, value, *, uncertain_on_mismatch=False):
        values = self.gather(operation, value)
        if any(item != values[0] for item in values):
            failure = RuntimeError(f"{operation} differs across ranks: {values}")
            if uncertain_on_mismatch:
                self._failure = failure
            raise failure

    def broadcast(self, value):
        if self.dist is None:
            return value
        values = [value]
        try:
            self.dist.broadcast_object_list(values, src=0)
        except Exception as exc:
            self._failure = exc
            raise
        return values[0]


def tensor_spec(torch, shape, dtype):
    if not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
        raise ValueError(f"symmetric tensor shape must contain positive integers: {shape}")
    size = torch.empty((), dtype=dtype, device="cpu").element_size()
    return shape, str(dtype), prod(shape) * size


def validate_uid(uid):
    if not isinstance(uid, bytes) or not uid:
        raise ValueError("SHMEM unique ID must be nonempty bytes")


@contextmanager
def cleanup_after(cleanup):
    """Keep the body error primary when cleanup also raises."""
    try:
        yield
    except BaseException as error:
        try:
            cleanup()
        except Exception as cleanup_error:
            raise error from cleanup_error
        raise
    else:
        cleanup()
