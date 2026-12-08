# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CATCCOS communication operations, compilation and SHMEM runtime."""

from . import amo, collective, direct, distributed, mem, params, rma
from ._version import __version__
from .compiler import compile

_DEVICE_EXPORTS = {
    name: getattr(module, name)
    for module in (amo, collective, direct, mem, rma)
    for name in module.__all__
    if not (module is rma and name == "batch")
}
globals().update(_DEVICE_EXPORTS)

__all__ = [  # noqa: PLE0604 - exports include device module APIs
    *_DEVICE_EXPORTS,
    "__version__",
    "amo",
    "collective",
    "compile",
    "direct",
    "distributed",
    "mem",
    "params",
    "rma",
]
