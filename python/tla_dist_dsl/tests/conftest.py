# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fixtures shared by CATCCOS compiler tests."""

import pytest


@pytest.fixture
def kernel_cache(tmp_path, monkeypatch):
    from catlass import bc_compile

    # Keep CATLASS's initialized bitcode available inside the isolated kernel cache.
    (tmp_path / "bc").symlink_to(bc_compile._resolve_cache_dir(), target_is_directory=True)
    monkeypatch.setenv("CATLASS_DSL_CACHE_DIR", str(tmp_path))
    return tmp_path
