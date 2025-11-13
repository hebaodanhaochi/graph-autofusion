#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and contiditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------------------

import ctypes
import os
import sys
import contextlib
from pathlib import Path
from datetime import datetime
import shutil
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from third_party.acl.acl_wrapper import acl

def print_float_array_ptr(float_array_ptr, count=20):
    """
    打印float数组指针指向的数据

    Args:
        float_array_ptr: ctypes float数组指针
        count: 要打印的元素数量，如果为None则打印全部
    """
    if float_array_ptr is None:
        print("指针为None")
        return

    # 获取数组内容
    array_content = float_array_ptr.contents

    # 确定要打印的元素数量
    if count is None:
        count = len(array_content)
    else:
        count = min(count, len(array_content))

    print(f"浮点数组 (前{count}个元素):")
    for i in range(count):
        print(f"  [{i}] = {array_content[i]}")

def write_data_to_host_memory(host_ptr, size):
    float_size = size // 4
    float_array_ptr = ctypes.cast(host_ptr, ctypes.POINTER(ctypes.c_float * float_size))

    if hasattr(float_array_ptr.contents, '__getitem__'):
        for i in range(float_size):
            float_array_ptr.contents[i] = i % 256

    print_float_array_ptr(float_array_ptr)
    return float_array_ptr


def read_binary_file_to_buffer(file_path):
    """读取二进制文件到ctypes缓冲区，返回void*指针和大小"""
    with open(file_path, 'rb') as f:
        data = f.read()

    # 获取文件大小
    file_size = len(data)

    # 创建ctypes缓冲区
    buffer = (ctypes.c_ubyte * file_size)()

    # 将数据复制到缓冲区
    ctypes.memmove(buffer, data, file_size)
    c_pointer = ctypes.cast(buffer, ctypes.c_void_p)

    return c_pointer.value, file_size


GLOBAL_MEMORY = dict()
def allocat_memory_with_reuse(mem_size, mem_reuse_key: str):
    global GLOBAL_MEMORY
    if mem_reuse_key in GLOBAL_MEMORY:
        return acl.ACL_SUCCESS, GLOBAL_MEMORY[mem_reuse_key]

    ret, mem_ptr = acl.aclrt_malloc_align32(mem_size, acl.aclrt_mem_malloc_policy.ACL_MEM_MALLOC_HUGE_FIRST)
    assert ret == acl.ACL_SUCCESS, f"aclrt_malloc_align32 failed, ret: {ret}"
    GLOBAL_MEMORY[mem_reuse_key] = mem_ptr
    return ret, mem_ptr

def free_all_memorys():
    global GLOBAL_MEMORY
    for mem_reuse_key in GLOBAL_MEMORY:
        ret = acl.aclrt_free(GLOBAL_MEMORY[mem_reuse_key])
        assert ret == acl.ACL_SUCCESS, f"aclrt_free failed, ret: {ret}"
    GLOBAL_MEMORY.clear()
    return acl.ACL_SUCCESS

class SkCompileContext:
    def __init__(self, need_clean: bool = True):
        example_root = Path(os.path.dirname(os.path.abspath(__file__)))
        base_dir = example_root / "generated"
        base_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        pid = os.getpid()
        tmp_path = base_dir / f"{timestamp}_{pid}"

        if tmp_path.exists():
            raise FileExistsError(
                f"Temporary directory already exists before test run starts: {tmp_path}"
            )

        tmp_path.mkdir(parents=True, exist_ok=True)
        self.tmp_dir = tmp_path
        self.cleanup = need_clean

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.cleanup:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)

@contextlib.contextmanager
def tmp_path(keep_generated: bool = True):
    example_root = Path(os.path.dirname(os.path.abspath(__file__)))

    base_dir = example_root / "generated"
    base_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    pid = os.getpid()
    tmp_path = base_dir / f"{timestamp}_{pid}"

    if tmp_path.exists():
        raise FileExistsError(
            f"Temporary directory already exists before test run starts: {tmp_path}"
        )

    tmp_path.mkdir(parents=True, exist_ok=True)

    try:
        yield tmp_path
    finally:
        if not keep_generated:
            shutil.rmtree(tmp_path, ignore_errors=True)
            if not base_dir.exists():
                return
            try:
                next(base_dir.iterdir())
            except StopIteration:
                base_dir.rmdir()
        else:
            print(f"已保留临时文件目录: {tmp_path}")