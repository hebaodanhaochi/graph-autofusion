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
import json

def print_float_array_ptr(float_array_ptr, count=None):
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

def read_compiled_op_json(json_path):
    """
    解析算子.json文件

    Args:
        json_path (str): JSON文件路径

    Returns:
        dict: 解析后的JSON数据

    Raises:
        FileNotFoundError: 当文件不存在时
        json.JSONDecodeError: 当JSON格式错误时
    """
    try:
        # 检查文件是否存在
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"文件不存在: {json_path}")

        # 读取并解析JSON文件
        with open(json_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)

        return json_data

    except json.JSONDecodeError as e:
        print(f"JSON解析错误: {e}")
        raise
    except Exception as e:
        print(f"读取文件时发生错误: {e}")
        raise

# buffer, size = read_binary_file_to_buffer("/home/zhanjun/File/Graph-autofusion/graph-autofusion/super_kernel/tests/generated/20251105T155934_958202/subkernel_IsInf_Default/kernel_meta/is_inf.o")
# c_pointer = ctypes.cast(buffer, ctypes.c_void_p)
# print(c_pointer.value)
# print(size)
