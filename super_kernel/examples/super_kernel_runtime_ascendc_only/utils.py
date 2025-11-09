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
from pathlib import Path
import datetime
import shutil

from superkernel import super_kernel

# TODO: AscendC需要重构部分，需要与tbe解耦
from tbe.common.context.op_context import OpContext
from tbe.common.context import op_info
from tbe.common.context import get_context
from tbe.common.buildcfg.buildcfg_mapping import kernel_meta_parent_dir, op_debug_config, tbe_debug_level
from tbe.common.buildcfg.buildcfg import build_config
from tbe.tvm.contrib.ccec import current_build_config
from tbe.common.platform.platform_info import set_current_compile_soc_info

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

def tmp_path(keep_generated: bool = False):
    example_root = Path(__file__)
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


class kernelResult:
    def __init__(self, path, name):
        self.root = path
        self.name = name

    def o(self):
        return self.root / "kernel_meta" / (self.name + ".o")

    def json(self):
        return self.root / "kernel_meta" / (self.name + ".json")

def _compile_sub_kernel(kernel_meta_dir, op_name, op_type, func, extend_op_info: dict = None):
    current_build_config()[kernel_meta_parent_dir] = kernel_meta_dir
    current_build_config()[tbe_debug_level] = 0
    set_current_compile_soc_info("Ascend910_9391")

    # compile_op 函数一开始就会对 global_var_storage 做 reset，因此直接如下配置是无法生效的：
    # global_var_storage.set_variable("ascendc_compile_debug_config", True)
    # 这样配置才能生效
    current_build_config()[op_debug_config] = ["dump_cce", ]

    # 必须配置 enable_deterministic_mode，否则在调用 C++ tiling 函数时，
    # 会将 extra_params_c 中的 deterministic 设置为 null，导致 C++ 侧 core dump
    current_build_config()['enable_deterministic_mode'] = 0

    current_build_config()[kernel_meta_parent_dir] = kernel_meta_dir

    current_build_config()['enable_super_kernel'] = 0
    sp_info = {}
    sp_info['super_kernel_sub_loc'] = 'middle'
    sp_info['super_kernel_options'] = 'early-start=0'
    sp_info['super_kernel_count'] = 0
    sp_info['super_kernel_sub_id'] = 0
    if extend_op_info:
        sp_info.update(extend_op_info)

    with OpContext('static'):
        opinfo = op_info.OpInfo(op_name, op_type)
        get_context().set_graph_op_info(opinfo)
        get_context().add_addition('super_kernel_sub_info', sp_info)

        func()
def compile_superkernel():
    def make_1_in_1_out_subkernel(
            impl_module_name,  # 实现模块名（如 "is_inf"）
            func_name,         # 函数名（如 "is_inf"）
            op_name,           # 算子名（如 "IsInf_SplitMode1"）最好唯一，根据该name生成不同的编译子kernel路径名字，如果存在相同name，会覆盖之前的
            op_type,           # 算子类型（如 "IsInf"）
            extend_op_info=None  # 新的扩展配置
    ):
        with tmp_path() as tmp_dir:
            # 1. 定义内核元数据目录
            kernel_meta_dir = Path(tmp_dir) / f"subkernel_{op_name}"

            # 2. 动态导入实现模块和函数
            module = __import__(f"impl.dynamic.{impl_module_name}", fromlist=[func_name])
            func = getattr(module, func_name)

            # 3. 定义输入参数（可根据需要扩展）
            x = {
                "shape": [256],
                "ori_shape": [256],
                "format": "ND",
                "ori_format": "ND",
                "dtype": "float16"
            }
            y = {
                "shape": [256],
                "ori_shape": [256],
                "format": "ND",
                "ori_format": "ND",
                "dtype": "float16"
            }

            # 4. 编译子内核（传入新的 extend_op_info）
            with build_config():
                _compile_sub_kernel(
                    str(kernel_meta_dir),
                    op_name,
                    op_type,
                    extend_op_info=extend_op_info,
                    func=lambda: func(x, y)  # 调用实际的算子函数
                )

            # 5. 返回路径管理对象
            return kernelResult(kernel_meta_dir, impl_module_name)

    is_inf1 = make_1_in_1_out_subkernel(
        impl_module_name="is_inf",
        func_name="is_inf",
        op_name="IsInf_Default_1",
        op_type="IsInf",
    )
    is_inf2 = make_1_in_1_out_subkernel(
        impl_module_name="is_inf",
        func_name="is_inf",
        op_name="IsInf_Default_2",
        op_type="IsInf",
    )
    is_inf3 = make_1_in_1_out_subkernel(
        impl_module_name="is_inf",
        func_name="is_inf",
        op_name="IsInf_Default_3",
        op_type="IsInf",
    )
    with tmp_path() as tmp_dir:
        kernel_meta_dir = tmp_dir / "superkernel_1"

        from tbe.tikcpp.global_storage import global_var_storage
        global_var_storage.set_variable("ascendc_compile_debug_config", True)

        from tbe.common.platform.platform_info import set_current_compile_soc_info
        soc_version = "Ascend910_9391"
        set_current_compile_soc_info(soc_version)

        from tbe.tvm.contrib.ccec import current_build_config
        from tbe.common.buildcfg.buildcfg_mapping import kernel_meta_parent_dir, op_debug_config, tbe_debug_level

        current_build_config()[kernel_meta_parent_dir] = str(kernel_meta_dir)
        current_build_config()[op_debug_config] = ["dump_cce"]
        current_build_config()[tbe_debug_level] = 0

        compile_options = "compile-options=-g:"
        kernel_info = {
            "super_kernel_options": compile_options,
            "op_list": [
                {
                    "stream_id": 1,
                    "bin_path": str(is_inf1.o()),
                    "json_path": str(is_inf1.json()),
                },
                {
                    "stream_id": 1,
                    "bin_path": str(is_inf2.o()),
                    "json_path": str(is_inf2.json()),
                },
                {
                    "stream_id": 1,
                    "bin_path": str(is_inf3.o()),
                    "json_path": str(is_inf3.json()),
                },
            ],
        }
        kernel_name = "te_superkernel_1"

        super_kernel.compile(kernel_info, kernel_name)

        return kernelResult(kernel_meta_dir, kernel_name)




