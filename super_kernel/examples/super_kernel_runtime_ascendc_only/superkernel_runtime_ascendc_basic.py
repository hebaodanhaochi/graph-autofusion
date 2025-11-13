#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------------------

import os
import sys
import ctypes
from typing import List
from utils import print_float_array_ptr, write_data_to_host_memory, \
    allocat_memory_with_reuse, free_all_memorys, SkCompileContext
from compile_sk import compile_superkernel, compile_subkernel
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from third_party.acl.acl_wrapper import acl

DEVICE_ID = 0
"""
ScopeScope:
    in1 = input1()
    in2 = input2()
    out1 = pow(in1, 2)
    out2 = isinf(out1)
"""

if __name__ == '__main__':
    # 1. 初始化 ACL
    ret = acl.acl_init()
    assert ret == acl.ACL_SUCCESS, f"acl.init failed, ret: {ret}"

    ret = acl.aclrt_set_device(DEVICE_ID)
    assert ret == acl.ACL_SUCCESS, f"aclrt_set_device failed, ret: {ret}"

    ret, stream = acl.aclrt_create_stream()
    assert ret == acl.ACL_SUCCESS, f"aclrt_create_stream failed, ret: {ret}"

    # 编译
    # 2.0 编译subkernel
    with SkCompileContext(need_clean=True) as ctx:
        sub_kernels = compile_subkernel(ctx)
        # 2.1 设置输入输出内存复用关系
        assert len(sub_kernels) == 2, "sub_kernels should contain 2 subkernels"
        sub_kernels[0].set_input(["in1", "in2"])
        sub_kernels[0].set_output(["out1"])
        sub_kernels[1].set_input(["out1"])
        sub_kernels[1].set_output(["out2"])
        # 2.2 编译superkernel
        super_kernel_result = compile_superkernel(ctx, sub_kernels)
        # 2.3 设置superkernel的输出为subkernel[1]的输出
        super_kernel_result.output = sub_kernels[1].output

    # 3. 准备输入数据, 申请子kernel的输入输出内存
    size = 1024 * 4
    ret, host_ptr = acl.aclrt_malloc_host(size)
    assert ret == acl.ACL_SUCCESS, f"aclrt_malloc_host failed, ret: {ret}"
    float_array_ptr = write_data_to_host_memory(host_ptr, size)

    for sub_kernel in sub_kernels:
        for input in sub_kernel.input:
            ret, addr = allocat_memory_with_reuse(size, input)
            assert ret == acl.ACL_SUCCESS, f"allocat_memory_with_reuse failed, ret: {ret}"
            ret = acl.aclrt_memcpy_async(addr, size, host_ptr, size, acl.aclrt_memcpy_kind.ACL_MEMCPY_HOST_TO_DEVICE, stream)
            assert ret == acl.ACL_SUCCESS, f"aclrt_memcpy_async failed, ret: {ret}"
            sub_kernel.input_addr.append(addr)

        for output in sub_kernel.output:
            ret, addr = allocat_memory_with_reuse(size, output)
            assert ret == acl.ACL_SUCCESS, f"allocat_memory_with_reuse failed, ret: {ret}"
            sub_kernel.output_addr.append(addr)

        for ws_size in sub_kernel.workspaces_size():
            ret, addr = acl.aclrt_malloc_align32(ws_size, acl.aclrt_mem_malloc_policy.ACL_MEM_MALLOC_HUGE_FIRST)
            assert ret == acl.ACL_SUCCESS, f"aclrt_malloc_align32 failed, ret: {ret}"
            sub_kernel.workspaces_addr.append(addr)

    # 4. 算子加载
    magic_value = super_kernel_result.magic_number()
    dev_op_binary = acl.aclrt_dev_binary(magic_value, 1, super_kernel_result.bin_data, super_kernel_result.bin_size)

    # 创建句柄指针（二级指针）
    hdl = ctypes.c_void_p()  # 一级指针
    hdl_ptr = ctypes.pointer(hdl)  # 二级指针
    ret = acl.aclrt_dev_binary_register(ctypes.byref(dev_op_binary), hdl_ptr)
    assert ret == acl.ACL_SUCCESS, f"aclrt_dev_binary_register failed, ret: {ret}"

    stub_func = super_kernel_result.bin_file_name()
    stub_func_buf = ctypes.create_string_buffer(stub_func.encode('utf-8'))
    stub_func_ptr = ctypes.cast(stub_func_buf, ctypes.POINTER(ctypes.c_void_p))

    stub_name = super_kernel_result.bin_file_name()
    stub_name_buf = ctypes.create_string_buffer(stub_name.encode('utf-8'))
    stub_name_ptr = ctypes.cast(stub_name_buf, ctypes.POINTER(ctypes.c_char))

    kernel_info_ext = super_kernel_result.kernel_name()
    kernel_info_ext_buf = ctypes.create_string_buffer(kernel_info_ext.encode('utf-8'))
    kernel_info_ext_ptr = ctypes.cast(kernel_info_ext_buf, ctypes.POINTER(ctypes.c_char))

    ret = acl.aclrt_function_register(hdl, stub_func_buf, stub_name_ptr, kernel_info_ext_ptr, acl.aclrt_func_mode_type.FUNC_MODE_NORMAL)
    assert ret == acl.ACL_SUCCESS, f"aclrt_function_register failed, ret: {ret}"

    stub_func = ctypes.c_void_p()  # 一级指针
    stub_func_ptr = ctypes.pointer(stub_func)  # 二级指针
    ret = acl.aclrt_get_function_by_name(stub_name_ptr, stub_func_ptr)
    assert ret == acl.ACL_SUCCESS, f"aclrt_get_function_by_name failed, ret: {ret}"

    # 5. 算子Launch下发
    block_dim = super_kernel_result.block_dim()

    ret, mem_ptr = acl.aclrt_malloc_align32(size, acl.aclrt_mem_malloc_policy.ACL_MEM_MALLOC_HUGE_FIRST)
    assert ret == acl.ACL_SUCCESS, f"aclrt_malloc_align32 failed, ret: {ret}"

    c2c_ctrl_addr = ctypes.c_uint64()  # 对应 uint64_t*
    c2c_ctrl_len = ctypes.c_uint32()  # 对应 uint32_t*
    ret = acl.aclrt_get_c2c_ctrl_addr(ctypes.byref(c2c_ctrl_addr), ctypes.byref(c2c_ctrl_len))
    assert ret == acl.ACL_SUCCESS, f"aclrt_get_c2c_ctrl_addr failed, ret: {ret}"

    # ffts占位
    void_args = ctypes.c_void_p(c2c_ctrl_addr.value)
    args_list = [void_args]
    for sub_kernel in sub_kernels:
        args_list.extend(sub_kernel.input_addr)
        args_list.extend(sub_kernel.output_addr)
        args_list.extend(sub_kernel.workspaces_addr)
    args_array = (ctypes.c_void_p * len(args_list))(*args_list)

    args = ctypes.cast(args_array, ctypes.c_void_p)
    sm_desc = acl.aclrt_sm_desc()

    ret = acl.aclrt_kernel_launch(stub_func, block_dim, args, ctypes.sizeof(args_array), ctypes.byref(sm_desc), stream)
    assert ret == acl.ACL_SUCCESS, f"aclrt_launch_function failed, ret: {ret}"

    # 6. 算子结果获取
    ret = acl.aclrt_synchronize_stream(stream)
    assert ret == acl.ACL_SUCCESS, f"aclrt_synchronize_stream failed, ret: {ret}"

    ret, host_out_ptr = acl.aclrt_malloc_host(size)
    assert ret == acl.ACL_SUCCESS, f"aclrt_malloc_host_new failed, ret: {ret}"

    # 获取superkernel的输出指针
    sk_output = super_kernel_result.output
    assert len(sk_output) == 1, f"superkernel should have 1 output, but got {len(sk_output)}"
    ret, device_ptr_out = allocat_memory_with_reuse(size, sk_output[0])
    assert ret == acl.ACL_SUCCESS, f"allocat_memory_with_reuse failed, ret: {ret}"

    ret = acl.aclrt_memcpy(host_out_ptr, size, device_ptr_out, size, acl.aclrt_memcpy_kind.ACL_MEMCPY_DEVICE_TO_HOST)
    assert ret == acl.ACL_SUCCESS, f"aclrt_memcpy failed, ret: {ret}"

    print_float_array_ptr(ctypes.cast(host_out_ptr, ctypes.POINTER(ctypes.c_float * (size // 4))))

    # 7. 释放资源
    ret = free_all_memorys()
    assert ret == acl.ACL_SUCCESS, f"aclrt_memcpy_async failed, ret: {ret}"

    ret = acl.aclrt_free(host_out_ptr)
    assert ret == acl.ACL_SUCCESS, f"aclrt_memcpy_async failed, ret: {ret}"

    ret = acl.aclrt_free(host_ptr)
    assert ret == acl.ACL_SUCCESS, f"aclrt_free failed, ret: {ret}"

    ret = acl.aclrt_dev_binary_unregister(hdl)
    assert ret == acl.ACL_SUCCESS, f"aclrt_dev_binary_unregister failed, ret: {ret}"

    ret = acl.aclrt_destroy_stream(stream)
    assert ret == acl.ACL_SUCCESS, f"aclrt_destroy_stream failed, ret: {ret}"

    ret = acl.aclrt_reset_device(DEVICE_ID)
    assert ret == acl.ACL_SUCCESS, f"aclrt_reset_device failed, ret: {ret}"

    ret = acl.acl_finalize()
    assert ret == acl.ACL_SUCCESS, f"acl_finalize failed, ret: {ret}"

    print("execute sample success")
