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

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from third_party.acl.acl_wrapper import acl
from utils import print_float_array_ptr, write_data_to_host_memory, read_binary_file_to_buffer, read_compiled_op_json

DEVICE_ID = 0
BINARY_PATH = "./"
# Magic值映射字典
MAGIC_MAPPING = {
    "RT_DEV_BINARY_MAGIC_PLAIN": 0xabceed50,
    "RT_DEV_BINARY_MAGIC_PLAIN_AICPU": 0xabceed51,
    "RT_DEV_BINARY_MAGIC_PLAIN_AIVEC": 0xabceed52,
    "RT_DEV_BINARY_MAGIC_ELF": 0x43554245,
    "RT_DEV_BINARY_MAGIC_ELF_AICPU": 0x41415243,
    "RT_DEV_BINARY_MAGIC_ELF_AIVEC": 0x41415246,
    "RT_DEV_BINARY_MAGIC_ELF_AICUBE": 0x41494343
}

def compile_superkernel():
    return "is_inf_tvmbin", "is_inf_tvmbin"


if __name__ == '__main__':
    # 1. 初始化 ACL
    ret = acl.acl_init()
    assert ret == acl.ACL_SUCCESS, f"acl.init failed, ret: {ret}"

    ret = acl.aclrt_set_device(DEVICE_ID)
    assert ret == acl.ACL_SUCCESS, f"aclrt_set_device failed, ret: {ret}"

    ret, stream = acl.aclrt_create_stream()
    assert ret == acl.ACL_SUCCESS, f"aclrt_create_stream failed, ret: {ret}"

    # 2. 编译superkernel
    bin_path, json_path = compile_superkernel()

    # 3. 读取算子json脚本
    kernel_info_json_data = read_compiled_op_json(json_path)

    # 4. 准备输入数据
    size = 1024 * 4
    ret, host_ptr = acl.aclrt_malloc_host(size)
    assert ret == acl.ACL_SUCCESS, f"aclrt_malloc_host failed, ret: {ret}"

    float_array_ptr = write_data_to_host_memory(host_ptr, size)

    ret, device_ptr_in = acl.aclrt_malloc_align32(size, acl.aclrt_mem_malloc_policy.ACL_MEM_MALLOC_HUGE_FIRST)
    assert ret == acl.ACL_SUCCESS, f"aclrt_malloc_align32 failed, ret: {ret}"

    ret = acl.aclrt_memcpy_async(device_ptr_in, size, host_ptr, size, acl.aclrt_memcpy_kind.ACL_MEMCPY_HOST_TO_DEVICE, stream)
    assert ret == acl.ACL_SUCCESS, f"aclrt_memcpy_async failed, ret: {ret}"

    # 5. 申请输出内存
    ret, device_ptr_out = acl.aclrt_malloc_align32(size, acl.aclrt_mem_malloc_policy.ACL_MEM_MALLOC_HUGE_FIRST)
    assert ret == acl.ACL_SUCCESS, f"aclrt_malloc_align32 failed, ret: {ret}"

    # 6. 申请workspace内存
    workspace = kernel_info_json_data.get('workspace', {})
    workspace_num = workspace.get('num', 0)
    workspace_size = workspace.get('size', [0] * workspace_num)
    workspace_addr_array = (ctypes.c_void_p * workspace_num)()

    for i in range(workspace_num):
        ret, workspace_addr_array[i] = acl.aclrt_malloc_align32(workspace_size[i], acl.aclrt_mem_malloc_policy.ACL_MEM_MALLOC_HUGE_FIRST)
        assert ret == acl.ACL_SUCCESS, f"aclrt_malloc_align32 failed, ret: {ret}"

    # 7. 算子加载
    binFileName = kernel_info_json_data.get("binFileName", "")
    c_pointer, size = read_binary_file_to_buffer(os.path.join(BINARY_PATH, binFileName + ".o"))
    magic_str = kernel_info_json_data.get("magic")
    magic_value = MAGIC_MAPPING.get(magic_str, 0x43554245)
    dev_op_binary = acl.aclrt_dev_binary(magic_value, 1, c_pointer, size)

    # 创建句柄指针（二级指针）
    hdl = ctypes.c_void_p()  # 一级指针
    hdl_ptr = ctypes.pointer(hdl)  # 二级指针
    ret = acl.aclrt_dev_binary_register(ctypes.byref(dev_op_binary), hdl_ptr)
    assert ret == acl.ACL_SUCCESS, f"aclrt_dev_binary_register failed, ret: {ret}"

    stub_func = kernel_info_json_data.get("kernelName", "is_inf_tvmbin")
    stub_func_buf = ctypes.create_string_buffer(stub_func.encode('utf-8'))
    stub_func_ptr = ctypes.cast(stub_func_buf, ctypes.POINTER(ctypes.c_void_p))

    stub_name = kernel_info_json_data.get("kernelName", "is_inf_tvmbin")
    stub_name_buf = ctypes.create_string_buffer(stub_name.encode('utf-8'))
    stub_name_ptr = ctypes.cast(stub_name_buf, ctypes.POINTER(ctypes.c_char))

    kernel_info_ext = kernel_info_json_data.get("kernelName", "is_inf_tvmbin")
    kernel_info_ext_buf = ctypes.create_string_buffer(kernel_info_ext.encode('utf-8'))
    kernel_info_ext_ptr = ctypes.cast(kernel_info_ext_buf, ctypes.POINTER(ctypes.c_char))

    ret = acl.aclrt_function_register(hdl, stub_func_buf, stub_name_ptr, kernel_info_ext_ptr, acl.aclrt_func_mode_type.FUNC_MODE_NORMAL)
    assert ret == acl.ACL_SUCCESS, f"aclrt_function_register failed, ret: {ret}"

    stub_func = ctypes.c_void_p()  # 一级指针
    stub_func_ptr = ctypes.pointer(stub_func)  # 二级指针
    ret = acl.aclrt_get_function_by_name(stub_name_ptr, stub_func_ptr)
    assert ret == acl.ACL_SUCCESS, f"aclrt_get_function_by_name failed, ret: {ret}"

    # 8. 算子Launch下发
    block_dim = kernel_info_json_data.get('blockDim', 32)
    # TODO: superkernel这个地方没发现parameters这个数组个数？
    # input_output_size = len(kernel_info_json_data.get('parameters', 2))
    input_output_num = 2
    void_pp = ctypes.c_void_p * (input_output_num + workspace_num)
    args_list = [device_ptr_in, device_ptr_out]
    args_list.extend(workspace_addr_array[i] for i in range(workspace_num))
    args_array = void_pp(*args_list)

    args_info = acl.aclrt_args_ex()
    args_info.args = ctypes.cast(args_array, ctypes.c_void_p)
    args_info.argsSize = ctypes.sizeof(args_array)
    args_info.hasTiling = 0
    args_info.isNoNeedH2DCopy = 0 # 传入的args是host指针，需要copy到device

    sm_desc = acl.aclrt_sm_desc()
    flags = 0 # RT_KERNEL_DEFAULT
    cfg_info = acl.aclrt_task_cfg_info()

    ret = acl.aclrt_kernel_launch_with_flag_v2(stub_func, block_dim, args_info, sm_desc, stream, flags, cfg_info)
    assert ret == acl.ACL_SUCCESS, f"aclrt_launch_function failed, ret: {ret}"

    # 9. 算子结果获取
    ret = acl.aclrt_synchronize_stream(stream)
    assert ret == acl.ACL_SUCCESS, f"aclrt_synchronize_stream failed, ret: {ret}"

    ret, host_out_ptr = acl.aclrt_malloc_host(size)
    assert ret == acl.ACL_SUCCESS, f"aclrt_malloc_host_new failed, ret: {ret}"

    ret = acl.aclrt_memcpy(host_out_ptr, size, device_ptr_out, size, acl.aclrt_memcpy_kind.ACL_MEMCPY_DEVICE_TO_HOST)
    assert ret == acl.ACL_SUCCESS, f"aclrt_memcpy failed, ret: {ret}"

    print_float_array_ptr(ctypes.cast(host_out_ptr, ctypes.POINTER(ctypes.c_float * (size // 4))))


    # 10. 释放资源
    ret = acl.aclrt_free(host_out_ptr)
    assert ret == acl.ACL_SUCCESS, f"aclrt_memcpy_async failed, ret: {ret}"

    ret = acl.aclrt_free(device_ptr_out)
    assert ret == acl.ACL_SUCCESS, f"aclrt_free failed, ret: {ret}"

    ret = acl.aclrt_free(device_ptr_in)
    assert ret == acl.ACL_SUCCESS, f"aclrt_free failed, ret: {ret}"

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