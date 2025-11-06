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
from typing import Type, Any, Tuple
from enum import Enum
class SharedLibrary:
    """共享库加载基类，提供基础的库加载和函数绑定功能"""

    def __init__(self, lib_name: str, search_paths: list = None):
        self.lib = self._load_library(lib_name, search_paths)
        self._function_cache = {}

    def _load_library(self, lib_name: str, search_paths: list = None) -> ctypes.CDLL:
        """加载共享库，支持指定搜索路径"""
        search_paths = search_paths or []

        # 尝试直接加载
        try:
            return ctypes.CDLL(lib_name)
        except OSError:
            pass

        # 尝试搜索路径
        for path in search_paths:
            full_path = os.path.join(path, lib_name)
            if os.path.exists(full_path):
                try:
                    return ctypes.CDLL(full_path)
                except OSError as e:
                    raise RuntimeError(f"无法加载共享库 {full_path}: {str(e)}")

        # 尝试系统默认路径
        try:
            return ctypes.CDLL(lib_name)
        except OSError as e:
            raise RuntimeError(f"无法找到或加载共享库 {lib_name}: {str(e)}")

    def bind_function(self, func_name: str, argtypes: list, restype: Type, doc: str = "") -> Any:
        """绑定函数并设置参数类型和返回类型"""
        if func_name in self._function_cache:
            return self._function_cache[func_name]

        try:
            func = getattr(self.lib, func_name)
        except AttributeError:
            raise AttributeError(f"共享库中未找到函数 {func_name}")

        func.argtypes = argtypes
        func.restype = restype
        func.__doc__ = doc

        self._function_cache[func_name] = func
        return func



class AscendCLLibrary(SharedLibrary):
    """AscendCL库封装，包含acl相关接口"""

    def __init__(self):
        # 定义libascendcl.so的搜索路径
        search_paths = os.environ["LD_LIBRARY_PATH"].split(":")
        super().__init__("libascendcl.so", search_paths)

        # 绑定常量和枚举
        self._define_constants()
        self._define_enums()

        # 绑定函数
        self._bind_functions()

    def _define_constants(self):
        """定义ACL相关常量"""
        self.ACL_SUCCESS = 0
        # 可以添加更多状态码常量

    def _define_enums(self):
        """定义ACL相关枚举类型"""
        # 内存拷贝类型枚举
        class AclrtMemcpyKind:
            ACL_MEMCPY_HOST_TO_HOST = 0
            ACL_MEMCPY_HOST_TO_DEVICE = 1
            ACL_MEMCPY_DEVICE_TO_HOST = 2
            ACL_MEMCPY_DEVICE_TO_DEVICE = 3
            ACL_MEMCPY_DEFAULT = 4
            ACL_MEMCPY_HOST_TO_BUF_TO_DEVICE = 5
            ACL_MEMCPY_INNER_DEVICE_TO_DEVICE = 6
            ACL_MEMCPY_INTER_DEVICE_TO_DEVICE = 7
        # 内存分配策略枚举
        class AclrtMemMallocPolicy:
            ACL_MEM_MALLOC_HUGE_FIRST = 0
            ACL_MEM_MALLOC_HUGE_ONLY = 1
            ACL_MEM_MALLOC_NORMAL_ONLY = 2
            ACL_MEM_MALLOC_HUGE_FIRST_P2P = 3
            ACL_MEM_MALLOC_HUGE_ONLY_P2P = 4
            ACL_MEM_MALLOC_NORMAL_ONLY_P2P = 5
            ACL_MEM_MALLOC_HUGE1G_ONLY = 6
            ACL_MEM_MALLOC_HUGE1G_ONLY_P2P = 7
            ACL_MEM_TYPE_LOW_BAND_WIDTH = 0x0100
            ACL_MEM_TYPE_HIGH_BAND_WIDTH = 0x1000
            ACL_MEM_ACCESS_USER_SPACE_READONLY = 0x100000
        # 捕获模式枚举
        class AclMdlRICaptureMode:
            ACL_MODEL_RI_CAPTURE_MODE_GLOBAL = 0
            ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL = 1
            ACL_MODEL_RI_CAPTURE_MODE_RELAXED = 2
        # 捕获状态枚举
        class ACLMdlRICaptureStatus:
            ACL_MODEL_RI_CAPTURE_STATUS_NONE = 0
            ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE = 1
            ACL_MODEL_RI_CAPTURE_STATUS_INVALIDATED = 2

        self.aclrt_memcpy_kind = AclrtMemcpyKind
        self.aclrt_mem_malloc_policy = AclrtMemMallocPolicy
        self.aclmdl_ri_capture_status = ACLMdlRICaptureStatus
        self.aclmdl_ri_capture_mode = AclMdlRICaptureMode

        # 定义aclmdlRI类型（void*）
        self.aclmdl_ri = ctypes.c_void_p
        self.aclrt_stream = ctypes.c_void_p
        self.aclrt_context = ctypes.c_void_p

    def _bind_functions(self):
        """绑定ACL相关函数"""
        self.aclInit = self.bind_function("aclInit",
                                          [ctypes.c_char_p],  # configPath (const char*，可 NULL)
                                          ctypes.c_int,  # 返回aclError
                                          "初始化 ACL，configPath 为配置路径（可传 None），返回错误码，0 表示成功"
                                          )

        self.aclFinalize = self.bind_function("aclFinalize",
                                              [],  # 无参数
                                              ctypes.c_int,
                                              "释放 ACL 所有资源，进程退出前调用，返回错误码，0 表示成功")

        self.aclrtSetDevice = self.bind_function("aclrtSetDevice",
                                                 [ctypes.c_int32],  # deviceId
                                                 ctypes.c_int,
                                                 "指定操作的设备，返回错误码，0 表示成功")

        self.aclrtResetDevice = self.bind_function("aclrtResetDevice",
                                                   [ctypes.c_int32],  # deviceId
                                                   ctypes.c_int,
                                                   "重置设备并释放资源，返回错误码，0 表示成功")

        self.aclrtCreateStream = self.bind_function("aclrtCreateStream",
                                                    [ctypes.POINTER(ctypes.c_void_p)],  # stream*
                                                    ctypes.c_int,
                                                    "创建流实例，返回错误码，0 表示成功")

        self.aclrtSynchronizeStream = self.bind_function( "aclrtSynchronizeStream",
                                                          [ctypes.c_void_p], # stream
                                                          ctypes.c_int,
                                                          "阻塞主机直到流中所有任务完成，返回错误码，0表示成功" )

        self.aclrtDestroyStream = self.bind_function ("aclrtDestroyStream",
                                                      [ctypes.c_void_p],  # stream
                                                      ctypes.c_int,  # 返回aclError
                                                      "销毁流实例（仅支持 aclrtCreateStream 创建的流），返回错误码，0 表示成功"
                                                      )

        self.aclrtCreateContext = self.bind_function("aclrtCreateContext",
                                                     [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32], # context*, deviceId
                                                     ctypes.c_int, "创建上下文（绑定设备），返回错误码，0 表示成功")

        self.aclrtDestroyContext = self.bind_function("aclrtDestroyContext",
                                                      [ctypes.c_void_p],  # context
                                                      ctypes.c_int,  # 返回aclError
                                                      "销毁上下文（仅支持 aclrtCreateContext 创建的上下文），返回错误码，0 表示成功")

        self.aclrtMallocHost = self.bind_function("aclrtMallocHost",
                                                  [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t],  # hostPtr*, size
                                                  ctypes.c_int,
                                                  "分配主机内存（需用 aclrtFree 释放），返回错误码，0 表示成功")

        self.aclrtMallocAlign32 = self.bind_function("aclrtMallocAlign32",
                                                     [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int],  # devPtr*, size, policy
                                                     ctypes.c_int,
                                                     "在设备上分配 32 字节对齐内存，返回错误码，0 表示成功")

        self.aclrtFree = self.bind_function("aclrtFree",
                                            [ctypes.c_void_p],  # devPtr
                                            ctypes.c_int,
                                            "释放设备内存（需是 aclrtMalloc 系列分配的内存），返回错误码，0 表示成功")

        self.aclrtMemcpy = self.bind_function("aclrtMemcpy",
                                              [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                               ctypes.c_int],
                                              # dst, destMax, src, count, kind
                                              ctypes.c_int,
                                              "同步内存拷贝（阻塞直到完成），返回错误码，0 表示成功")
        self.aclrtMemcpyAsync = self.bind_function("aclrtMemcpyAsync",
                                                   [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                                    ctypes.c_int, ctypes.c_void_p],
                                                   # dst, destMax, src, count, kind, stream
                                                   ctypes.c_int, "异步内存拷贝（需配合流同步），返回错误码，0 表示成功")

        # aclmdlRICaptureBegin函数
        self.aclmdlRICaptureBegin = self.bind_function("aclmdlRICaptureBegin",
                                                       [ctypes.c_void_p, ctypes.c_int],  # stream, mode
                                                       ctypes.c_int,  # 返回aclError
                                                       "开始捕获，返回错误码，0表示成功"
                                                       )

        # aclmdlRICaptureEnd函数
        self.aclmdlRICaptureEnd = self.bind_function("aclmdlRICaptureEnd",
                                                     [
                                                         ctypes.c_void_p,  # stream
                                                         ctypes.POINTER(ctypes.c_void_p)  # modelRI (aclmdlRI*)
                                                     ],
                                                     ctypes.c_int,  # 返回aclError
                                                     "结束流捕获并获取模型，返回错误码，0表示成功"
                                                     )

        # aclmdlRIExecuteAsync函数
        self.aclmdlRIExecuteAsync = self.bind_function("aclmdlRIExecuteAsync",
                                                       [
                                                           ctypes.c_void_p,  # modelRI
                                                           ctypes.c_void_p  # stream
                                                       ],
                                                       ctypes.c_int,  # 返回aclError
                                                       "异步执行模型推理，返回错误码，0表示成功"
                                                       )

        # aclmdlRIExecute函数
        self.aclmdlRIExecute = self.bind_function("aclmdlRIExecute",
                                                  [ctypes.c_void_p,  # modelRI
                                                   ctypes.c_int32  # timeout (ms)
                                                   ],
                                                  ctypes.c_int,  # 返回aclError
                                                  "同步执行模型实例，返回错误码，0表示成功"
                                                  )

        # aclmdlRIDestroy函数
        self.aclmdlRIDestroy = self.bind_function("aclmdlRIDestroy",
                                                  [ctypes.c_void_p],  # modelRI
                                                  ctypes.c_int,  # 返回aclError
                                                  "销毁模型，返回错误码，0表示成功"
                                                  )


class RuntimeLibrary(SharedLibrary):
    """Runtime库封装，包含libruntime.so中的接口"""

    def __init__(self):
        # 定义libruntime.so的搜索路径
        search_paths = os.environ["LD_LIBRARY_PATH"].split(":")
        super().__init__("libruntime.so", search_paths)

        # 绑定常量和枚举
        self._define_constants()
        self._define_enums()

        # 绑定函数
        self._bind_functions()

    def _define_constants(self):
        """定义Runtime相关常量"""
        pass

    def _define_enums(self):
        """定义Runtime相关枚举类型"""

        class rtDevBinary_t(ctypes.Structure):
            """rtDevBinary_t结构体定义"""
            _fields_ = [
                ("magic", ctypes.c_uint32),  # magic number
                ("version", ctypes.c_uint32),  # version of binary
                ("data", ctypes.c_void_p),  # binary data
                ("length", ctypes.c_uint64)  # binary length
            ]
        class rtFuncModeType:
            FUNC_MODE_NORMAL = 0
            FUNC_MODE_PCTRACE_USERPROFILE_RECORDLOOP = 1
            FUNC_MODE_PCTRACE_USERPROFILE_SKIPLOOP = 2
            FUNC_MODE_PCTRACE_CYCLECNT_RECORDLOOP = 3
            FUNC_MODE_PCTRACE_CYCLECNT_SKIPLOOP = 4
            FUNC_MODE_BUTT = 5

        class rtArgsEx_t(ctypes.Structure):
            """rtArgsEx_t结构体定义"""
            _fields_ = [
                ("args", ctypes.c_void_p),  # args host mem addr
                ("hostInputInfoPtr", ctypes.c_void_p),  # host输入信息指针 (rtHostInputInfo_t*)
                ("argsSize", ctypes.c_uint32),  # 参数总大小
                ("tilingAddrOffset", ctypes.c_uint32),  # tiling地址偏移
                ("tilingDataOffset", ctypes.c_uint32),  # tiling数据偏移
                ("hostInputInfoNum", ctypes.c_uint16),  # host输入信息数量
                ("hasTiling", ctypes.c_uint8),  # 是否有tiling (0表示没有)
                ("isNoNeedH2DCopy", ctypes.c_uint8),  # 是否需要H2D拷贝 (0表示需要)
                ("reserved", ctypes.c_uint8 * 4)  # 预留字段
            ]

        class rtSmData_t(ctypes.Structure):
            """rtSmData_t结构体占位定义（具体字段未提供）"""
            # 实际使用时需要根据完整定义补充字段
            _fields_ = [
                ("L2_mirror_addr", ctypes.c_uint64),  # preload or swap source addr
                ("L2_data_section_size", ctypes.c_uint32),  # every data size
                ("L2_preload", ctypes.c_uint8),  # 1 - preload from mirrorAddr, 0 - no preload
                ("modified", ctypes.c_uint8),  # 1 - data will be modified by kernel, 0 - no modified
                ("priority", ctypes.c_uint8),  # data priority
                ("prev_L2_page_offset_base", ctypes.c_int8),  # remap source section offset
                ("L2_page_offset_base", ctypes.c_uint8),  # remap destination section offset
                ("L2_load_to_ddr", ctypes.c_uint8),  # 1 - need load out, 0 - no need
                ("reserved", ctypes.c_uint8 * 2),  # reserved
            ]

        class rtSmDesc_t(ctypes.Structure):
            """rtSmDesc_t结构体定义"""
            _fields_ = [
                ("data", rtSmData_t * 8),  # 数据描述符数组
                ("size", ctypes.c_uint64),  # 最大页数量
                ("remap", ctypes.c_uint8 * 64),  # 重映射数组
                ("l2_in_main", ctypes.c_uint8),  # 0-DDR, 1-L2
                ("reserved", ctypes.c_uint8 * 3)  # 预留字段
            ]

        class rtTaskCfgInfo_t(ctypes.Structure):
            """rtTaskCfgInfo_t结构体定义"""
            _fields_ = [
                ("qos", ctypes.c_uint8),  # QoS级别
                ("partId", ctypes.c_uint8),  # 分区ID
                ("schemMode", ctypes.c_uint8),  # 调度模式 (0:normal;1:batch;2:sync)
                ("d2dCrossFlag", ctypes.c_bool),  # D2D交叉标志
                ("blockDimOffset", ctypes.c_uint32),  # block维度偏移
                ("dumpflag", ctypes.c_uint8),  # dump标志 (0:fault 2:RT_KERNEL_DUMPFLAG 4:RT_FUSION_KERNEL_DUMPFLAG)
                ("rev", ctypes.c_uint8 * 3),  # 保留字段
                ("localMemorySize", ctypes.c_uint32)  # 本地内存大小
            ]
        self.rt_dev_binary = rtDevBinary_t
        self.rt_func_mode_type = rtFuncModeType
        self.rt_args_ex = rtArgsEx_t
        self.rt_sm_data = rtSmData_t
        self.rt_sm_desc = rtSmDesc_t
        self.rt_task_cfg_info = rtTaskCfgInfo_t

    def _bind_functions(self):
        """绑定Runtime相关函数"""
        self.rtDevBinaryRegister = self.bind_function(
            "rtDevBinaryRegister",
            [
                ctypes.POINTER(self.rt_dev_binary),  # const rtDevBinary_t *bin
                ctypes.POINTER(ctypes.c_void_p)  # void **hdl
            ],
            ctypes.c_int,  # 返回rtError_t
            "注册算子二进制，返回错误码，RT_ERROR_NONE表示成功"
        )

        self.rtFunctionRegister = self.bind_function(
            "rtFunctionRegister",
            [
                ctypes.c_void_p,  # void *binHandle
                ctypes.c_void_p,  # const void *stubFunc
                ctypes.POINTER(ctypes.c_char),  # const char_t *stubName
                ctypes.c_void_p,  # const void *kernelInfoExt
                ctypes.c_uint32  # uint32_t funcMode
            ],
            ctypes.c_int,  # 返回rtError_t
            "注册设备函数，返回错误码，RT_ERROR_NONE表示成功"
        )

        self.rtGetFunctionByName = self.bind_function(
                "rtGetFunctionByName",
                [
                    ctypes.POINTER(ctypes.c_char),  # const char_t *stubName
                    ctypes.POINTER(ctypes.c_void_p)  # void **stubFunc
                ],
                ctypes.c_int,  # 返回rtError_t
                "根据函数名查找device上算子执行函数，返回错误码，RT_ERROR_NONE表示成功"
            )

        # 绑定rtsLaunchKernelWithConfig函数
        self.rtLaunchKernelWithConfig = self.bind_function(
            "rtsLaunchKernelWithConfig",
            [
                ctypes.c_void_p,  # rtFuncHandle funcHandle
                ctypes.c_uint32,  # uint32_t blockDim
                ctypes.c_void_p,  # rtStream_t stm
                ctypes.c_void_p,  # rtKernelLaunchCfg_t *cfg
                ctypes.c_void_p,  # rtArgsHandle argsHandle
                ctypes.c_void_p  # void *reserve
            ],
            ctypes.c_int,  # 返回rtError_t
            "启动内核函数，返回错误码，RT_ERROR_NONE表示成功"
        )

        # 绑定rtKernelLaunchWithFlagV2函数
        self.rtKernelLaunchWithFlagV2 = self.bind_function(
            "rtKernelLaunchWithFlagV2",
            [
                ctypes.c_void_p,  # const void *stubFunc
                ctypes.c_uint32,  # uint32_t blockDim
                ctypes.POINTER(self.rt_args_ex),  # rtArgsEx_t *argsInfo
                ctypes.POINTER(self.rt_sm_desc),  # rtSmDesc_t *smDesc
                ctypes.c_void_p,  # rtStream_t stm
                ctypes.c_uint32,  # uint32_t flags
                ctypes.POINTER(self.rt_task_cfg_info)  # const rtTaskCfgInfo_t *cfgInfo
            ],
            ctypes.c_int,  # 返回rtError_t
            "启动内核到设备，返回错误码，RT_ERROR_NONE表示成功"
        )

        """注销算子二进制，返回错误码，RT_ERROR_NONE表示成功"""
        self.rtDevBinaryUnRegister = self.bind_function(
            "rtDevBinaryUnRegister",
            [
                ctypes.c_void_p  # void *hdl
            ],
            ctypes.c_int,  # 返回rtError_t
            "注销算子二进制，返回错误码，RT_ERROR_NONE表示成功"
        )



class ACLWrapper:
    """ACL接口封装入口，主要用于封装Runtime接口以及acl接口，后续如果runtime接口通过acl暴露，可以做到外层脚本侧不感知"""

    def __init__(self):
        # 初始化各个共享库
        self.ascend_cl = AscendCLLibrary()
        self.runtime = RuntimeLibrary()

        self.aclrt_dev_binary = self.runtime.rt_dev_binary
        self.aclrt_func_mode_type = self.runtime.rt_func_mode_type
        self.aclrt_args_ex = self.runtime.rt_args_ex
        self.aclrt_sm_desc = self.runtime.rt_sm_desc
        self.rt_task_cfg_info = self.runtime.rt_task_cfg_info

        self.ACL_SUCCESS = self.ascend_cl.ACL_SUCCESS

        self.aclmdl_ri_capture_mode = self.ascend_cl.aclmdl_ri_capture_mode
        self.aclmdl_ri_capture_status = self.ascend_cl.aclmdl_ri_capture_status
        self.aclmdl_ri = self.ascend_cl.aclmdl_ri
        self.aclrt_mem_malloc_policy = self.ascend_cl.aclrt_mem_malloc_policy
        self.aclrt_memcpy_kind = self.ascend_cl.aclrt_memcpy_kind


    def acl_init(self, config_path=None):
        """初始化 ACL：config_path 为配置文件路径（字符串），None 表示使用默认配置"""
        # 转换 Python 字符串为 C 兼容的 char*（None 对应 NULL）
        c_config_path = ctypes.c_char_p(config_path.encode('utf-8')) if config_path else None
        return self.ascend_cl.aclInit(c_config_path)

    def acl_finalize(self):
        """释放 ACL 所有资源：进程退出前必须调用，之后无法再使用 ACL 服务"""
        return self.ascend_cl.aclFinalize()

    def aclrt_set_device(self, device_id):
        """指定操作的设备"""
        return self.ascend_cl.aclrtSetDevice(ctypes.c_int32(device_id))

    def aclrt_reset_device(self, device_id):
        """重置指定设备：释放设备上所有资源（含默认上下文 / 流），建议先销毁显式创建的流 / 上下文"""
        return self.ascend_cl.aclrtResetDevice(ctypes.c_int32(device_id))

    def aclrt_create_stream(self):
        """创建流实例，返回 (错误码，流实例)"""
        stream = ctypes.c_void_p()
        ret = self.ascend_cl.aclrtCreateStream(ctypes.byref(stream))
        return ret, stream.value

    def aclrt_synchronize_stream(self, stream):
        """阻塞主机，直到指定流中所有任务完成"""
        stream_ptr = ctypes.cast(stream, ctypes.c_void_p) if stream else None
        return self.ascend_cl.aclrtSynchronizeStream(stream_ptr)

    def aclrt_destroy_stream(self, stream):
        """销毁流实例（销毁前需确保流中任务已完成，建议先调用 aclrt_synchronize_stream）"""
        stream_ptr = ctypes.cast(stream, ctypes.c_void_p) if stream else None
        return self.ascend_cl.aclrtDestroyStream(stream_ptr)

    def aclrt_malloc_host(self, size):
        """分配host内存（可用于 Host 与 Device 间数据交互）返回：(错误码，主机内存指针)，内存需用 aclrt_free 释放"""
        host_ptr = ctypes.c_void_p()
        ret = self.ascend_cl.aclrtMallocHost(ctypes.byref(host_ptr), ctypes.c_size_t(size))
        return ret, host_ptr

    def aclrt_create_context(self, device_id):
        """创建上下文（上下文是设备资源管理的容器，绑定到指定设备）返回：(错误码，上下文实例)"""
        context = ctypes.c_void_p()
        ret = self.ascend_cl.aclrtCreateContext(ctypes.byref(context), ctypes.c_int32(device_id))
        return ret, context

    def aclrt_destroy_context(self, context):
        """销毁上下文（销毁前需确保：1. 上下文内所有流已销毁 2. 流中任务已完成）"""
        context_ptr = ctypes.cast(context, ctypes.c_void_p) if context else None
        ret = self.ascend_cl.aclrtDestroyContext(context_ptr)
        return ret

    def aclrt_malloc_align32(self, size, policy):
        """分配 32 字节对齐的设备内存，返回 (错误码，设备内存指针)"""
        dev_ptr = ctypes.c_void_p()
        ret = self.ascend_cl.aclrtMallocAlign32(ctypes.byref(dev_ptr), ctypes.c_size_t(size), policy)
        return ret, dev_ptr.value

    def aclrt_free(self, dev_ptr):
        """释放设备内存（仅支持 aclrtMalloc 系列分配的内存）"""
        dev_ptr = ctypes.cast(dev_ptr, ctypes.c_void_p) if dev_ptr else None
        return self.ascend_cl.aclrtFree(dev_ptr)

    def aclrt_memcpy(self, dst, dst_max, src, count, kind):
        """同步内存拷贝（阻塞），支持 Host/Device 间各种组合"""
        dst_ptr = ctypes.cast(dst, ctypes.c_void_p) if dst else None
        src_ptr = ctypes.cast(src, ctypes.c_void_p) if src else None
        return self.ascend_cl.aclrtMemcpy(dst_ptr, ctypes.c_size_t(dst_max), src_ptr, ctypes.c_size_t(count), kind)

    def aclrt_memcpy_async(self, dst, dst_max, src, count, kind, stream):
        """异步内存拷贝（非阻塞），需调用 aclrtSynchronizeStream 确保完成"""
        dst_ptr = ctypes.cast(dst, ctypes.c_void_p) if dst else None
        src_ptr = ctypes.cast(src, ctypes.c_void_p) if src else None
        stream_ptr = ctypes.cast(stream, ctypes.c_void_p) if stream else None
        return self.ascend_cl.aclrtMemcpyAsync(dst_ptr, ctypes.c_size_t(dst_max), src_ptr, ctypes.c_size_t(count), kind,
                                               stream_ptr)

    # 封装aclmdlRICaptureBegin函数
    def aclmdl_ri_capture_begin(self, stream, mode):
        """开始捕获"""
        stream_ptr = ctypes.cast(stream, ctypes.c_void_p) if stream else None
        return self.ascend_cl.aclmdlRICaptureBegin(stream_ptr, mode)

    # 封装aclmdlRICaptureEnd函数
    def aclmdl_ri_capture_end(self, stream):
        """结束流捕获并获取模型"""
        stream_ptr = ctypes.cast(stream, ctypes.c_void_p) if stream else None
        model_ri = ctypes.c_void_p()

        ret = self.ascend_cl.aclmdlRICaptureEnd(
            stream_ptr,
            ctypes.byref(model_ri)
        )

        return ret, model_ri

    # 封装aclmdlRIExecuteAsync函数
    def aclmdl_ri_execute_async(self, model_ri, stream):
        """异步执行模型推理"""
        model_ri_ptr = ctypes.cast(model_ri, ctypes.c_void_p) if model_ri else None
        stream_ptr = ctypes.cast(stream, ctypes.c_void_p) if stream else None
        return self.ascend_cl.aclmdlRIExecuteAsync(model_ri_ptr, stream_ptr)

    # 封装aclmdlRIExecute函数
    def aclmdl_ri_execute(self, model_ri, timeout):
        """同步执行模型实例"""
        model_ri_ptr = ctypes.cast(model_ri, ctypes.c_void_p) if model_ri else None
        return self.ascend_cl.aclmdlRIExecute(model_ri_ptr, ctypes.c_int32(timeout))

    # 封装aclmdlRIDestroy函数
    def aclmdl_ri_destroy(self, model_ri):
        """销毁模型"""
        model_ri_ptr = ctypes.cast(model_ri, ctypes.c_void_p) if model_ri else None
        return self.ascend_cl.aclmdlRIDestroy(model_ri_ptr)

    def aclrt_dev_binary_register(self, binary_ptr, handle):
        """算子二进制注册到device"""
        return self.runtime.rtDevBinaryRegister(binary_ptr, handle)

    def aclrt_function_register(self, bin_handle, stub_func, stub_name, kernel_info_ext, func_mode):
        """注册内核"""
        stub_func_ptr = ctypes.cast(stub_func, ctypes.c_void_p) if stub_func else None
        return self.runtime.rtFunctionRegister(bin_handle, stub_func_ptr, stub_name, kernel_info_ext, func_mode)

    def aclrt_get_function_by_name(self, stub_name, stub_func):
        """根据函数名字获取函数句柄"""
        return self.runtime.rtGetFunctionByName(stub_name, stub_func)

    # 封装rtsLaunchKernelWithConfig函数
    def aclrt_launch_kernel_with_config(self, func_handle, block_dim, stream, cfg, args_handle, reserve=None):
        """启动内核函数"""
        func_handle_ptr = ctypes.cast(func_handle, ctypes.c_void_p) if func_handle else None
        stream_ptr = ctypes.cast(stream, ctypes.c_void_p) if stream else None
        cfg_ptr = ctypes.cast(cfg, ctypes.c_void_p) if cfg else None
        args_handle_ptr = ctypes.cast(args_handle, ctypes.c_void_p) if args_handle else None
        reserve_ptr = ctypes.cast(reserve, ctypes.c_void_p) if reserve else None

        return self.runtime.rtLaunchKernelWithConfig(
            func_handle_ptr,
            ctypes.c_uint32(block_dim),
            stream_ptr,
            cfg_ptr,
            args_handle_ptr,
            reserve_ptr
        )

    # 封装aclrtKernelLaunchWithFlagV2函数
    def aclrt_kernel_launch_with_flag_v2(self, stub_func, block_dim, args_info, sm_desc, stream, flags, cfg_info):
        """KernelLaunch"""
        # 转换参数为ctypes兼容类型
        stub_func_ptr = ctypes.cast(stub_func, ctypes.c_void_p) if stub_func else None
        stream_ptr = ctypes.cast(stream, ctypes.c_void_p) if stream else None

        if not isinstance(args_info, self.aclrt_args_ex):
            raise TypeError(f"args_info必须是{self.aclrt_args_ex.__name__}类型的实例")
        if not isinstance(sm_desc, self.aclrt_sm_desc) and sm_desc is not None:
            raise TypeError(f"sm_desc必须是{self.aclrt_sm_desc.__name__}类型的实例或None")
        if not isinstance(cfg_info, self.rt_task_cfg_info) and cfg_info is not None:
            raise TypeError(f"cfg_info必须是{self.rt_task_cfg_info.__name__}类型的实例或None")

        return self.runtime.rtKernelLaunchWithFlagV2(
            stub_func_ptr,
            ctypes.c_uint32(block_dim),
            ctypes.byref(args_info) if args_info else None,
            ctypes.byref(sm_desc) if sm_desc else None,
            stream_ptr,
            ctypes.c_uint32(flags),
            ctypes.byref(cfg_info) if cfg_info else None
        )

    def aclrt_dev_binary_unregister(self, binary_handle):
        """算子二进制卸载"""
        return self.runtime.rtDevBinaryUnRegister(binary_handle)

acl = ACLWrapper()