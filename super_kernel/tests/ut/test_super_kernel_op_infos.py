#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and contiditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Minimal smoke test ensuring the UT harness executes."""

import os
import sys
import pytest
from unittest import mock
import importlib

THIS_FILE_NAME = __file__
FILE_PATH = os.path.dirname(os.path.realpath(THIS_FILE_NAME))
UTILS_FILE_PATH = os.path.join(FILE_PATH, "../")
sys.path.append(UTILS_FILE_PATH)
SUPER_KERNEL_PATH = os.path.join(FILE_PATH, "../../src")
sys.path.append(SUPER_KERNEL_PATH)
GLODEN_FILE_PATH = os.path.join(FILE_PATH, "./golden")

from utils import compare_files
from superkernel.super_kernel_op_infos import *

sub_op_add_json = {
    "binFileName": "te_op_add",
    "binFileSuffix": ".o",
    "blockDim": 36,
    "kernelName": "te_op_add",
    "sha256": "12345",
    "workspace": {
        "num": 1,
        "size": [
            32
        ],
        "type": [
            0
        ]
    },
    "sub_operator_params": [
        "input_x",
        "input_y",
        "output_z",
        "workspace"
    ],
    "sub_operator_kernel_type": "KERNEL_TYPE_AIV_ONLY",
    "sub_operator_kernel_name": {
        "AiCore": {
            "func_name": "add_aiv",
            "obj_files": "add_aiv.o"
        },
        "dav-c220-cube": {
            "func_name": "add_aic",
            "obj_files": "add_aic.o"
        },
        "dav-c220-vec": {
            "func_name": "add_aiv",
            "obj_files": "add_aiv.o"
        }
    },
    "sub_operator_early_start_set_flag": False,
    "sub_operator_early_start_wait_flag": False,
    "timestamp_option": False,
    "debugBufSize": 0,
    "debugOptions": ""
}


class TestSuperKernelOpInfos:
    @staticmethod
    def setup_method():
        print(f"---------------SetUp---------------")

    @staticmethod
    def teardown_method():
        print(f"--------------TearDown-------------")

    @staticmethod
    def test_gen_symbol_rename_file(tmp_dir):
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "add"
        }
        sub_operator = SubOperatorInfos(0, info_dict, 0, {})
        with mock.patch("json.load", return_value=sub_op_add_json):
            with mock.patch.object(CommonUtility, 'get_kernel_meta_dir', return_value=tmp_dir):
                with mock.patch.object(CommonUtility, 'get_chip_version', return_value="c220"):
                    rename_file_path_list = []
                    kernel_meta_dir = CommonUtility.get_kernel_meta_dir()
                    sub_operator.split_mode = 2
                    for i in range(1, sub_operator.split_mode):
                        rename_file_name = f'{sub_operator.kernel_name}_rename_file_{i}.txt'
                        rename_file_path_list.append(os.path.join(kernel_meta_dir, rename_file_name))

                    dynamic_func_names = {
                        "tiling_key": {
                            "dav-c220-cube": "cube_kernel_name"
                        }
                    }
                    new_kernel_names_list = gen_symbol_rename_file(dynamic_func_names, rename_file_path_list,
                                                                   sub_operator.split_mode)
                    assert ["cube_kernel_name_split1"] in new_kernel_names_list

    @staticmethod
    def test_split_dynamic_o_in_super_kernel(tmp_dir):
        kernel_info = {
            "op_list": [],
        }
        super_operator = SuperOperatorInfos(kernel_info, "test_split_dynamic_o_in_super_kernel")
        tmp_dir_str = str(tmp_dir)
        orign_bin_path = os.path.join(tmp_dir_str, "original.o")
        rename_file = os.path.join(tmp_dir_str, "rename.txt")
        
        with mock.patch('subprocess.run'):
            with mock.patch.object(CommonUtility, 'get_kernel_meta_dir', return_value=tmp_dir_str):
                with mock.patch('os.path.exists') as mock_exists:
                    new_bin_path_exist_mock = os.path.join(tmp_dir_str, "original_split1.o")
                    mock_exists.side_effect = lambda path: path == new_bin_path_exist_mock
                    new_bin_path = split_dynamic_o_in_super_kernel(
                        orign_bin_path, rename_file, 1, super_operator.compile_log_path
                    )
                    assert "_split1.o" in new_bin_path

        with mock.patch('subprocess.run', side_effect=subprocess.CalledProcessError(1, "cmd")):
            with mock.patch.object(CommonUtility, 'get_kernel_meta_dir', return_value=tmp_dir_str):
                with mock.patch.object(CommonUtility, 'ascendc_raise_python_err'):
                    split_dynamic_o_in_super_kernel(
                        orign_bin_path, rename_file, 1, super_operator.compile_log_path
                    )

    @staticmethod
    def test_get_sub_op_streamid():
        op_info = {}
        op_info['stream_id'] = 1
        get_sub_op_streamid(op_info)

    @staticmethod
    def test_gen_op_options():
        kernel_info = {
            "op_list": [],
        }
        super_operator = SuperOperatorInfos(kernel_info, "test_gen_op_options")
        super_operator.enable_double_stream = True
        super_operator.gen_op_options()

    @staticmethod
    def test_print_send_recv_info(tmp_dir):
        kernel_info = {
            "op_list": [],
        }
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "add"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            with mock.patch.object(CommonUtility, 'get_kernel_meta_dir', return_value=tmp_dir):
                super_operator = SuperOperatorInfos(kernel_info, "test_print_send_recv")
                sub_op = SubOperatorInfos(0, info_dict, 0, {})
                super_operator.info_base = [sub_op]
                super_operator.print_send_recv_info("test_stage")

    @staticmethod
    def test_split_op_by_kernel_type():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "add"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_split_by_type")
            
            # Create sub operators with different kernel types
            sub_op1 = SubOperatorInfos(0, info_dict, 0, {})
            sub_op1.kernel_type = KernelMetaType.KERNEL_TYPE_AIC_ONLY
            
            sub_op2 = SubOperatorInfos(1, info_dict, 0, {})
            sub_op2.kernel_type = KernelMetaType.KERNEL_TYPE_AIV_ONLY
            
            super_operator.info_base = [sub_op1, sub_op2]
            super_operator.split_op_by_kernel_type()
            
            assert len(super_operator.cub_op_list) >= 1
            assert len(super_operator.vec_op_list) >= 1

    @staticmethod
    def test_get_task_type():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "add"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_get_task_type")
            op = SubOperatorInfos(0, info_dict, 0, {})
            
            op.kernel_type = KernelMetaType.KERNEL_TYPE_AIC_ONLY
            assert super_operator.get_task_type(op) == "cub"
            
            op.kernel_type = KernelMetaType.KERNEL_TYPE_AIV_ONLY
            assert super_operator.get_task_type(op) == "vec"
            
            op.kernel_type = KernelMetaType.KERNEL_TYPE_MIX_AIC_1_1
            assert super_operator.get_task_type(op) == "mix"

    @staticmethod
    def test_gen_sync_name():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "add"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_gen_sync_name")
            pre_op = SubOperatorInfos(0, info_dict, 0, {})
            current_op = SubOperatorInfos(1, info_dict, 0, {})
            
            pre_op.kernel_type = KernelMetaType.KERNEL_TYPE_MIX_AIC_1_1
            current_op.kernel_type = KernelMetaType.KERNEL_TYPE_MIX_AIC_1_1
            assert super_operator.gen_sync_name(pre_op, current_op) == "cub:vec;vec:cub"
            
            pre_op.kernel_type = KernelMetaType.KERNEL_TYPE_MIX_AIC_1_1
            current_op.kernel_type = KernelMetaType.KERNEL_TYPE_AIC_ONLY
            assert super_operator.gen_sync_name(pre_op, current_op) == "vec:cub"

            pre_op.kernel_type = KernelMetaType.KERNEL_TYPE_MIX_AIC_1_1
            current_op.kernel_type = KernelMetaType.KERNEL_TYPE_AIV_ONLY
            assert super_operator.gen_sync_name(pre_op, current_op) == "cub:vec"
            
            pre_op.kernel_type = KernelMetaType.KERNEL_TYPE_AIC_ONLY
            current_op.kernel_type = KernelMetaType.KERNEL_TYPE_MIX_AIC_1_1
            assert super_operator.gen_sync_name(pre_op, current_op) == "cub:vec"

            pre_op.kernel_type = KernelMetaType.KERNEL_TYPE_AIV_ONLY
            current_op.kernel_type = KernelMetaType.KERNEL_TYPE_MIX_AIC_1_1
            assert super_operator.gen_sync_name(pre_op, current_op) == "vec:cub"

            pre_op.kernel_type = KernelMetaType.KERNEL_TYPE_AIC_ONLY
            current_op.kernel_type = KernelMetaType.KERNEL_TYPE_AIV_ONLY
            assert super_operator.gen_sync_name(pre_op, current_op) == "cub:vec"

    @staticmethod
    def test_insert_sync_event():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "test_op"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_insert_sync_event")
            pre_op = SubOperatorInfos(0, info_dict, 0, {})
            current_op = SubOperatorInfos(1, info_dict, 0, {})
            
            pre_op.kernel_type = KernelMetaType.KERNEL_TYPE_AIC_ONLY
            current_op.kernel_type = KernelMetaType.KERNEL_TYPE_AIV_ONLY
            pre_op.kernel_name_for_multi_stream = "pre_op_kernel_name"
            current_op.kernel_name_for_multi_stream = "current_op_kernel_name"
            super_operator.cub_op_list = [pre_op]
            super_operator.vec_op_list = [current_op]
            super_operator.insert_sync_event(pre_op, current_op)
            assert len(pre_op.send_info) > 0
            assert len(current_op.recv_info) > 0

            pre_op.kernel_type = KernelMetaType.KERNEL_TYPE_AIV_ONLY
            current_op.kernel_type = KernelMetaType.KERNEL_TYPE_AIC_ONLY
            super_operator.cub_op_list = [current_op]
            super_operator.vec_op_list = [pre_op]
            super_operator.insert_sync_event(pre_op, current_op)
            assert len(pre_op.send_info) > 0
            assert len(current_op.recv_info) > 0

    @staticmethod
    def test_insert_sync_by_stream_idx():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "test_op"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_insert_sync_by_stream_idx")
            op1 = SubOperatorInfos(0, info_dict, 0, {})
            op1.stream_index = 0
            op1.kernel_type = KernelMetaType.KERNEL_TYPE_AIC_ONLY
            op2 = SubOperatorInfos(1, info_dict, 0, {})
            op2.stream_index = 0
            op2.kernel_type = KernelMetaType.KERNEL_TYPE_AIV_ONLY
            super_operator.info_base = [op1, op2]
            super_operator.cub_op_list = [op1]
            super_operator.vec_op_list = [op2]
            
            super_operator.insert_sync_by_stream_idx()
            assert len(op1.send_info) > 0
            assert len(op2.recv_info) > 0
    
    @staticmethod
    def test_insert_sync_by_event():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "test_op"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_insert_sync_by_event")
            
            op1 = SubOperatorInfos(0, info_dict, 0, {})
            op1.send_event_list = [100]
            op1.kernel_type = KernelMetaType.KERNEL_TYPE_AIC_ONLY
            
            op2 = SubOperatorInfos(0, info_dict, 0, {})
            op2.recv_event_list = [100]
            op2.kernel_type = KernelMetaType.KERNEL_TYPE_AIV_ONLY
            
            super_operator.info_base = [op1, op2]
            super_operator.cub_op_list = [op1]
            super_operator.vec_op_list = [op2]
            
            super_operator.insert_sync_by_event()
            assert len(op1.send_info) > 0
            assert len(op2.recv_info) > 0

    @staticmethod
    def test_insert_sync_for_notify():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "test_op"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_sync_notify")
            
            op1 = SubOperatorInfos(0, info_dict, 0, {})
            op1.kernel_type = KernelMetaType.KERNEL_TYPE_MIX_AIC_1_1
            op1.notify_block = {'aic': 'notify_code', 'aiv': 'notify_code'}
            op1.tmp_notify_block = {'aic': 'tmp_notify', 'aiv': 'tmp_notify'}
            op1.stream_index = 0
            op1.send_info = ['cub']
            
            op2 = SubOperatorInfos(1, info_dict, 0, {})
            op2.kernel_type = KernelMetaType.KERNEL_TYPE_AIC_ONLY
            op2.stream_index = 1
            op2.kernel_name_for_multi_stream = 'cub'
            
            super_operator.info_base = [op1, op2]
            super_operator.cub_op_list = [op1]
            super_operator.vec_op_list = [op2]
            
            super_operator.insert_sync_for_notify()

    @staticmethod
    def test_remove_info_by_name():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "test_op"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_remove_info_by_name")
            
            op1 = SubOperatorInfos(0, info_dict, 0, {})
            op1.kernel_name_for_multi_stream = "op1"
            op1.send_info = {"op1": "cub:vec"}
            
            op2 = SubOperatorInfos(1, info_dict, 0, {})
            op2.recv_info = {"op2": "cub:vec"}
            
            super_operator.info_base = [op1, op2]
            
            super_operator.remove_info_by_name("op1", "op2", True, "")
            assert "op2" not in op1.recv_info

            super_operator.remove_info_by_name("op1", "op2", False, "")
            assert "op2" not in op1.send_info
            
            super_operator.remove_info_by_name("op1", "op2", True, "new_content")
            assert op1.recv_info.get("op2") == "new_content"

            super_operator.remove_info_by_name("op1", "op2", False, "new_content")
            assert op1.send_info.get("op2") == "new_content"

    @staticmethod
    def test_get_remain_events():
        kernel_info = {"op_list": []}
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_get_remain_events")
            
            origin_events = "cub:vec;vec:cub;cub:cub"
            delete_event = "vec:cub"
            
            result = super_operator.get_remain_events(origin_events, delete_event)
            assert result == "cub:vec;cub:cub"

    @staticmethod
    def test_get_idx():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "test_op"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_get_idx")
            
            op1 = SubOperatorInfos(0, info_dict, 0, {})
            op1.kernel_name_for_multi_stream = "op1"
            
            op2 = SubOperatorInfos(1, info_dict, 0, {})
            op2.kernel_name_for_multi_stream = "op2"
            
            super_operator.vec_op_list = [op1]
            super_operator.cub_op_list = [op2]
            
            idx = super_operator.get_idx("op1", True)
            assert idx == 0
            
            idx = super_operator.get_idx("op2", False)
            assert idx == 0

    @staticmethod
    def test_judge_remove():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "test_op"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_judge_remove")
            
            op1 = SubOperatorInfos(0, info_dict, 0, {})
            op1.kernel_name_for_multi_stream = "op1"
            op1.recv_info = {"op2": "cub:vec"}
            op2 = SubOperatorInfos(1, info_dict, 0, {})    
            op2.kernel_name_for_multi_stream = "op2"        
            super_operator.cub_op_list = [op1, op2]
            super_operator.vec_op_list = [op1, op2]
            result = super_operator.judge_remove("op1", "op2", True)
            assert result == True

            op1.recv_info = {"op1": "cub:vec"}
            result = super_operator.judge_remove("op1", "op2", True)
            assert result == False

            op1 = SubOperatorInfos(0, info_dict, 0, {})
            op1.kernel_name_for_multi_stream = "op1"
            op1.recv_info = {"op2": "vec:cub"}
            op2 = SubOperatorInfos(1, info_dict, 0, {})
            op2.kernel_name_for_multi_stream = "op2"
            super_operator.cub_op_list = [op1, op2]
            super_operator.vec_op_list = [op1, op2]
            result = super_operator.judge_remove("op1", "op2", False)
            assert result == True

            op1.recv_info = {"op1": "vec:cub"}
            result = super_operator.judge_remove("op1", "op2", False)
            assert result == False

    @staticmethod
    def test_remove_crossed_line_sync():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "test_op"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_remove_crossed_line_sync")
            op1 = SubOperatorInfos(0, info_dict, 0, {})
            op1.kernel_name_for_multi_stream = "op1"
            op2 = SubOperatorInfos(1, info_dict, 0, {})    
            op2.kernel_name_for_multi_stream = "op2"
            super_operator.cub_op_list = [op1, op2]
            super_operator.vec_op_list = [op1, op2]

            op1.send_info = {"op2": "cub:vec"}
            op1.recv_info = {"op2": "cub:vec"}
            super_operator.remove_crossed_line_sync()

            op1.send_info = {"op2": "vec:cub"}
            op1.recv_info = {"op2": "vec:cub"}   
            super_operator.remove_crossed_line_sync()

    @staticmethod
    def test_remove_multi_send_info():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "test_op"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_remove_multi_send_info")
            
            op1 = SubOperatorInfos(0, info_dict, 0, {})
            op1.kernel_name_for_multi_stream = "op1"
            op1.send_info = {"op2": "vec:cub", "op3": "vec:cub"}
            super_operator.vec_op_list = [op1]
            super_operator.remove_multi_send_info()

            super_operator.cub_op_list = [op1]
            op1.send_info = {"op2": "cub:vec", "op3": "cub:vec"}
            super_operator.remove_multi_send_info()

    @staticmethod
    def test_remove_multi_recv_info():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "test_op"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_remove_multi_recv_info")
            
            op1 = SubOperatorInfos(0, info_dict, 0, {})
            op1.kernel_name_for_multi_stream = "op1"
            op1.recv_info = {"op2": "cub:vec", "op3": "cub:vec"}
            super_operator.vec_op_list = [op1]
            super_operator.remove_multi_recv_info()

            super_operator.cub_op_list = [op1]
            op1.recv_info = {"op2": "vec:cub", "op3": "vec:cub"}
            super_operator.remove_multi_recv_info()

    @staticmethod
    def test_print_vec_cub_list_info():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "test_op"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_print_vec_cub_list_info")
            op1 = SubOperatorInfos(0, info_dict, 0, {})
            op1.kernel_name_for_multi_stream = "op1"
            op1.stream_index = 0
            op1.send_info = {"op1": "cub:vec"}
            op1.recv_info = {"op2": "cub:vec"}
            super_operator.vec_op_list = [op1]
            super_operator.cub_op_list = [op1]
            
            super_operator.print_vec_cub_list_info()

    @staticmethod
    def test_optimize_sync_pass():
        kernel_info = {"op_list": []}
        info_dict = {
            "bin_path": "",
            "json_path": "",
            "kernel_name": "test_op"
        }
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            super_operator = SuperOperatorInfos(kernel_info, "test_optimize_sync_pass")
            op1 = SubOperatorInfos(0, info_dict, 0, {})
            op1.kernel_name_for_multi_stream = "op1"
            op1.send_info = {"op1": "cub:vec"}
            op1.recv_info = {"op2": "cub:vec"}
            super_operator.vec_op_list = [op1]
            super_operator.cub_op_list = [op1]
            super_operator.info_base = [op1]
            
            super_operator.optimize_sync_pass()

    @staticmethod
    def test_creat_compile_log(tmp_dir):
        kernel_info = {"op_list": []}
        
        with mock.patch("json.load", return_value=sub_op_add_json):
            with mock.patch.object(CommonUtility, 'get_kernel_meta_dir', return_value=tmp_dir):
                with mock.patch("superkernel.super_kernel_op_infos.get_op_debug_config", return_value="dump_cce"):
                    super_operator = SuperOperatorInfos(kernel_info, "test_creat_compile_log")
                    super_operator.creat_compile_log()
                    assert str(tmp_dir) in str(super_operator.compile_log_path)


if __name__ == "__main__":
    pytest.main()



