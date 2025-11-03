from tbe.tikcpp.super_kernel_utility import KernelMetaType, STR_TO_KERNEL_TYPE_V220
import json


class AscComputeTask:
    def __init__(self, bin_path: str, json_path: str):
        self._bin_path = bin_path
        self._json_path = json_path
    
    def init(self):
        self._load_json()

    @staticmethod
    def from_json(json: dict):
        return AscComputeTask(
            bin_path=json["bin_path"],
            json_path=json["json_path"]
        )
    
    @property
    def bin_path(self) -> str:
        return self._bin_path

    @property
    def json_path(self) -> str:
        return self._json_path

    @property
    def kernel_name(self) -> str:
        return self._kernel_name
    
    @property
    def called_kernel_name(self) -> str:
        return self._called_kernel_name

    # todo remove _in_json
    @property
    def split_mode_in_json(self) -> int:
        return self._split_mode_in_json
    
    @property
    def kernel_type(self) -> KernelMetaType:
        return self._kernel_type
    
    @property
    def block_dim(self) -> int:
        return self._block_dim
    
    @property
    def timestamp_option(self) -> bool:
        return self._timestamp_option

    @property
    def with_sync_all(self) -> bool:
        return self._with_sync_all

    @property
    def debug_option(self) -> str:
        return self._debug_option
    
    @property
    def debug_size(self) -> int:
        return self._debug_size

    @property
    def kernel_params_without_index(self) -> tuple:
        return self._kernel_params_without_index

    @property
    def early_start_set_flag(self) -> bool:
        return self._early_start_set_flag

    @property
    def early_start_wait_flag(self) -> bool:
        return self._early_start_wait_flag

    def _load_json(self):
        with open(self.json_path, 'r') as fd:
            data = json.load(fd)
            self._kernel_name: str = data["kernelName"]
            # self.kernel_name_for_multi_stream: str = self.kernel_name + "_" + str(self.index)
            self._called_kernel_name: dict = data["sub_operator_kernel_name"]
            self._split_mode_in_json: int = data.get("split_mode")
            self._kernel_type: KernelMetaType = STR_TO_KERNEL_TYPE_V220[data["sub_operator_kernel_type"]]
            self._block_dim: int = data["blockDim"]
            self._timestamp_option: bool = "timestamp" in data.get("debugOptions", "") \
                            or "printf" in data.get("debugOptions", "") \
                            or "assert" in data.get("debugOptions", "")
            self._with_sync_all: bool = data.get("sub_op_with_sync_all", False)
            if self.timestamp_option == True:
                self._debug_option: str = data["debugOptions"]
                self._debug_size: int = data["debugBufSize"]
            else:
                self._debug_option: str = ""
                self._debug_size: int = 0
            self._kernel_params_without_index = tuple(data["sub_operator_params"])
            self._early_start_set_flag = data['sub_operator_early_start_set_flag']
            self._early_start_wait_flag = data['sub_operator_early_start_wait_flag']
    
    def to_json(self, stream_id=-1) -> dict:
        json_dict = {
            "bin_path": self.bin_path,
            "json_path": self.json_path
        }

        if stream_id != -1:
            json_dict["stream_id"] = stream_id
            
        return json_dict