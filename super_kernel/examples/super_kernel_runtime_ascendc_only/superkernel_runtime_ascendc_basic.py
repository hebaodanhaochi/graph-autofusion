import os
import sys
import ctypes

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
os.environ["LD_LIBRARY_PATH"] = "/home/zhanjun/Ascend/latest/lib64"

from third_party.acl.acl_wrapper import acl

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


if __name__ == '__main__':
    ret = acl.acl_init()
    assert ret == acl.ACL_SUCCESS, f"acl.init failed, ret: {ret}"

    ret = acl.aclrt_set_device(0)
    assert ret == acl.ACL_SUCCESS, f"aclrt_set_device failed, ret: {ret}"

    ret, stream = acl.aclrt_create_stream()
    assert ret == acl.ACL_SUCCESS, f"aclrt_create_stream failed, ret: {ret}"

    size = 1024
    ret, host_ptr = acl.aclrt_malloc_host(size)
    assert ret == acl.ACL_SUCCESS, f"aclrt_malloc_host failed, ret: {ret}"

    float_array_ptr = write_data_to_host_memory(host_ptr, size)

    ret, device_ptr = acl.aclrt_malloc_align32(size, acl.aclrt_mem_malloc_policy.ACL_MEM_MALLOC_HUGE_FIRST)
    assert ret == acl.ACL_SUCCESS, f"aclrt_malloc_align32 failed, ret: {ret}"

    ret = acl.aclrt_memcpy_async(device_ptr, size, host_ptr, size, acl.aclrt_memcpy_kind.ACL_MEMCPY_HOST_TO_DEVICE, stream)
    assert ret == acl.ACL_SUCCESS, f"aclrt_memcpy_async failed, ret: {ret}"

    ret = acl.aclrt_synchronize_stream(stream)
    assert ret == acl.ACL_SUCCESS, f"aclrt_synchronize_stream failed, ret: {ret}"

    ret, host_new_ptr = acl.aclrt_malloc_host(size)
    assert ret == acl.ACL_SUCCESS, f"aclrt_malloc_host_new failed, ret: {ret}"

    ret = acl.aclrt_memcpy(host_new_ptr, size, device_ptr, size, acl.aclrt_memcpy_kind.ACL_MEMCPY_DEVICE_TO_HOST)
    assert ret == acl.ACL_SUCCESS, f"aclrt_memcpy failed, ret: {ret}"

    # 方法2: 转换为特定类型指针（如float数组）
    float_array_ptr = ctypes.cast(host_new_ptr, ctypes.POINTER(ctypes.c_float * (size // 4)))

    print_float_array_ptr(float_array_ptr)

    acl.aclrt_free(host_new_ptr)
    assert ret == acl.ACL_SUCCESS, f"aclrt_memcpy_async failed, ret: {ret}"

    ret = acl.aclrt_free(device_ptr)
    assert ret == acl.ACL_SUCCESS, f"aclrt_free failed, ret: {ret}"

    ret = acl.aclrt_free(host_ptr)
    assert ret == acl.ACL_SUCCESS, f"aclrt_free failed, ret: {ret}"

    ret = acl.aclrt_destroy_stream(stream)
    assert ret == acl.ACL_SUCCESS, f"aclrt_destroy_stream failed, ret: {ret}"

    ret = acl.aclrt_reset_device(0)
    assert ret == acl.ACL_SUCCESS, f"aclrt_reset_device failed, ret: {ret}"

    ret = acl.acl_finalize()
    assert ret == acl.ACL_SUCCESS, f"acl_finalize failed, ret: {ret}"