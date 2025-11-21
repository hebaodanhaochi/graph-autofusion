
#if 1
#include "kernel_operator.h"

template<bool aic_flag>
__aicore__ inline void NotifyFunc(GM_ADDR notify_lock_addr)
{
    if constexpr (aic_flag) {
        if (get_block_idx() == 0) {
            __gm__ uint64_t* notifyLock = reinterpret_cast<__gm__ uint64_t*>(notify_lock_addr);
            *notifyLock = 1;
            dcci(notifyLock, 0, 2);
        }
    } else {
        if (AscendC::GetBlockIdx() == 0) {
            __gm__ uint64_t* notifyLock = reinterpret_cast<__gm__ uint64_t*>(notify_lock_addr);
            *notifyLock = 1;
            dcci(notifyLock, 0, 2);
        }
    }
}


template<bool aic_flag>
__aicore__ inline void WaitFunc(GM_ADDR wait_lock_addr)
{
    if constexpr (aic_flag) {
        __gm__ volatile uint64_t* waitLock = reinterpret_cast<__gm__ uint64_t*>(wait_lock_addr);
        if (get_block_idx() == 0) {
            dcci(waitLock, 0, 2);
            while(*waitLock != 1) {
                dcci(waitLock, 0, 2);
            }
        }
    } else {
        __gm__ volatile uint64_t* waitLock = reinterpret_cast<__gm__ uint64_t*>(wait_lock_addr);
        if (AscendC::GetBlockIdx() == 0) {
            dcci(waitLock, 0, 2);
            while(*waitLock != 1) {
                dcci(waitLock, 0, 2);
            }
        }
    }
}

__aicore__ inline void auto_gen_test_gen_2_real_stream_super_kernel_file_kernel_aic(void) {
    GM_ADDR *param_base = (GM_ADDR *)get_para_base();
    //begin func call of sub operator 
}

__aicore__ inline void auto_gen_test_gen_2_real_stream_super_kernel_file_kernel_aiv(void) {
    GM_ADDR *param_base = (GM_ADDR *)get_para_base();
    //begin func call of sub operator 
}

extern "C"  __global__ __attribute__((aligned(512))) __aicore__ void auto_gen_test_gen_2_real_stream_super_kernel_file_kernel(void) {
    GM_ADDR *param_base = (GM_ADDR *)get_para_base();
    GM_ADDR ffts_addr = param_base[0];
    if (ffts_addr != nullptr) {
        set_ffts_base_addr((uint64_t)ffts_addr);
    }

    if ASCEND_IS_AIC {
        auto_gen_test_gen_2_real_stream_super_kernel_file_kernel_aic();
    }
    if ASCEND_IS_AIV {
        auto_gen_test_gen_2_real_stream_super_kernel_file_kernel_aiv();
    }
}

ddr_split2 = 0;
    uint64_t aiv_func_addr_split3 = 0;
    uint64_t aic_func_addr_split3 = 0;
    //begin func call of sub operator 
}

extern "C"  __global__ __attribute__((aligned(512))) __aicore__ void auto_gen_test_gen_2_real_stream_super_kernel_file_kernel(void) {
    GM_ADDR *param_base = (GM_ADDR *)get_para_base();
    GM_ADDR ffts_addr = param_base[0];
    if (ffts_addr != nullptr) {
        set_ffts_base_addr((uint64_t)ffts_addr);
    }

    if ASCEND_IS_AIC {
        auto_gen_test_gen_2_real_stream_super_kernel_file_kernel_aic();
    }
    if ASCEND_IS_AIV {
        auto_gen_test_gen_2_real_stream_super_kernel_file_kernel_aiv();
    }
}

