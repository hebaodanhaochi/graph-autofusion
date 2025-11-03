# SuperKernel IR 设计

## 概览与目标

SuperKernel IR 用于描述单个 superkernel 的完整执行逻辑，涵盖子算子信息、子算子间的执行顺序、并发同步关系以及内存复用约束等。位于同一 superkernel 内的多个算子被统称为“子算子（`subkernel`）”。

本文档给出 SuperKernel IR 的规范，包括关键概念、语义表达方式，以及向上衔接 AscendIR、ATen IR 等上层 IR 的潜在路径。

## 底层 IR 概念和表达

### 概念

- 流（`stream`）：与运行时（runtime）中的执行流对应，用于承载一组顺序执行的任务。
- 子任务（`subtask`）：描述绑定在某条流上的单个任务；任务可以是 AI Core 的计算，也可以是事件发送、等待等控制操作。

一个 superkernel 由一条或多条流上的子任务整体编译而成。完成编译后，用户只需调用一次 superkernel 的 launch，即可将全部子任务提交给设备执行。

### 表达示例

创建一个 superkernel：

```python
from superkernel.ir import SuperKernel as Sk
from superkernel.ir import AscComputeTask

# 定义一个 superkernel 实例
sk = Sk()

# 为 sk 创建一条流用于执行
stream = sk.create_stream(0)

# 添加多个顺序执行的计算任务
stream.AppendTask(AscComputeTask(kernel1, json1))
stream.AppendTask(AscComputeTask(kernel2, json2))
stream.AppendTask(AscComputeTask(kernel3, json3))
```

当前 IR 默认假设子算子编译后生成 JSON 描述，因此 superkernel 仍受限于 AscendC 在线编译能力。该约束会在未来支持更多编程语言时，通过扩展更底层或其他类别的 `ComputeTask` 类型来解除。

接下来，执行 superkernel：

```python
sk.launch(stream, argstable)
```

`argstable` 需要由调用方自行组装。布局规则为：申请一段连续内存，按照每条流中子任务的出现顺序依次拼接各个子任务的参数表；当存在多条流时，先排列最早创建的流上的全部子任务，再追加后续流的子任务参数。

`argstable` 排列规则：

| 内存中的字段 | 说明 | 来源 |
|------------|-----|------|
| kernel_params | 子任务 kernel 的输入、输出、workspace 地址 | 子任务 JSON 内的 `sub_operator_params` 字段 |
| extra_kerel_params/dynamic_op | 可选，当 op 需要 tiling key 才可 launch 时，有该字段，该字段有三个 8 字节，分别是：key, block_dim, wait_lock_index | |
| extra_kernel_params/notify | 可选，当 op 需要唤醒其他 op 时，有该字段 | |
| extra_kernel_params/wait | 可选，当 op 需要被其他 op 唤醒时，有该字段 | |

上述示例表示该子任务的 `argstable` 由 3 个 `uint64_t` 组成，依次为 `x` 输入地址、`y` 输出地址和 `workspace` 地址。
