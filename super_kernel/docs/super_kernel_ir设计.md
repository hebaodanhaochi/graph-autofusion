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

## 底层 Graph IR 概念和表达

与前述底层 IR 相比，底层 Graph IR 聚焦于以流为载体的图结构表达，强调子算子间的连边关系和内存约束。

### 概念

- 子算子（`subkernel`）：流上的一个子算子节点，包含两类信息：其一是算子的执行实体（二进制 `bin` 及对应的 `argstable` 拼装方式）；其二是图属性，包括连边关系、输入输出内存尺寸以及内存复用关系。
- CANN 可编译子算子（`CANN Compilable subkernel`）：符合 CANN 编译规范的子算子。此类节点以编译入口脚本及编译选项替代预生成的二进制信息，其余图属性与标准 `subkernel` 相同。

### 表达示例

```python
from superkernel.ir import GraphSuperKernel as Gsk

sk = Gsk()
stream = sk.create_stream(0)

i0 = sk.create_input(0, 224 * 224 * 2)  # index, size
i1 = sk.create_input(1, 224 * 224 * 2)

abs = CannCompilableSubKernel(compiler="/path/to/abs.py")(
    stream, inputs=(i0, ), outputs_sizes=(224 * 224 * 2, )
)

add = CannCompilableSubKernel(compiler="/path/to/add.py")(
    stream, inputs=(abs, i1), output_sizes=(224 * 224 * 2,)
)
mul = CannCompilableSubKernel(compiler="/path/to/mul.py")(
    stream, inputs=(abs, i1), output_sizes=(224 * 224 * 2,)
)
sub = CannCompilableSubKernel(compiler="/path/to/sub.py")(
    stream, inputs=(add, mul), output_sizes=(224 * 224 * 2,)
)

sk.set_output(0, sub)
```

Graph IR 在编译阶段即可推导完整的 `argstable` 布局，因此在运行时仅需提供输入输出地址：

```python
sk.compile()
ws_addrs = [alloc(ws_size) for ws_size in sk.workspace_sizes]
sk.launch(stream, inputs=(i0_addr, i1_addr), outputs=(o0_addr,), workspaces=ws_addrs)
```

在编译之前，可以计算并指定内存复用关系：

```python
sub.reuse(abs)  # sub 复用 abs 的内存
```

也可以在构图时直接指定内存复用关系：

```python
# ... 前面的构图代码相同

sub = CannCompilableSubKernel(compiler="/path/to/sub.py")(
    stream, inputs=(add, mul), output_sizes=(224 * 224 * 2,), outs=(abs, )
)

# ... 后面的构图代码相同
```