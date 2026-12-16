# DeepEP 1C2V 双卡教学项目

现在从 [`learning/`](learning/) 开始。这个目录按 AIV 搬运、AIC 矩阵乘、双卡 IPC 和 Dispatch 的顺序逐步练习。当前已经在 Ascend950PR 上跑通单卡 AIV、单卡 Matmul，以及双卡 `rank 0 → rank 1` 的单向 Dispatch。下一步是让 rank 1 的 AIC 直接使用收到的 token。

## 在 950PR 服务器上运行

在仓库根目录执行。先加载服务器实际安装的 CANN 环境。前两步使用当前进程可见的逻辑设备 0，Dispatch 需要两张支持 P2P 访问的卡。

```bash
source /usr/local/Ascend/cann/set_env.sh  # 按实际安装路径替换

# 1. 单卡 AIV
bash learning/build.sh
./build/learning/first_kernel_demo

# 2. 单卡 AIC Matmul
bash learning/build.sh matmul
./build/learning/first_matmul_demo

# 3. 双卡单向 Dispatch
bash learning/build.sh dispatch
bash learning/run_dispatch.sh 0 1
```

| 练习 | 从哪里读 | 成功时看到什么 |
| --- | --- | --- |
| 单卡 AIV | [Host](learning/host/main.cpp) 分配 GM、创建 stream、同步并把结果拷回 CPU。[Kernel](learning/kernel/first_kernel.cpp) 在 UB 生成 8 个整数，再搬到 GM。 | `Success: All values are 7` |
| 单卡 AIC | [Host](learning/host/matmul_main.cpp) 准备 tiling、workspace 和矩阵。[Kernel](learning/kernel/first_matmul.cpp) 执行 `16×16` 的 Matmul。逻辑上只有 A 的第 0 行是 token，Host 只校验 C 的第 0 行。 | `Matmul: all 16 token values match` |
| 双卡 Dispatch | [Host](learning/host/dispatch_main.cpp) 建立 IPC 映射。[发送 AIV](learning/kernel/dispatch_send.cpp) 写 token 和 ready，[接收 AIV](learning/kernel/dispatch_recv.cpp) 等 ready 后读取。 | `Dispatch: all token values match`，随后打印 `rank 0 exit=0, rank 1 exit=0` |

## 跟着一个 token 看 Dispatch

1. **Host 建立对端窗口映射。** rank 0 发布自己的 PID。rank 1 分配并清零 GM 收件窗口，把 rank 0 的 PID 加入允许名单，并发布定长二进制 IPC key。rank 0 导入这个 key 后，就拿到了可供发送 kernel 使用的对端窗口地址。
2. **发送 AIV 先写数据，再发布 ready。** rank 0 把 16 个 FP16 元素从本卡 GM 搬进 UB，再写入 rank 1 的 `DispatchData`。等数据搬运完成，再向 rank 1 的 `DispatchReady` 写入 1。两个区域在 [layout.h](layout.h) 中用字节偏移定义。
3. **接收 AIV 看到 ready 后再读数据。** rank 1 轮询本卡 GM 中的 ready，看到 1 后才把 token 搬到本卡的输出 GM。Host 等 stream 完成后拷回结果，逐项校验 16 个元素。

`sender.done` 用于 Host 侧清理。rank 0 完成发送并关闭导入映射后才发布它，rank 1 据此确认可以清理导出窗口。接收 kernel 通过 GM 中的 `DispatchReady` 判断何时能读 token。

## 接下来怎么学

先把 rank 1 的接收输出扩成已验证的 `16×16` Matmul 输入。接收前清零，收到的 token 写在第 0 行，随后在同一个 stream 上启动 AIC。接通后再练习 Combine 回源和两轮窗口复用，最后对照主线练习同一组 1 AIC 和 2 AIV 的核间交接。

上面的编译和运行结果来自 950PR 服务器上的 `learning/` 练习。950DT 和下方根目录完整往返样例的 CANN 编译、双卡实测仍待验证。

## 完整 1C2V 与主线源码参考

<details>
<summary>展开根目录的完整往返样例、两轮校验及对应的主线源码</summary>

在同一台机器上用两张 Ascend950 卡，每张卡启动一个 rank、一个专家和一组 `1 AIC + 2 AIV`。rank 0 的 token 只去 rank 1，rank 1 的 token 只去 rank 0。每个 rank 的 kernel 完成 `Dispatch → 专家 Matmul → Combine`，结果返回 token 的源 rank。

项目使用 AscendCL IPC 映射对端 GM，再由设备上的 AIV 直接写入对端 GM。主线使用 HCCL/MC2 窗口，教学项目用 IPC 提供同一种读写关系。构建只依赖 CANN 和系统工具，无需编译 Python 扩展、主线工程或 CATLASS。专家计算压缩为一次 FP16 × FP16 → FP32 Matmul，路由权重固定为 1。

### 完整往返样例的构建和运行

需要 Linux、Bash 5.1+、GNU Coreutils、CMake 3.16+，以及支持 `dav-3510` 的 CANN 9.1 或更新版本和配套驱动。两张卡都必须支持到对方的 P2P 访问。设备号使用当前进程可见的逻辑编号。构建目标参考官方 Ascend950 Matmul 样例。[CANN Matmul 样例](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/04_advanced_api/00_matmul/matmul)

```bash
source /usr/local/Ascend/cann/set_env.sh  # 按实际安装路径替换
bash build.sh
bash run.sh 0 1
```

`run.sh` 启动两个进程，每个进程连续 launch 两轮，复用同一个 stream 和窗口。Host 每轮只换输入、用 NaN 覆盖输出缓冲，再让 kernel 运行。每个 rank 逐项比较 16 个输出，并检查两块 ready 的全部 8 个字都归零。输入和权重都是可精确表示的小整数，FP32 输出可以直接比较。两个 rank 都通过两轮后，脚本才会打印 `PASS`。Host 等待文件有 60 秒上限，launcher 每个进程有 120 秒上限。

CPU 可手算的首尾元素如下。输出的其余列也由 [reference.h](reference.h) 的通用点积循环检查。

| 源 rank | 第几轮 | 输入首尾 | 返回输出首尾 |
| --- | --- | --- | --- |
| 0 | 1 | 1, 16 | -1, 46 |
| 1 | 1 | 21, 36 | 20, 51 |
| 0 | 2 | 41, 56 | 39, 86 |
| 1 | 2 | 61, 76 | 60, 91 |

#### Shape 与核数

逻辑上每个 rank 每轮只有一个 16 元素的 FP16 token。物理 Matmul 用 `M=N=K=16`，按 FP16 Cube 的 `16×16` 分形选择一块紧凑的对齐尺寸。接收的 token 放到 `A[0, :]`，其余 15 行在初始化时置零，Combine 只传回 `C[0, :]`。因此一张卡每轮跨卡发送 32 B 的 Dispatch 数据和 64 B 的 Combine 数据，另有各自 32 B 的 ready 块。该形状是 demo 的固定配置，仍需 A5 上的 CANN tiler 和实测确认。`MakeTiling()` 会检查 tiler 是否成功并使用一个 AIC。[Cube 基础样例](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/00_introduction/02_matrix/matmul_basic_api)

[main.asc](main.asc) 中 `token_round_trip<<<1, 0, stream>>>` 的 `1` 是一组核。入口用 `__mix__(1, 2)` 明确启动一个 AIC 和两个 AIV。`ASCENDC_CUBE_ONLY` 把 Matmul API 放在 AIC 分支，两个 AIV 仍执行通讯。对应的主线组数由 host `SetBlockDim(aicNum)` 配置。[Ascend C 编译与直调](https://asc.gitcode.com/guide/programming_guide/compilation_and_execution/operator_compilation/ai_core_operator_compilation.html)

### 跟着 rank 0 的 token 走一遍

从 [main.asc](main.asc) 的 `RunRank()` 开始看。每个 rank 分配自己的 GM 收件窗口并导出 IPC key。它将对端进程 PID 加入允许名单，再从对端 key 导入 `peerWindow`。这套文件交换只传 PID、key 和 Host 会合状态。rank 绑卡与两个窗口各自的地址视角见 `RunRank()`。[CANN IPC 导出与跨卡访问](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/API/runtimeapi/aclpythondevg_01_1070.html)

接着读 [kernel.h](kernel.h) 的 `token_round_trip()`。AIV0 和 AIV1 是同一组内的两个子核，它们在 Dispatch 和 Combine 会交换收发角色。

1. **Dispatch 写入。** rank 0 的 AIV1 把本 rank 的 `token` 经过 UB 写进 rank 1 的 `DispatchData`。`CopyRow()` 等 MTE3 搬运结束，`WriteReady()` 再向同一远端窗口的 `DispatchReady` 写当前轮号。
2. **Dispatch 读取。** rank 1 的 AIV0 反复用 MTE2 把自己窗口里的 `DispatchReady` 搬进 UB，等到标记等于轮号后才取 `DispatchData`，搬到本卡的 `expertInput` 第 0 行。用于窗口读写的 `GlobalTensor` 设置了禁用 L2 缓存提示。等待方轮询的是本卡 GM 上由对方写入的状态。
3. **AIV 交给 AIC。** AIV0 搬妥输入、AIV1 发完自己的 Dispatch 后，各报一次本卡的 mode 2 核间标志 `kInputStaged`。AIC 要等两个报告齐全，再用 rank 1 的权重跑 `RunExpert()`。完成 Fixpipe 写回后，AIC 用 `kExpertDone` 唤醒两个 AIV。[核间同步模式 2](https://asc.gitcode.com/api/SIMD-API/basic_api/sync_control/inter_core_sync/CrossCoreSetFlag_ISASI.html)
4. **Combine 回源。** rank 1 的 AIV0 把 `expertOutput` 的第 0 行写入 rank 0 的 `CombineData`，等写完再发布 `CombineReady`。rank 0 的 AIV1 等自己窗口里的 `CombineReady` 等于轮号，再把数据搬入本地 `output`。因此 rank 0 对照的是 `token0 × W1`。
5. **清理后复用。** 两块 ready 都由本卡的消费者清理。AIV0 在 AIC 用完专家输入后清 `DispatchReady`，AIV1 在搬完 Combine 数据后清 `CombineReady`。两张卡的 Host 都要等各自 kernel 结束并检查通过，下一轮才会写同一窗口。两轮结束后，各 rank 先关闭导入映射，双方都完成后再关闭导出并释放本卡窗口。[CANN IPC 关闭顺序](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/API/runtimeapi/aclpythondevg_01_1073.html)

窗口四个区域的字节偏移见 [layout.h](layout.h)。这里有两种 ready。`DispatchReady` 与 `CombineReady` 是跨卡的 GM 轮号，`kInputStaged` 与 `kExpertDone` 只在本卡一组核里传递。即使 rank 1 的 AIV0 晚到，rank 0 的 AIV1 也会先发出自己的 token，rank 0 的 AIV0 则一直等 rank 1 的标记。两边的发送都排在各自收齐依赖之前，先启动的一侧可以等待，不会提前取对方的数据。

### 对照主线 `df2b9f168ffb5635c62b6dc59d22c195ae1372c6`

| 步骤 | 主线代码阅读入口 |
| --- | --- |
| Python 到算子 | `Buffer.fused_deep_moe()` → fused strategy 的 `self.runtime.fused_deep_moe()` → C++ `Buffer::fused_deep_moe()` → `aclnnFusedDeepMoe`。[Python Buffer](https://github.com/lightningsee/sgl-kernel-npu/blob/df2b9f168ffb5635c62b6dc59d22c195ae1372c6/python/deep_ep/deep_ep/buffer.py#L783) · [策略](https://github.com/lightningsee/sgl-kernel-npu/blob/df2b9f168ffb5635c62b6dc59d22c195ae1372c6/python/deep_ep/deep_ep/strategies/fused_strategy.py#L49) · [C++ 入口](https://github.com/lightningsee/sgl-kernel-npu/blob/df2b9f168ffb5635c62b6dc59d22c195ae1372c6/csrc/deepep/deep_ep.cpp#L1101) |
| Host tiling | `fused_deep_moe_a5/fused_deep_moe_tiling.cpp` 配置 MC2 通信，根据平台获取 AIC、AIV 数量，再设 tiling key 和 blockDim。[通信 tiling](https://github.com/lightningsee/sgl-kernel-npu/blob/df2b9f168ffb5635c62b6dc59d22c195ae1372c6/csrc/deepep/ops/op_host/fused_deep_moe_a5/fused_deep_moe_tiling.cpp#L747) · [核数配置](https://github.com/lightningsee/sgl-kernel-npu/blob/df2b9f168ffb5635c62b6dc59d22c195ae1372c6/csrc/deepep/ops/op_host/fused_deep_moe_a5/fused_deep_moe_tiling.cpp#L961) |
| Kernel 入口 | `fused_deep_moe.cpp` 引到 A5 `entry.h`，入口声明 `KERNEL_TYPE_MIX_AIC_1_2`。`fused_deep_moe_a5.h` 串接 `DispatchMxGmm1SwigluQuantFunc` 和 `MxGmm2CastCombineFunc`。[A5 入口](https://github.com/lightningsee/sgl-kernel-npu/blob/df2b9f168ffb5635c62b6dc59d22c195ae1372c6/csrc/deepep/ops/op_kernel/fused_deep_moe_a5/entry.h#L28) · [阶段调用](https://github.com/lightningsee/sgl-kernel-npu/blob/df2b9f168ffb5635c62b6dc59d22c195ae1372c6/csrc/deepep/ops/op_kernel/fused_deep_moe_a5/fused_deep_moe_a5.h#L458) |
| Dispatch 与 AIC 交接 | `dispatch_mx_gmm1_swiglu.h` 中 `DEEP_FUSE` 的奇数 AIV 走 `SendCoreFunc()`，偶数 AIV 走 `RecvCoreFunc()`。AIC 等专家 token 数与输入状态就绪后计算。另可读 raw Dispatch 的 `Process()`，顺序是发送、发布状态、等待和搬入本卡。[分核](https://github.com/lightningsee/sgl-kernel-npu/blob/df2b9f168ffb5635c62b6dc59d22c195ae1372c6/csrc/deepep/ops/op_kernel/fused_deep_moe_a5/fused_deep_moe/gemm/kernel/dispatch_mx_gmm1_swiglu.h#L280) · [AIC 等待](https://github.com/lightningsee/sgl-kernel-npu/blob/df2b9f168ffb5635c62b6dc59d22c195ae1372c6/csrc/deepep/ops/op_kernel/fused_deep_moe_a5/fused_deep_moe/gemm/kernel/dispatch_mx_gmm1_swiglu.h#L557) · [raw Dispatch](https://github.com/lightningsee/sgl-kernel-npu/blob/df2b9f168ffb5635c62b6dc59d22c195ae1372c6/csrc/deepep/ops/op_kernel/fused_deep_moe_a5/fused_deep_moe/raw_distributed/cam_moe_distribute_dispatch.h#L995) |
| Combine 与清理 | `mx_gmm2_cast_combine.h` 的无共享专家 `DEEP_FUSE` 分支中，AIV0 等 AIC tile 写完再处理回传数据，进 `AllToAllSend()` 发布。AIV1 进 `ReducePermute()`，等待后才 `LocalWindowCopy()`。主线的计数、归并、分片会合和 routed workspace 清理由 demo 的单槽状态和两轮 Host 会合代替。[GEMM2 等待](https://github.com/lightningsee/sgl-kernel-npu/blob/df2b9f168ffb5635c62b6dc59d22c195ae1372c6/csrc/deepep/ops/op_kernel/fused_deep_moe_a5/fused_deep_moe/gemm/kernel/mx_gmm2_cast_combine.h#L605) · [AIV 分工及清理](https://github.com/lightningsee/sgl-kernel-npu/blob/df2b9f168ffb5635c62b6dc59d22c195ae1372c6/csrc/deepep/ops/op_kernel/fused_deep_moe_a5/fused_deep_moe/gemm/kernel/mx_gmm2_cast_combine.h#L677) · [raw Combine](https://github.com/lightningsee/sgl-kernel-npu/blob/df2b9f168ffb5635c62b6dc59d22c195ae1372c6/csrc/deepep/ops/op_kernel/fused_deep_moe_a5/fused_deep_moe/raw_distributed/cam_moe_distribute_combine.h#L713) |

### 完整往返样例的验证状态

| 层级 | 结果 |
| --- | --- |
| 本地检查 | Windows 上通过 Bash 语法检查、launcher 双进程模拟和失败退出检查。用 MSVC 编译并运行 CPU 参考，64 项与独立公式一致。两轮同步状态模型遍历了 226 个状态，未发现提前读或循环等待。模型以写入先于 ready 可见、mode 2 按文档工作为前提。 |
| CANN 编译 | 待验证。当前工作区没有 CANN/BiSheng。 |
| A5 双卡实测 | 待上板。需确认 IPC GM 映射下的远端写入可见性、两次核间交接、固定 Matmul shape 的可用性，以及两轮的逐项比较与状态清理。 |

</details>
