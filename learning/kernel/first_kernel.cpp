// 本代码中注释只是起引导阅读作用 具体功能细节请参阅：https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/API/ascendcopapi/docs/zh/api/api_list.md 以及 
//https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/zh/guide/programming_guide/programming_model/ai_core_simd_programming/cpp_tensor_programming/cpp_tensor_programming_overview.md
#include "kernel_operator.h"
#include "acl/acl.h"


using namespace AscendC;

// 最小 AIV kernel。在 UB 生成 8 个值为 7 的 int32_t，再搬到 Host 提供的输出 GM。
// __global__ 声明 kernel 入口，__vector__ 指定该入口在 AIV 上执行。
__global__ __vector__ void first_kernel(GM_ADDR output)
{
     // 在这里声明 TPipe，再申请 UB 缓冲区。
     TPipe pipe;//  TPipe用于统一管理Device端内存等资源，一个核函数（Kernel）必须且只能初始化一个TPipe对象，其主要功能包括：内存资源管理与同步事件管理
     TBuf<AscendC::TPosition::VECCALC> buffer; // VECCALC: Vector Calculation 计算时的临时工作区 此处只有一块Tbuf，AIV直接在这里生成数据 因此用它
     pipe.InitBuffer(buffer,8*sizeof(int32_t)); // 为buffer进行内存初始化操作，大小为 32 字节
     LocalTensor<int32_t> tensor = buffer.Get<int32_t>(); // 用 int32_t Tensor 视图访问这块 UB。
     Duplicate(tensor,int32_t{7},8);
     GlobalTensor<int32_t> outputGM; 
     outputGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *> (output),8);
     event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
     // Vector 填完 UB 后，MTE3 才能读取 UB 并写出到 GM。
     SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
     WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
     DataCopy(outputGM,tensor,8); //> DataCopy 将tensor数据拷贝到outputGM中 
}

// Host 启动入口，将最小 AIV kernel 提交到指定 stream。
void LaunchFirstKernel(void* output, aclrtStream stream)
{
     first_kernel<<<1, 0, stream>>>(static_cast<uint8_t*>(output));
}