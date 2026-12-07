// 本代码中注释只是起引导阅读作用 具体功能细节请参阅：https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/API/ascendcopapi/docs/zh/api/api_list.md 以及 
//https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/zh/guide/programming_guide/programming_model/ai_core_simd_programming/cpp_tensor_programming/cpp_tensor_programming_overview.md
#include "kernel_operator.h"
#include "acl/acl.h"


using namespace AscendC;

// __global__ 表示这个函数是一个 kernel 入口， host 可以通过<<<...>>> 去启动它，__vector__表示这函数体在AIV（vector）上执行。
//这个函数是干嘛的来着
__global__ __vector__ void first_kernel(GM_ADDR output)
{
     // 在这里声明 TPipe，再申请 UB 缓冲区。
     TPipe pipe;//  TPipe用于统一管理Device端内存等资源，一个核函数（Kernel）必须且只能初始化一个TPipe对象，其主要功能包括：内存资源管理与同步事件管理
     TBuf<AscendC::TPosition::VECCALC> buffer; // VECCALC: Vector Calculation 计算时的临时工作区 此处只有一块Tbuf，AIV直接在这里生成数据 因此用它
     pipe.InitBuffer(buffer,8*sizeof(int32_t)); // 为buffer进行内存初始化操作，大小为 32 字节
     LocalTensor<int32_t> tensor = buffer.Get<int32_t>(); //取出buffer里的全部数据，作为一个tensor对象。
     Duplicate(tensor,int32_t{7},8);
     GlobalTensor<int32_t> outputGM; 
     outputGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *> (output),8);
     event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
     SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3); //> SETFLAG 简单理解为等前面的vector运算完成后再立flag 由于前面是V 后面是MTE3干活 所以是V_MTE3 关于MTE3 MTE2的作用可以见graph.md(待后续补充)
     WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3); //> WAITFLAG 简单理解为当setflag 立了flag后再进行后面的操作 
     DataCopy(outputGM,tensor,8); //> DataCopy 将tensor数据拷贝到outputGM中 
}

void LaunchFirstKernel(void* output, aclrtStream stream)
{
     first_kernel<<<1, 0, stream>>>(static_cast<uint8_t*>(output));
}