#include "kernel_operator.h"
#include "../../layout.h"
#include "acl/acl.h"

using namespace AscendC;

// rank 1 的 AIV 轮询本卡窗口的 ready，再把 token 搬到本卡的输出 GM。
__global__ __vector__ void dispatch_recv(GM_ADDR localwindow, GM_ADDR output){
    GlobalTensor<int32_t> readyGM;
    readyGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(localwindow + demo::kDispatchReady), demo::kFlagWords);
    TPipe pipe;
    TBuf<TPosition::VECCALC> recvbuf;
    pipe.InitBuffer(recvbuf, demo::kFlagWords * sizeof(int32_t));
    auto readyUB = recvbuf.Get<int32_t>();
    while(1){
        DataCopy(readyUB,readyGM,demo::kFlagWords);
        // 等 MTE2 搬完 ready 块，Scalar 再读取第一个 int32_t。
        SetFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::MTE2_S>(0);
        // DataCopy 一次搬 8 个 int32_t（32 字节），协议只用第 0 个值表示 ready。
        // 发送端先搬完 token，再把整个 ready 块填成 1 并写到这里。
        // 因此第 0 个值为 1 就可以退出轮询，接着读取 token。
        if(readyUB.GetValue(0) == 1){
            break;
        }
        // Scalar 检查完这一轮，MTE2 才能在下一轮覆盖同一块 UB。
        SetFlag<HardEvent::S_MTE2>(0);
        WaitFlag<HardEvent::S_MTE2>(0);
    }
    // ready 为 1 后，切到 token 区域，并把原来的 UB 缓冲区复用为 FP16 视图。
    GlobalTensor<half> tokenGM;
    tokenGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(localwindow + demo::kDispatchData), demo::kWidth);
    auto tokenUB = recvbuf.Get<half>();
    DataCopy(tokenUB,tokenGM,demo::kWidth);
    // token 全部进入 UB 后，MTE3 才能开始写本卡输出。
    SetFlag<HardEvent::MTE2_MTE3>(0);
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    GlobalTensor<half> outputGM;
    outputGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output), demo::kWidth);
    DataCopy(outputGM,tokenUB,demo::kWidth);
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

// Host 启动入口，将一个接收 AIV 的任务提交到调用者指定的 stream。
void LaunchDispatchRecv(void* localwindow, void* output, aclrtStream stream){
    dispatch_recv<<<1,0,stream>>>(static_cast<uint8_t*>(localwindow), static_cast<uint8_t*>(output));
}
