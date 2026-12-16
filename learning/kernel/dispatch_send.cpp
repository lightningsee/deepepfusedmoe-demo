#include "kernel_operator.h"
#include "../../layout.h"
#include "acl/acl.h"

using namespace AscendC;

// rank 0 的 AIV 将本卡 token 经 UB 写入 rank 1 的窗口，再发布 ready。
// peerWindow 指向 Host 导入的对端 GM，token 指向本卡 GM。
__global__ __vector__ void dispatch_send(GM_ADDR token, GM_ADDR peerWindow){
    GlobalTensor<half> tokenGM;
    tokenGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(token),demo::kWidth);
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, demo::kWidth * sizeof(half));
    auto tokenUB = scratch.Get<half>();

    // MTE2 先把 GM 数据读进 UB，MTE3 等数据到齐后再从 UB 搬出。
    DataCopy(tokenUB, tokenGM, demo::kWidth);
    SetFlag<HardEvent::MTE2_MTE3>(0);
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    GlobalTensor<half> peerWindowGM;
    peerWindowGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(peerWindow+demo::kDispatchData),demo::kWidth);
    DataCopy(peerWindowGM, tokenUB, demo::kWidth);
    // 等 token 写入结束后再复用 scratch，避免 Duplicate 覆盖 MTE3 正在读的 UB。
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
    auto readyUB = scratch.Get<int32_t>();
    Duplicate(readyUB,int32_t(1),demo::kFlagWords);
    GlobalTensor<int32_t> readyWindowGM;
    readyWindowGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(peerWindow+demo::kDispatchReady),demo::kFlagWords);
    // Vector 填好 ready 块后，MTE3 才把它写到对端的 ready 区域。
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(readyWindowGM, readyUB, demo::kFlagWords);
    // ready 写出完成后，发送 kernel 才结束。
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
};

// Host 启动入口，将一个发送 AIV 的任务提交到调用者指定的 stream。
void LaunchDispatchSend(void* token, void* peerWindow, aclrtStream stream){
    dispatch_send<<<1,0,stream>>>(static_cast<uint8_t*>(token), static_cast<uint8_t*>(peerWindow));
}
