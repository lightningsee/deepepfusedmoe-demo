#include "kernel_operator.h"
#include "../../layout.h"
#include "acl/acl.h"

using namespace AscendC;

__global__ __vector__ void dispatch_send(GM_ADDR token, GM_ADDR peerWindow){
    GlobalTensor<half> tokenGM;
    tokenGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(token),demo::kWidth);
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, demo::kWidth * sizeof(half));
    auto tokenUB = scratch.Get<half>();

    DataCopy(tokenUB, tokenGM, demo::kWidth);
    SetFlag<HardEvent::MTE2_MTE3>(0);
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    GlobalTensor<half> peerWindowGM;
    peerWindowGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(peerWindow+demo::kDispatchData),demo::kWidth);
    DataCopy(peerWindowGM, tokenUB, demo::kWidth);
    // Scalar 等 MTE3 完成，然后再发指令由 Vector 执行 Duplicate
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);//
    auto readyUB = scratch.Get<int32_t>();
    Duplicate(readyUB,int32_t(1),demo::kFlagWords);
    GlobalTensor<int32_t> readyWindowGM;
    readyWindowGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(peerWindow+demo::kDispatchReady),demo::kFlagWords);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    //写法错误 DataCopy(peerWindowGM+demo::kDispatchData+demo::kDispatchReady, readyUB, demo::kFlagWords); 此处用的int32_t，且有字节偏移 应该重新绑定
    DataCopy(readyWindowGM, readyUB, demo::kFlagWords);
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);//
};

void LaunchDispatchSend(void* token, void* peerWindow, aclrtStream stream){
    dispatch_send<<<1,0,stream>>>(static_cast<uint8_t*>(token), static_cast<uint8_t*>(peerWindow));
}
