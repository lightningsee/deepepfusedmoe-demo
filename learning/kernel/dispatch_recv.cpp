#include "kernel_operator.h"
#include "../../layout.h"
#include "acl/acl.h"

using namespace AscendC;

__global__ __vector__ void dispatch_recv(GM_ADDR localwindow, GM_ADDR output){
    GlobalTensor<int32_t> readyGM;
    readyGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(localwindow + demo::kDispatchReady), demo::kFlagWords);
    TPipe pipe;
    TBuf<TPosition::VECCALC> recvbuf;
    pipe.InitBuffer(recvbuf, demo::kFlagWords * sizeof(int32_t));
    auto readyUB = recvbuf.Get<int32_t>();
    while(1){
        DataCopy(readyUB,readyGM,demo::kFlagWords);
        SetFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::MTE2_S>(0);
        if(readyUB.GetValue(0) == 1){
            break;
        }
        SetFlag<HardEvent::S_MTE2>(0);
        WaitFlag<HardEvent::S_MTE2>(0);
    }
    GlobalTensor<half> tokenGM;
    tokenGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(localwindow + demo::kDispatchData), demo::kWidth);
    auto tokenUB = recvbuf.Get<half>();
    DataCopy(tokenUB,tokenGM,demo::kWidth);
    SetFlag<HardEvent::MTE2_MTE3>(0);
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    GlobalTensor<half> outputGM;
    outputGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output), demo::kWidth);
    DataCopy(outputGM,tokenUB,demo::kWidth);
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

void LaunchDispatchRecv(void* localwindow, void* output, aclrtStream stream){
    dispatch_recv<<<1,0,stream>>>(static_cast<uint8_t*>(localwindow), static_cast<uint8_t*>(output));
}
