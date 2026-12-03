#pragma once

#include "layout.h"

#include "kernel_operator.h"
#define ASCENDC_CUBE_ONLY
#include "lib/matmul_intf.h"

namespace demo {
using namespace AscendC;

constexpr uint16_t kInputStaged = 8;
constexpr uint16_t kExpertDone = 9;

template <HardEvent event>
__aicore__ inline void SyncPipe()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

template <typename T>
__aicore__ inline GlobalTensor<T> UncachedTensor(GM_ADDR address, uint32_t count)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address), count);
    tensor.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    return tensor;
}

// Only AIV calls these helpers. Each subblock has its own UB scratch space.
class WindowIo {
public:
    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(scratch_, kWidth * sizeof(float));
    }

    template <typename T>
    __aicore__ inline void CopyRow(GM_ADDR dst, GM_ADDR src)
    {
        auto row = scratch_.Get<T>();
        DataCopy(row, UncachedTensor<T>(src, kWidth), kWidth);
        SyncPipe<HardEvent::MTE2_MTE3>();
        DataCopy(UncachedTensor<T>(dst, kWidth), row, kWidth);
        SyncPipe<HardEvent::MTE3_S>();  // Finish the GM write before publishing or reusing UB.
    }

    __aicore__ inline void WriteReady(GM_ADDR address, int32_t value)
    {
        auto flag = scratch_.Get<int32_t>();
        Duplicate(flag, value, kFlagWords);
        SyncPipe<HardEvent::V_MTE3>();
        DataCopy(UncachedTensor<int32_t>(address, kFlagWords), flag, kFlagWords);
        SyncPipe<HardEvent::MTE3_S>();
    }

    __aicore__ inline void WaitReady(GM_ADDR address, int32_t round)
    {
        auto flag = scratch_.Get<int32_t>();
        auto remoteWrittenFlag = UncachedTensor<int32_t>(address, kFlagWords);
        while (true) {
            DataCopy(flag, remoteWrittenFlag, kFlagWords);
            SyncPipe<HardEvent::MTE2_S>();
            if (flag.GetValue(0) == round) {
                return;
            }
            SyncPipe<HardEvent::S_MTE2>();
        }
    }

private:
    TBuf<TPosition::VECCALC> scratch_;
};

__aicore__ inline void RunExpert(GM_ADDR expertInput, GM_ADDR weight, GM_ADDR expertOutput,
                                 GM_ADDR workspace, GM_ADDR tilingGm)
{
    AscendC::tiling::TCubeTiling tiling;
    auto* words = reinterpret_cast<uint32_t*>(&tiling);
    auto* gmWords = reinterpret_cast<__gm__ uint32_t*>(tilingGm);
    static_assert(sizeof(tiling) % sizeof(uint32_t) == 0);
    for (uint32_t i = 0; i < sizeof(tiling) / sizeof(uint32_t); ++i) {
        words[i] = gmWords[i];
    }

    using HalfNd = MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using FloatNd = MatmulType<TPosition::GM, CubeFormat::ND, float>;
    TPipe pipe;
    Matmul<HalfNd, HalfNd, FloatNd> matmul;
    AscendC::SetSysWorkspace(workspace);
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), matmul, &tiling);

    matmul.SetTensorA(UncachedTensor<half>(expertInput, kHalfMatrixElements));
    matmul.SetTensorB(UncachedTensor<half>(weight, kWidth * kWidth));
    auto result = UncachedTensor<float>(expertOutput, kResultElements);
    matmul.IterateAll(result);
    matmul.End();
}
}  // namespace demo

__global__ __mix__(1, 2) void token_round_trip(
    GM_ADDR localWindow, GM_ADDR peerWindow, GM_ADDR token, GM_ADDR weight,
    GM_ADDR expertInput, GM_ADDR expertOutput, GM_ADDR output, int32_t round,
    GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    using namespace demo;

    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<2>(kInputStaged);
        RunExpert(expertInput, weight, expertOutput, workspace, tiling);
        CrossCoreSetFlag<2, PIPE_FIX>(kExpertDone);
    }

    if ASCEND_IS_AIV {
        TPipe pipe;
        WindowIo io;
        io.Init(pipe);
        const bool isAiv0 = GetSubBlockIdx() == 0;

        if (isAiv0) {
            // Dispatch RX. Poll my own window, then stage row 0 for my AIC.
            io.WaitReady(localWindow + kDispatchReady, round);
            io.CopyRow<half>(expertInput, localWindow + kDispatchData);
        } else {
            // Dispatch TX. The other rank owns peerWindow.
            io.CopyRow<half>(peerWindow + kDispatchData, token);
            io.WriteReady(peerWindow + kDispatchReady, round);
        }

        // Mode 2: the AIC waits for both AIVs. Both AIVs wait for its Fixpipe.
        CrossCoreSetFlag<2, PIPE_MTE3>(kInputStaged);
        CrossCoreWaitFlag<2>(kExpertDone);

        if (isAiv0) {
            // Combine TX. The only token I computed came from the other rank.
            io.CopyRow<float>(peerWindow + kCombineData, expertOutput);
            io.WriteReady(peerWindow + kCombineReady, round);
            io.WriteReady(localWindow + kDispatchReady, 0);
        } else {
            // Combine RX. This result belongs to my original token.
            io.WaitReady(localWindow + kCombineReady, round);
            io.CopyRow<float>(output, localWindow + kCombineData);
            io.WriteReady(localWindow + kCombineReady, 0);
        }
    }
}
