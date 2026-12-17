
#define ASCENDC_CUBE_ONLY

#include "kernel_operator.h"
#include "../../layout.h"
#include "acl/acl.h"
#include "lib/matmul_intf.h"

using namespace AscendC;


constexpr uint16_t kInputStaged = 8;
constexpr uint16_t kExpertDone = 9;


__global__ __mix__(1,2) void first_1c2v(GM_ADDR localWindow, GM_ADDR expertInput,GM_ADDR token,GM_ADDR peerWindow,GM_ADDR weight,GM_ADDR expertOutput,GM_ADDR tilingGm,GM_ADDR workspace,GM_ADDR output){

    // AIC 做matmul
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<2>(kInputStaged);//模式2：AI Core内部，Cube核（AIC）与Vector核（AIV）之间的同步控制。

        AscendC::tiling::TCubeTiling tiling{};
        auto* dst = reinterpret_cast<uint32_t*>(&tiling);
        auto* src = reinterpret_cast<__gm__ const uint32_t*>(tilingGm);

        static_assert(sizeof(tiling) % sizeof(uint32_t) == 0);// 确保tiling的大小是32位整数的倍数，用4字节搬运完tilingGm
        for (uint32_t i = 0; i < sizeof(tiling) / sizeof(uint32_t); ++i) {
            dst[i] = src[i];
        }
        AscendC::GlobalTensor<half> a; //假设矩阵 运算是 16,16 x 16,16
        a.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(expertInput), 16 * 16);
        AscendC::GlobalTensor<half> b;
        b.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight), 16 * 16);

        AscendC::GlobalTensor<float> c;
        c.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(expertOutput), 16 * 16);
        // 准备运算矩阵格式 ND
        using HalfNd = MatmulType<TPosition::GM, CubeFormat::ND, half>;
        using FloatNd = MatmulType<TPosition::GM, CubeFormat::ND, float>;

        TPipe pipe;
        Matmul<HalfNd, HalfNd, FloatNd> mm; // A B 矩阵是 half类型，C矩阵是float类型

        SetSysWorkspace(workspace); // 。Matmul核函数（Kernel）侧接口等高阶API需要系统workspace，
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling); // 用 TPipe、系统 workspace 和 tiling 初始化 mm
        // 设置矩阵A B C 执行矩阵乘
        mm.SetTensorA(a);
        mm.SetTensorB(b);
        mm.IterateAll(c);
        mm.End(); // 结束矩阵乘的操作
        CrossCoreSetFlag<2, PIPE_FIX>(kExpertDone);// AIC侧做完Matmul计算后通知AIV进行后处理
    }
    if ASCEND_IS_AIV {
        bool isAIV0 = GetSubBlockIdx() == 0; // GetSubBlockIdx在使用__mix__(1, 2)作为函数执行空间限定符的场景下，可以用于区分同一个核上的两个不同Vector Core，取值分别为0和1。
        TPipe pipe;

        if(isAIV0){
            GlobalTensor<int32_t> readyGM;
            readyGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(localWindow + demo::kDispatchReady), demo::kFlagWords);
            TBuf<TPosition::VECCALC> recvbuf;
            pipe.InitBuffer(recvbuf, demo::kFlagWords * sizeof(int32_t));//分配32字节的空间
            auto readyUB = recvbuf.Get<int32_t>();//把这块ub当中int32类型的localtensor来访问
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
            tokenGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(localWindow + demo::kDispatchData), demo::kWidth);
            auto tokenUB = recvbuf.Get<half>();
            DataCopy(tokenUB,tokenGM,demo::kWidth);
            // token 全部进入 UB 后，MTE3 才能开始写本卡输出。
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
            GlobalTensor<half> expertInputGM;
            expertInputGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(expertInput), demo::kWidth);
            DataCopy(expertInputGM,tokenUB,demo::kWidth);
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
        }

        else{

            GlobalTensor<half> tokenGM;
            tokenGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(token),demo::kWidth);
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



        }
        CrossCoreSetFlag<2, PIPE_MTE3>(kInputStaged);
        CrossCoreWaitFlag<2>(kExpertDone);
        if (isAIV0){
            GlobalTensor<float> expertOutputGM;
            expertOutputGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(expertOutput),demo::kWidth);
            TBuf<TPosition::VECCALC> combineBuf;
            pipe.InitBuffer(combineBuf,demo::kWidth*sizeof(float));
            auto expertOutputUB = combineBuf.Get<float>();

            DataCopy(expertOutputUB,expertOutputGM,demo::kWidth);

            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);

            GlobalTensor<float> peerWindowGM;
            peerWindowGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(peerWindow+demo::kCombineData),demo::kWidth);
            DataCopy(peerWindowGM, expertOutputUB, demo::kWidth);

            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);

            auto outputReadyUB = combineBuf.Get<int32_t>();
            Duplicate(outputReadyUB,int32_t(1),demo::kFlagWords);
            GlobalTensor<int32_t> outputReadyWindowGM;
            outputReadyWindowGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(peerWindow+demo::kCombineReady),demo::kFlagWords);

            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(outputReadyWindowGM, outputReadyUB, demo::kFlagWords);
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);

        }
        else{
            GlobalTensor<int32_t> outputReadyWindowGM;
            outputReadyWindowGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(localWindow + demo::kCombineReady), demo::kFlagWords);
            TBuf<TPosition::VECCALC> combineBuf;
            pipe.InitBuffer(combineBuf, demo::kWidth * sizeof(float));
            auto outputReadyUB = combineBuf.Get<int32_t>();
            while(1){
                DataCopy(outputReadyUB, outputReadyWindowGM, demo::kFlagWords);
                // 等 MTE2 搬完 ready 块，Scalar 再检查第一个值。
                SetFlag<HardEvent::MTE2_S>(0);
                WaitFlag<HardEvent::MTE2_S>(0);
                if(outputReadyUB.GetValue(0) == 1){
                    break;
                }
                // Scalar 检查完后，才允许下一轮搬运覆盖同一块 UB。
                SetFlag<HardEvent::S_MTE2>(0);
                WaitFlag<HardEvent::S_MTE2>(0);
            }

            // 对端已将结果写回本卡窗口，复用 UB 搬运源 token 的 16 个 FP32 结果。
            GlobalTensor<float> combineDataGM;
            combineDataGM.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(localWindow + demo::kCombineData), demo::kWidth);
            auto resultUB = combineBuf.Get<float>();
            DataCopy(resultUB, combineDataGM, demo::kWidth);
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);

            GlobalTensor<float> outputGM;
            outputGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), demo::kWidth);
            DataCopy(outputGM, resultUB, demo::kWidth);
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
        }
    }
}
