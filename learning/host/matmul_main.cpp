// 单卡专家计算练习。Host 准备矩阵、tiling 和 workspace，启动 AIC 后校验输出。
#include "check_acl.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include <array>
#include <cstdio>
#include "../../reference.h"
#include <stdexcept>


void LaunchFirstMatmul(void* input, void* weight, void* output,
                       void* tilingGm, void* workspace, aclrtStream stream);

// 用当前设备信息为固定的 16×16×16 矩阵乘生成单 AIC 配置。
AscendC::tiling::TCubeTiling MakeTiling(platform_ascendc::PlatformAscendC& platform)
{
    namespace mt = matmul_tiling;
    mt::MultiCoreMatmulTiling api(platform);// 将设备信息传给tiling配置对象进行构造

    api.SetDim(1);//  设置参与计算的核为 1
    api.SetAType(mt::TPosition::GM, mt::CubeFormat::ND, mt::DataType::DT_FLOAT16, false);
    api.SetBType(mt::TPosition::GM, mt::CubeFormat::ND, mt::DataType::DT_FLOAT16, false);
    api.SetCType(mt::TPosition::GM, mt::CubeFormat::ND, mt::DataType::DT_FLOAT);
    api.SetOrgShape(16, 16, 16); // M,N,K [M,K] x [K,N] = [M,N] 16x16 x 16x16 = 16x16
    api.SetShape(16, 16, 16);
    api.EnableBias(false);  // 只算A*B，不加偏置
    api.SetBufferSpace(-1, -1, -1); // 按设备的 L1 L0C UB 容量做tiling L1 LOC UB 介绍参考网址：

    AscendC::tiling::TCubeTiling tiling{};
    if (api.GetTiling(tiling) == -1 || tiling.usedCoreNum != 1) { // 根据前面设置的 shape、类型、可用空间等生成配置，写进 tiling。返回 -1 表示生成失败。
        throw std::runtime_error("Could not generate tiling for one AIC");
    }
    return tiling;
}

int main()
{
    int status = 0;
    bool aclInitialized = false;
    bool deviceSelected = false;
    void* workspace = nullptr;
    void* tilingGm = nullptr;
    void* inputGm = nullptr;
    void* outputGm = nullptr;
    void* weightGm = nullptr;
    aclrtStream stream = nullptr;

    try {
        CheckAcl(aclInit(nullptr), "aclInit");
        aclInitialized = true;
        CheckAcl(aclrtSetDevice(0), "aclrtSetDevice");
        deviceSelected = true;

        auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
        if (platform == nullptr) {
            throw std::runtime_error("Could not get the Ascend device platform");
        }

        // Matmul API 的临时工作区大小由设备平台给出。
        const auto workspaceBytes = platform->GetLibApiWorkSpaceSize();
        CheckAcl(aclrtMalloc(&workspace, workspaceBytes, ACL_MEM_MALLOC_HUGE_FIRST),
                 "allocate Matmul workspace");

        // A 的第 0 行是 token，其余行保持为 0。B 模拟 rank 1 的专家权重。
        std::array<aclFloat16, 16 * 16> hostA{};
        std::array<aclFloat16, 16 * 16> hostB{};
        for (int k = 0; k < 16; ++k) {
            hostA[k] = aclFloatToFloat16(static_cast<float>(k + 1));
        }
        for (int k = 0; k < 16; ++k) {
            for (int n = 0; n < 16; ++n) {
                const int weight = demo::WeightValue(1, k, n);
                hostB[k * 16 + n] = aclFloatToFloat16(static_cast<float>(weight));
            }
        }

        const auto inputBytes = hostA.size() * sizeof(aclFloat16);
        CheckAcl(aclrtMalloc(&inputGm, inputBytes, ACL_MEM_MALLOC_HUGE_FIRST), "allocate input A");
        CheckAcl(aclrtMemcpy(inputGm, inputBytes, hostA.data(), inputBytes, ACL_MEMCPY_HOST_TO_DEVICE),
                 "upload input A");

        const auto weightBytes = hostB.size() * sizeof(aclFloat16);
        CheckAcl(aclrtMalloc(&weightGm, weightBytes, ACL_MEM_MALLOC_HUGE_FIRST), "allocate weight B");
        CheckAcl(aclrtMemcpy(weightGm, weightBytes, hostB.data(), weightBytes, ACL_MEMCPY_HOST_TO_DEVICE),
                 "upload weight B");

        constexpr auto outputBytes = 16 * 16 * sizeof(float);
        CheckAcl(aclrtMalloc(&outputGm, outputBytes, ACL_MEM_MALLOC_HUGE_FIRST), "allocate output C");

        const auto hostTiling = MakeTiling(*platform);
        const auto tilingBytes = sizeof(hostTiling);
        CheckAcl(aclrtMalloc(&tilingGm, tilingBytes, ACL_MEM_MALLOC_HUGE_FIRST), "allocate tiling");
        CheckAcl(aclrtMemcpy(tilingGm, tilingBytes, &hostTiling, tilingBytes, ACL_MEMCPY_HOST_TO_DEVICE),
                 "upload tiling");

        CheckAcl(aclrtCreateStream(&stream), "create Matmul stream");
        LaunchFirstMatmul(inputGm, weightGm, outputGm, tilingGm, workspace, stream);
        CheckAcl(aclrtSynchronizeStream(stream), "synchronize Matmul stream");

        // 第 0 行对应唯一的 token，只拷回这一行和 CPU 参考结果比较。
        std::array<float, 16> hostC{};
        const auto tokenBytes = hostC.size() * sizeof(float);
        CheckAcl(aclrtMemcpy(hostC.data(), tokenBytes, outputGm, tokenBytes,
                            ACL_MEMCPY_DEVICE_TO_HOST),
                "download token result");

        const auto expected = demo::Reference(0, 1);
        for (int n = 0; n < 16; ++n) {
            if (hostC[n] != expected[n]) {
                std::fprintf(stderr, "C[0][%d]: expected %g, got %g\n",
                            n, expected[n], hostC[n]);
                throw std::runtime_error("Matmul result mismatch");
            }
        }
        std::puts("Matmul: all 16 token values match");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        status = 1;
    }

    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    for (void* address : std::array<void*, 5>{tilingGm, outputGm, weightGm, inputGm, workspace}) {
        if (address != nullptr) {
            aclrtFree(address);
        }
    }
    if (deviceSelected) {
        aclrtResetDevice(0);
    }
    if (aclInitialized) {
        aclFinalize();
    }
    return status;
}
