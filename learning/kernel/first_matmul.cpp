// 参考API库 https://asc.gitcode.com/api/SIMD-API/SIMD-API.html
// 三
#include "kernel_operator.h"
#include "acl/acl.h"

#define ASCENDC_CUBE_ONLY
#include "lib/matmul_intf.h"

using namespace AscendC;



__global__ __cube__ void first_matmul(GM_ADDR input, GM_ADDR weight, GM_ADDR output, GM_ADDR tilingGm, GM_ADDR workspace)
{
    AscendC::tiling::TCubeTiling tiling{};// 这个tiling是一个结构体，里面包含了矩阵乘法的各种参数和配置
    auto* dst = reinterpret_cast<uint32_t*>(&tiling);// 把 tiling 的地址按每 4 字节一组来访问」，原来的结构体字段类型保持原样
    auto* src = reinterpret_cast<__gm__ const uint32_t*>(tilingGm);

    static_assert(sizeof(tiling) % sizeof(uint32_t) == 0);// 确保tiling的大小是32位整数的倍数，用4字节搬运完tilingGm
    for (uint32_t i = 0; i < sizeof(tiling) / sizeof(uint32_t); ++i) {
        dst[i] = src[i];
    }
    AscendC::GlobalTensor<half> a; //假设矩阵 运算是 16,16 x 16,16
    a.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(input), 16 * 16);
    AscendC::GlobalTensor<half> b;
    b.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight), 16 * 16);

    AscendC::GlobalTensor<float> c;
    c.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), 16 * 16);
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
}

void LaunchFirstMatmul(void* input, void* weight, void* output,
                       void* tilingGm, void* workspace, aclrtStream stream)
{
    first_matmul<<<1, 0, stream>>>(static_cast<uint8_t*>(input),
                                  static_cast<uint8_t*>(weight),
                                  static_cast<uint8_t*>(output),
                                  static_cast<uint8_t*>(tilingGm),
                                  static_cast<uint8_t*>(workspace));
}
