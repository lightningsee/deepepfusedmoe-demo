#include "kernel_operator.h"
#include "../../layout.h"
#include "acl/acl.h"

using namespace AscendC;


__global__ __mix__(1,2) void first_1c2v(){

    // AIC 做matmul
    if ASCEND_IS_AIC {

    }
    if ASCEND_IS_AIV {
        bool isAIV0 = GetSubBlockIdx() == 0; // GetSubBlockIdx在使用__mix__(1, 2)作为函数执行空间限定符的场景下，可以用于区分同一个核上的两个不同Vector Core，取值分别为0和1。

        if(isAIV0){

        }
        else{

        }
    }
}