#include "acl/acl.h"
#include <cstdio>

using namespace std;
void LaunchFirstKernel(void *output, aclrtStream stream);

int main(){
      // 1. 用 aclInit 初始化 ACL。
    // 2. 用 aclrtSetDevice 选设备 0。
    // 3. 用 aclrtMalloc 给 output 申请 8 个 int32_t 的设备内存。
    constexpr int32_t kOutputSize = 8;
    constexpr int32_t ByteSize = kOutputSize * sizeof(int32_t);
    aclInit(nullptr);
    aclrtSetDevice(0);
    void *output = nullptr;//
    aclrtMalloc(&output, ByteSize, ACL_MEM_MALLOC_HUGE_FIRST);// > ACL_MEM_MALLOC_HUGE_FIRST  申请超过1MB 使用2 MB 大页，申请小于1MB 使用普通页
    aclrtStream stream = nullptr;
    aclError ret = aclrtCreateStream(&stream); // > // 创建成功时返回 ACL_SUCCESS，并把新建的句柄写入 stream，失败返回错误码 
    LaunchFirstKernel(output, stream);
    ret = aclrtSynchronizeStream(stream); //> 同步stream，确保kernel执行完成。HOST侧调用这个函数，函数中通过<<<>>>将任务提交给NPU里的AIV进行处理，该函数会让CPU当前线程阻塞，直到AIV处理完成后才会返回。否则CPU线程会继续往下执行。
    int flag = 0;
    if(ret != ACL_SUCCESS){
        printf("Error: aclrtSynchronizeStream failed with error code %d\n", ret);
        flag = -1;
    }else{
        int32_t hostOutput[kOutputSize] = {};
        ret = aclrtMemcpy(hostOutput, ByteSize, output, ByteSize,ACL_MEMCPY_DEVICE_TO_HOST); //> ACL_MEMCPY_DEVICE_TO_HOST 设备内存拷贝到主机内存
        if(ret != ACL_SUCCESS){
        printf("Error: aclrtMemcpy failed with error code %d\n", ret);
        flag = -1;
        }
        else{
            for(int i=0;i<kOutputSize;i++){
            if(hostOutput[i]!=7){
                printf("Error: hostOutput[%d] = %d, expected 7\n", i, hostOutput[i]);
                flag = 1;
                break;
            }
        }
        if(flag==0){
            printf("Success: All values are 7\n");
        }
        else{
            printf("Failure: Some values are not 7\n");
        }
        }
    }
    aclrtDestroyStream(stream);//按照栈的顺序释放资源，先释放stream，再释放output，然后是设备，最后释放ACL
    aclrtFree(output);
    aclrtResetDevice(0);
    aclFinalize();
    return flag;
}