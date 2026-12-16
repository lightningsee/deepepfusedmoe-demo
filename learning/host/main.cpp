#include <acl/acl.h>
#include <cstdio>

using namespace std;
void LaunchFirstKernel(void *output, aclrtStream stream);

// 单卡 AIV 练习。Host 分配输出 GM、提交 kernel，等待后拷回并检查 8 个值。
int main(){
    constexpr int32_t kOutputSize = 8;
    constexpr int32_t ByteSize = kOutputSize * sizeof(int32_t);
    aclInit(nullptr);
    aclrtSetDevice(0);
    void *output = nullptr;//
    aclrtMalloc(&output, ByteSize, ACL_MEM_MALLOC_HUGE_FIRST);// > ACL_MEM_MALLOC_HUGE_FIRST  申请超过1MB 使用2 MB 大页，申请小于1MB 使用普通页
    aclrtStream stream = nullptr;
    aclError ret = aclrtCreateStream(&stream); // > // 创建成功时返回 ACL_SUCCESS，并把新建的句柄写入 stream，失败返回错误码 
    LaunchFirstKernel(output, stream);
    // Host 等这个 stream 中已提交的工作完成，再从设备拷回结果。
    ret = aclrtSynchronizeStream(stream);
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