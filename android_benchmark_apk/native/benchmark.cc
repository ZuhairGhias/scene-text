#include <jni.h>
#include <chrono>
#include <memory>
#include <vector>
#include "iree/runtime/api.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/numa.h"
#include "iree/modules/hal/types.h"
#include "iree/hal/drivers/local_task/task_device.h"
#include "iree/hal/local/loaders/embedded_elf_loader.h"
#include "iree/task/api.h"

struct Engine {
  iree_runtime_instance_t* instance=nullptr;
  iree_hal_device_t* device=nullptr;
  iree_runtime_session_t* session=nullptr;
  iree_runtime_call_t call={};
  bool initialized=false;
  ~Engine(){if(initialized)iree_runtime_call_deinitialize(&call);iree_runtime_session_release(session);iree_hal_device_release(device);iree_runtime_instance_release(instance);}
};
static bool ok(JNIEnv* env,iree_status_t s){
  if(iree_status_is_ok(s))return true;
  char* text=nullptr;iree_host_size_t n=0;auto allocator=iree_allocator_system();
  iree_status_to_string(s,&allocator,&text,&n);
  env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),text?text:"IREE runtime failure");
  iree_allocator_free(allocator,text);iree_status_free(s);return false;
}
static iree_status_t make_device(iree_hal_device_t** out){
  auto a=iree_allocator_system();iree_hal_task_device_params_t params;
  iree_hal_task_device_params_initialize(&params);
  iree_hal_executable_loader_t* loader=nullptr;
  IREE_RETURN_IF_ERROR(iree_hal_embedded_elf_loader_create(nullptr,a,&loader));
  iree_task_topology_t topology;iree_task_topology_initialize_from_group_count(2,&topology);
  iree_task_executor_options_t options;iree_task_executor_options_initialize(&options);
  iree_task_executor_t* executor=nullptr;
  auto status=iree_task_executor_create(options,&topology,a,&executor);
  iree_task_topology_deinitialize(&topology);
  iree_hal_allocator_t* allocator=nullptr;
  auto name=iree_make_cstring_view("local-task");
  if(iree_status_is_ok(status))status=iree_hal_allocator_create_heap(name,a,a,&allocator);
  // IREE 3.13 requires a shared async I/O pool. The device retains it.
  iree_async_proactor_pool_t* pool=nullptr;
  if(iree_status_is_ok(status))status=iree_async_proactor_pool_create(
      iree_numa_node_count(),nullptr,iree_async_proactor_pool_options_default(),a,&pool);
  auto create_params=iree_hal_device_create_params_default();
  create_params.proactor_pool=pool;
  if(iree_status_is_ok(status))status=iree_hal_task_device_create(name,&params,1,&executor,1,&loader,allocator,&create_params,a,out);
  iree_async_proactor_pool_release(pool);
  iree_hal_allocator_release(allocator);iree_task_executor_release(executor);iree_hal_executable_loader_release(loader);
  return status;
}
extern "C" JNIEXPORT jlong JNICALL Java_org_cs521_benchmark_NativeEngine_open(JNIEnv* env,jclass,jstring path,jstring function,jobjectArray arrays,jintArray dimensions){
  auto e=std::make_unique<Engine>();
  iree_runtime_instance_options_t opts;iree_runtime_instance_options_initialize(&opts);
  if(!ok(env,iree_runtime_instance_create(&opts,iree_allocator_system(),&e->instance)))return 0;
  if(!ok(env,make_device(&e->device)))return 0;
  iree_runtime_session_options_t session_opts;iree_runtime_session_options_initialize(&session_opts);
  if(!ok(env,iree_runtime_session_create_with_device(e->instance,&session_opts,e->device,iree_allocator_system(),&e->session)))return 0;
  const char* filename=env->GetStringUTFChars(path,nullptr);
  auto status=iree_runtime_session_append_bytecode_module_from_file(e->session,filename);
  env->ReleaseStringUTFChars(path,filename);if(!ok(env,status))return 0;
  const char* fn=env->GetStringUTFChars(function,nullptr);
  status=iree_runtime_call_initialize_by_name(e->session,iree_make_cstring_view(fn),&e->call);
  env->ReleaseStringUTFChars(function,fn);if(!ok(env,status))return 0;e->initialized=true;
  jsize rank=env->GetArrayLength(dimensions);std::vector<jint> dims(rank);env->GetIntArrayRegion(dimensions,0,rank,dims.data());
  std::vector<iree_hal_dim_t> shape(dims.begin(),dims.end());
  for(jsize i=0;i<env->GetArrayLength(arrays);i++){
    auto array=(jfloatArray)env->GetObjectArrayElement(arrays,i);jsize count=env->GetArrayLength(array);
    std::vector<float> data(count);env->GetFloatArrayRegion(array,0,count,data.data());env->DeleteLocalRef(array);
    iree_hal_buffer_view_t* view=nullptr;iree_hal_buffer_params_t p={};p.type=IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;p.usage=IREE_HAL_BUFFER_USAGE_DEFAULT;
    status=iree_hal_buffer_view_allocate_buffer_copy(e->device,iree_hal_device_allocator(e->device),shape.size(),shape.data(),IREE_HAL_ELEMENT_TYPE_FLOAT_32,IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,p,iree_make_const_byte_span(data.data(),data.size()*sizeof(float)),&view);
    if(!ok(env,status))return 0;
    status=iree_runtime_call_inputs_push_back_buffer_view(&e->call,view);iree_hal_buffer_view_release(view);
    if(!ok(env,status))return 0;
  }
  return reinterpret_cast<jlong>(e.release());
}
extern "C" JNIEXPORT jdouble JNICALL Java_org_cs521_benchmark_NativeEngine_invoke(JNIEnv* env,jclass,jlong handle){
  auto e=reinterpret_cast<Engine*>(handle);
  if(!ok(env,iree_vm_list_resize(iree_runtime_call_outputs(&e->call),0)))return 0;
  auto start=std::chrono::steady_clock::now();
  auto s=iree_runtime_call_invoke(&e->call,0);
  auto end=std::chrono::steady_clock::now();
  if(!ok(env,s))return 0;
  return std::chrono::duration<double,std::milli>(end-start).count();
}
extern "C" JNIEXPORT jfloatArray JNICALL Java_org_cs521_benchmark_NativeEngine_readOutput(JNIEnv* env,jclass,jlong handle,jintArray dimensions){
  auto e=reinterpret_cast<Engine*>(handle);auto list=iree_runtime_call_outputs(&e->call);
  auto view=iree_vm_list_get_buffer_view_assign(list,0);
  jsize rank=env->GetArrayLength(dimensions);std::vector<jint> dims(rank);env->GetIntArrayRegion(dimensions,0,rank,dims.data());
  bool valid=iree_vm_list_size(list)==1&&view&&iree_hal_buffer_view_element_type(view)==IREE_HAL_ELEMENT_TYPE_FLOAT_32&&iree_hal_buffer_view_shape_rank(view)==(iree_host_size_t)rank;
  size_t count=1;for(int i=0;i<rank;i++){if(valid&&iree_hal_buffer_view_shape_dim(view,i)!=(iree_hal_dim_t)dims[i])valid=false;count*=dims[i];}
  if(!valid){env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),"Unexpected output count, shape, or dtype");return nullptr;}
  std::vector<float> data(count);
  if(!ok(env,iree_hal_device_transfer_d2h(e->device,iree_hal_buffer_view_buffer(view),0,data.data(),count*sizeof(float),IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,iree_infinite_timeout())))return nullptr;
  auto result=env->NewFloatArray(count);if(result)env->SetFloatArrayRegion(result,0,count,data.data());return result;
}
extern "C" JNIEXPORT void JNICALL Java_org_cs521_benchmark_NativeEngine_close(JNIEnv*,jclass,jlong handle){delete reinterpret_cast<Engine*>(handle);}
