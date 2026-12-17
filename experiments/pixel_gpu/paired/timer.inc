#include <inttypes.h>
#include <time.h>

#include "iree/io/file_contents.h"

IREE_FLAG(string, pair_b, "", "Second module path; --module supplies arm A");
IREE_FLAG(string, pair_expected_a, "expected-a.f32",
          "Verified standalone raw output of arm A");
IREE_FLAG(string, pair_expected_b, "expected-b.f32",
          "Verified standalone raw output of arm B");
IREE_FLAG(int32_t, pair_blocks, 12, "ABBA/BAAB blocks; pass an even count");
IREE_FLAG(int32_t, pair_warmups, 3, "Warm invocations per arm before capture");
static uint64_t pair_now_ns(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) abort();
  return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}
static iree_status_t pair_context(iree_vm_instance_t* instance,
                                  iree_vm_context_t* base, iree_vm_function_t a,
                                  iree_allocator_t alloc,
                                  iree_vm_context_t** out,
                                  iree_vm_function_t* b) {
  iree_io_file_contents_t* disk = NULL;
  IREE_RETURN_IF_ERROR(
      iree_io_file_contents_map(iree_make_cstring_view(FLAG_pair_b),
                                IREE_IO_FILE_ACCESS_READ, alloc, &disk));
  iree_vm_module_t* mod = NULL;
  iree_status_t status = iree_vm_bytecode_module_create(
      instance, IREE_VM_BYTECODE_MODULE_FLAG_NONE, disk->const_buffer,
      iree_io_file_contents_deallocator(disk), alloc, &mod);
  if (!iree_status_is_ok(status)) {
    iree_io_file_contents_free(disk);
    return status;
  }
  // A successful bytecode module owns the mapping until its last release.
  iree_host_size_t n = iree_vm_context_module_count(base), replaced = 0;
  iree_vm_module_t* mods[16];
  if (!n || n > IREE_ARRAYSIZE(mods))
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE, "module count");
  for (iree_host_size_t i = 0; i < n && iree_status_is_ok(status); ++i) {
    mods[i] = iree_vm_context_module_at(base, i);
    if (mods[i] == a.module) {
      mods[i] = mod;
      ++replaced;
    }
  }
  if (iree_status_is_ok(status) && replaced != 1)
    status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "main module missing");
  if (iree_status_is_ok(status))
    status = iree_vm_context_create_with_modules(
        instance, IREE_VM_CONTEXT_FLAG_NONE, n, mods, alloc, out);
  if (iree_status_is_ok(status))
    status = iree_vm_module_lookup_function_by_name(
        mod, IREE_VM_FUNCTION_LINKAGE_EXPORT, IREE_SV("dbnet"), b);
  iree_vm_module_release(mod);
  return status;
}
static iree_hal_buffer_view_t* pair_view(iree_vm_list_t* list) {
  return iree_vm_list_get_ref_deref(list, 0, iree_hal_buffer_view_type());
}
static iree_status_t pair_invoke(iree_vm_context_t* ctx, iree_vm_function_t fn,
                                 iree_vm_list_t* inputs, iree_hal_device_t* dev,
                                 iree_hal_semaphore_t* sem, uint64_t value,
                                 iree_allocator_t alloc, iree_vm_list_t** out,
                                 uint64_t* elapsed) {
  IREE_RETURN_IF_ERROR(
      iree_vm_list_create(iree_vm_make_undefined_type_def(), 1, alloc, out));
  uint64_t start = pair_now_ns();
  IREE_RETURN_IF_ERROR(iree_vm_invoke(ctx, fn, IREE_VM_INVOCATION_FLAG_NONE,
                                      NULL, inputs, *out, alloc));
  iree_hal_semaphore_list_t signal = {1, &sem, &value};
  IREE_RETURN_IF_ERROR(iree_hal_device_queue_barrier(
      dev, IREE_HAL_QUEUE_AFFINITY_ANY, iree_hal_semaphore_list_empty(), signal,
      IREE_HAL_EXECUTE_FLAG_NONE));
  IREE_RETURN_IF_ERROR(iree_hal_semaphore_wait(
      sem, value, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  *elapsed = pair_now_ns() - start;
  if (iree_vm_list_size(*out) != 1 || !pair_view(*out) || !*elapsed)
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "missing output or invalid timer");
  return iree_ok_status();
}
#define PAIR_NBYTES (192u * 320u * 4u)
static iree_status_t pair_capture(iree_hal_device_t* dev, iree_vm_list_t* list,
                                  unsigned char* bytes) {
  iree_hal_buffer_view_t* view = pair_view(list);
  if (!view || iree_hal_buffer_view_byte_length(view) != PAIR_NBYTES)
    return iree_make_status(IREE_STATUS_DATA_LOSS, "invalid output shape");
  iree_hal_buffer_params_t params = {
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_MAPPING,
      .access = IREE_HAL_MEMORY_ACCESS_ALL,
      .type =
          IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
      .queue_affinity = IREE_HAL_QUEUE_AFFINITY_ANY,
  };
  IREE_RETURN_IF_ERROR(iree_tooling_transfer_variants(
      list, dev, iree_hal_device_allocator(dev), params, NULL, NULL));
  iree_hal_buffer_t* buf = iree_hal_buffer_view_buffer(pair_view(list));
  iree_hal_buffer_mapping_t mapping = {{0}};
  IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(
      buf, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ, 0,
      PAIR_NBYTES, &mapping));
  iree_status_t read_status =
      iree_hal_buffer_mapping_invalidate_range(&mapping, 0, PAIR_NBYTES);
  if (iree_status_is_ok(read_status))
    memcpy(bytes, mapping.contents.data, PAIR_NBYTES);
  iree_hal_buffer_unmap_range(&mapping);
  return read_status;
}
static iree_status_t pair_run(iree_vm_instance_t* instance,
                              iree_vm_context_t* a, iree_vm_function_t fa,
                              iree_hal_device_t* dev, iree_hal_allocator_t* da,
                              iree_allocator_t alloc) {
  if (!dev || !*FLAG_pair_b || FLAG_pair_blocks < 2 || FLAG_pair_blocks > 100 ||
      FLAG_pair_blocks % 2 || FLAG_pair_warmups < 1 || FLAG_pair_warmups > 30)
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "need device, --pair_b, 2..100 even blocks and 1..30 warmups");
  iree_vm_context_t* ctx[2] = {a, NULL};
  iree_vm_function_t fn[2] = {fa, {0}};
  iree_vm_list_t* inp = NULL;
  iree_hal_semaphore_t* sem = NULL;
  iree_vm_list_t* hold[2] = {NULL, NULL};
  unsigned char* golden[2] = {NULL, NULL};
  unsigned char* scratch = NULL;
  uint64_t samples[100][4] = {{0}}, counter = 0, ns = 0;
  iree_status_t st = pair_context(instance, a, fa, alloc, &ctx[1], &fn[1]);
  for (int i = 0; i < 2 && iree_status_is_ok(st); ++i) {
    iree_vm_function_signature_t sig = iree_vm_function_signature(&fn[i]);
    iree_string_view_t args, rets;
    st = iree_vm_function_call_get_cconv_fragments(&sig, &args, &rets);
    if (iree_status_is_ok(st) && (!iree_string_view_equal(args, IREE_SV("r")) ||
                                  !iree_string_view_equal(rets, IREE_SV("r"))))
      st = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "requires synchronous dbnet buffer -> buffer ABI");
    if (i == 0 && iree_status_is_ok(st))
      st = iree_tooling_parse_variants(args, FLAG_input_list(), dev, da, alloc,
                                       &inp);
  }
  if (iree_status_is_ok(st))
    st = iree_hal_semaphore_create(dev, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
                                   IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &sem);
  if (iree_status_is_ok(st)) {
    golden[0] = malloc(PAIR_NBYTES);
    golden[1] = malloc(PAIR_NBYTES);
    scratch = malloc(PAIR_NBYTES);
    if (!golden[0] || !golden[1] || !scratch)
      st = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "capture buffer");
  }
  // Keep both outputs live so we can check for aliasing and compare each
  // reference.
  for (int i = 0; i < 2 && iree_status_is_ok(st); ++i)
    st = pair_invoke(ctx[i], fn[i], inp, dev, sem, ++counter, alloc, &hold[i],
                     &ns);
  if (iree_status_is_ok(st)) {
    iree_hal_buffer_t* bufs[3] = {
        iree_hal_buffer_view_buffer(pair_view(inp)),
        iree_hal_buffer_view_buffer(pair_view(hold[0])),
        iree_hal_buffer_view_buffer(pair_view(hold[1]))};
    for (int i = 0; i < 3 && iree_status_is_ok(st); ++i)
      for (int j = i + 1; j < 3; ++j)
        if (iree_hal_buffer_test_overlap(
                bufs[i], 0, iree_hal_buffer_byte_length(bufs[i]), bufs[j], 0,
                iree_hal_buffer_byte_length(bufs[j])) !=
            IREE_HAL_BUFFER_OVERLAP_DISJOINT) {
          st = iree_make_status(IREE_STATUS_DATA_LOSS,
                                "input or model outputs overlap");
          break;
        }
  }
  for (int i = 0; i < 2 && iree_status_is_ok(st); ++i) {
    st = pair_capture(dev, hold[i], golden[i]);
    if (iree_status_is_ok(st)) {
      iree_io_file_contents_t* expected = NULL;
      st = iree_io_file_contents_read(
          iree_make_cstring_view(i ? FLAG_pair_expected_b
                                   : FLAG_pair_expected_a),
          alloc, &expected);
      if (iree_status_is_ok(st) &&
          (expected->const_buffer.data_length != PAIR_NBYTES ||
           memcmp(expected->const_buffer.data, golden[i], PAIR_NBYTES)))
        st = iree_make_status(
            IREE_STATUS_DATA_LOSS,
            "paired arm %d differs from its verified standalone output", i);
      if (expected) iree_io_file_contents_free(expected);
    }
  }
  for (int i = 0; i < 2; ++i) {
    iree_vm_list_release(hold[i]);
    hold[i] = NULL;
  }
  // Even blocks run ABBA and odd blocks BAAB. Each warmup runs both arms once.
  const int seq[4] = {0, 1, 1, 0};
  for (int block = -FLAG_pair_warmups;
       block < FLAG_pair_blocks && iree_status_is_ok(st); ++block) {
    int n = block < 0 ? 2 : 4;
    for (int pos = 0; pos < n && iree_status_is_ok(st); ++pos) {
      int id =
          block < 0 ? ((pos + (-block) % 2) % 2) : (seq[pos] ^ (block % 2));
      iree_vm_list_t* out = NULL;
      st = pair_invoke(ctx[id], fn[id], inp, dev, sem, ++counter, alloc, &out,
                       &ns);
      if (block >= 0) samples[block][pos] = ns;
      iree_vm_list_release(out);
    }
  }
  // Validation is a separate invocation for each arm after the timed window.
  for (int i = 0; i < 2 && iree_status_is_ok(st); ++i) {
    st = pair_invoke(ctx[i], fn[i], inp, dev, sem, ++counter, alloc, &hold[i],
                     &ns);
    if (iree_status_is_ok(st)) st = pair_capture(dev, hold[i], scratch);
    if (iree_status_is_ok(st) && memcmp(scratch, golden[i], PAIR_NBYTES))
      st = iree_make_status(IREE_STATUS_DATA_LOSS, "output changed for arm %d",
                            i);
  }
  if (iree_status_is_ok(st)) {
    iree_string_view_list_t uris = iree_hal_device_flag_list();
    iree_string_view_t uri =
        uris.count == 1 ? uris.values[0] : iree_hal_device_id(dev);
    printf(
        "{\"kind\":\"metadata\",\"device_uri\":\"%.*s\",\"blocks\":%d,"
        "\"warmups_per_arm\":%d,\"clock\":\"CLOCK_MONOTONIC\",\"validation\":"
        "\"both standalone outputs matched byte-for-byte; buffers disjoint, "
        "stable before/after\"}\n",
        (int)uri.size, uri.data, FLAG_pair_blocks, FLAG_pair_warmups);
    for (int b = 0; b < FLAG_pair_blocks; ++b)
      for (int i = 0; i < 4; ++i)
        printf(
            "{\"block\":%d,\"position\":%d,\"arm\":\"%c\",\"elapsed_ns\":"
            "%" PRIu64 "}\n",
            b + 1, i + 1, 'A' + (seq[i] ^ (b % 2)), samples[b][i]);
  }
  for (int i = 0; i < 2; ++i) {
    iree_vm_list_release(hold[i]);
    free(golden[i]);
  }
  free(scratch);
  iree_hal_semaphore_release(sem);
  iree_vm_list_release(inp);
  iree_vm_context_release(ctx[1]);
  return st;
}
