/* LD_PRELOAD probe for actual HIP fatbin load and kernel registration.
 * Logs only PID/time, loaded image path alias via dladdr, handle, device
 * symbol names and host function addresses. No model/private data. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <hip/hip_runtime.h>

static FILE *probe_log(void) {
  static FILE *f = NULL;
  if (!f) {
    const char *p = getenv("HIP_REG_LOG");
    if (p && *p) f = fopen(p, "a");
  }
  return f;
}

static double now_ts(void) {
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void caller_info(void *addr, char *buf, size_t n) {
  Dl_info di;
  if (dladdr(addr, &di) && di.dli_fname) {
    snprintf(buf, n, "%s", di.dli_fname);
  } else {
    snprintf(buf, n, "<unknown>");
  }
}

void **__hipRegisterFatBinary(const void *data) {
  static void **(*real_fn)(const void *) = NULL;
  if (!real_fn) real_fn = dlsym(RTLD_NEXT, "__hipRegisterFatBinary");
  char caller[1024];
  caller_info(__builtin_return_address(0), caller, sizeof(caller));
  void **handle = real_fn(data);
  FILE *f = probe_log();
  if (f) {
    fprintf(f, "{\"event\":\"register_fatbinary\",\"pid\":%d,\"ts\":%.6f,"
               "\"caller\":\"%s\",\"handle\":\"%p\"}\n",
            (int)getpid(), now_ts(), caller, (void *)handle);
    fflush(f);
  }
  return handle;
}

void __hipRegisterFunction(void **modules, const void *hostFunction,
                           char *deviceFunction, const char *deviceName,
                           unsigned int threadLimit, uint3 *tid, uint3 *bid,
                           dim3 *blockDim, dim3 *gridDim, int *wSize) {
  static void (*real_fn)(void **, const void *, char *, const char *,
                         unsigned int, uint3 *, uint3 *, dim3 *, dim3 *, int *) = NULL;
  if (!real_fn) real_fn = dlsym(RTLD_NEXT, "__hipRegisterFunction");
  char caller[1024];
  caller_info((void *)hostFunction, caller, sizeof(caller));
  FILE *f = probe_log();
  if (f) {
    fprintf(f, "{\"event\":\"register_function\",\"pid\":%d,\"ts\":%.6f,"
               "\"caller\":\"%s\",\"handle\":\"%p\",\"device_name\":\"%s\","
               "\"device_function\":\"%s\",\"host_function\":\"%p\"}\n",
            (int)getpid(), now_ts(), caller, (void *)modules,
            deviceName ? deviceName : "",
            deviceFunction ? deviceFunction : "", hostFunction);
    fflush(f);
  }
  real_fn(modules, hostFunction, deviceFunction, deviceName, threadLimit,
          tid, bid, blockDim, gridDim, wSize);
}
