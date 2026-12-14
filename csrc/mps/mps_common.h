#pragma once

#ifdef SYNTX_WITH_MPS

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <ATen/mps/MPSStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_map>

namespace syntx_aot::mps_detail {

inline id<MTLBuffer> get_mtl_buffer(const torch::Tensor& t) {
  return __builtin_bit_cast(id<MTLBuffer>, t.storage().data());
}

inline NSUInteger get_mtl_offset(const torch::Tensor& t) {
  return static_cast<NSUInteger>(t.storage_offset() * t.element_size());
}

inline void bind_tensor(id<MTLComputeCommandEncoder> enc, const torch::Tensor& t, NSUInteger index) {
  [enc setBuffer:get_mtl_buffer(t) offset:get_mtl_offset(t) atIndex:index];
}

inline id<MTLComputePipelineState> get_pso(
    id<MTLDevice> dev,
    const std::string& lib_tag,
    const char* msl_source,
    const std::string& kernel_name) {
  static std::mutex cache_mutex;
  static std::unordered_map<std::string, id<MTLLibrary>> lib_cache;
  static std::unordered_map<std::string, id<MTLComputePipelineState>> pso_cache;

  const std::string dev_prefix = std::to_string(reinterpret_cast<uintptr_t>((__bridge void*)dev)) + ":";
  const std::string pso_key = dev_prefix + lib_tag + ":" + kernel_name;

  std::lock_guard<std::mutex> lock(cache_mutex);
  auto pso_it = pso_cache.find(pso_key);
  if (pso_it != pso_cache.end()) {
    return pso_it->second;
  }

  const std::string lib_key = dev_prefix + lib_tag;
  id<MTLLibrary> lib = nil;
  auto lib_it = lib_cache.find(lib_key);
  if (lib_it != lib_cache.end()) {
    lib = lib_it->second;
  } else {
    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:msl_source];
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    lib = [dev newLibraryWithSource:src options:opts error:&err];
    [opts release];
    TORCH_CHECK(
        lib != nil,
        "syntx._C Metal library compilation failed (",
        lib_tag,
        "): ",
        err ? [[err localizedDescription] UTF8String] : "unknown error");
    lib_cache.emplace(lib_key, lib);
  }

  NSString* fn_name = [NSString stringWithUTF8String:kernel_name.c_str()];
  id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
  TORCH_CHECK(fn != nil, "syntx._C Metal function not found: ", kernel_name);
  NSError* pso_err = nil;
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pso_err];
  [fn release];
  TORCH_CHECK(
      pso != nil,
      "syntx._C Metal pipeline creation failed (",
      kernel_name,
      "): ",
      pso_err ? [[pso_err localizedDescription] UTF8String] : "unknown error");
  pso_cache.emplace(pso_key, pso);
  return pso;
}

inline void dispatch_1d(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    NSUInteger n_threads) {
  if (n_threads == 0) {
    return;
  }
  [enc setComputePipelineState:pso];
  const NSUInteger max_tg = std::min<NSUInteger>([pso maxTotalThreadsPerThreadgroup], 256UL);
  const NSUInteger tg = std::clamp<NSUInteger>(n_threads, 1UL, max_tg);
  [enc dispatchThreads:MTLSizeMake(n_threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

}  // namespace syntx_aot::mps_detail

#endif  // SYNTX_WITH_MPS
