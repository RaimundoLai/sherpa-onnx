// scripts/node-addon-api/src/libstdcxx-compat.cc
//
// GCC 14 and newer end a noexcept function that throws through
// __cxa_call_terminate, which libstdc++ exports only since GCC 14
// (CXXABI_1.3.15). An addon compiled on a new build machine would then not load
// on Ubuntu 22.04. The addon therefore brings its own copy.

#if defined(__linux__)
#include <cxxabi.h>

#include <exception>

#if defined(__GLIBCXX__)
extern "C" __attribute__((noreturn)) void __cxa_call_terminate(
    void *exception) noexcept {
  if (exception) {
    abi::__cxa_begin_catch(exception);
  }
  std::terminate();
}
#endif
#endif
