// liblog is only shipped as a shared library in the NDK; a static test binary needs these.
#include <stdarg.h>
#include <stdio.h>
int __android_log_write(int prio, const char* tag, const char* text) { return fprintf(stderr, "[%d/%s] %s\n", prio, tag ? tag : "", text ? text : ""); }
int __android_log_vprint(int prio, const char* tag, const char* fmt, va_list ap) {
    fprintf(stderr, "[%d/%s] ", prio, tag ? tag : ""); int r = vfprintf(stderr, fmt, ap); fputc('\n', stderr); return r; }
int __android_log_print(int prio, const char* tag, const char* fmt, ...) { va_list ap; va_start(ap, fmt); int r = __android_log_vprint(prio, tag, fmt, ap); va_end(ap); return r; }
void __android_log_assert(const char* cond, const char* tag, const char* fmt, ...) { fprintf(stderr, "assert %s\n", cond ? cond : ""); __builtin_trap(); }
