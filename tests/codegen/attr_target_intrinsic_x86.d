// Ensure LLVM intrinsic declarations do not receive module-default
// target-cpu/target-features attributes (which belong on caller functions).

// REQUIRES: target_X86
// RUN: %ldc -O2 -c -mtriple=x86_64-linux-gnu -mcpu=x86-64 -output-ll -of=%t.ll %s && FileCheck %s < %t.ll
// RUN: %ldc -O2 -c -mtriple=x86_64-linux-gnu -mcpu=x86-64 -of=%t.o %s

import ldc.attributes;
import ldc.gccbuiltins_x86 : __builtin_ia32_crc32di;

// CHECK: define {{.*}} @{{.*}}crc64_x86{{.*}} #[[ATTR:[0-9]+]]
@target("crc32")
ulong crc64_x86(ulong c, ulong v) nothrow @nogc
{
    return __builtin_ia32_crc32di(c, v);
}

// CHECK: declare i64 @llvm.x86.sse42.crc32.64.64(i64, i64) #[[IATTR:[0-9]+]]
// CHECK-NOT: attributes #[[IATTR]] = {{.*}}"target-
// CHECK: attributes #[[ATTR]] = {{.*}}"target-features"="{{[^"]*}}+crc32
// CHECK-NOT: attributes #[[IATTR]] = {{.*}}"target-
