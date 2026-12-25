// The 64-bit MSVC targets align C(++) globals by size too, and C++ code relies on it.

// REQUIRES: target_X86, target_AArch64

// RUN: %ldc -mtriple=x86_64-pc-windows-msvc  -c -output-ll -of=%t.x64.ll %s   && FileCheck %s --check-prefixes=CHECK,MSVC64 < %t.x64.ll
// RUN: %ldc -mtriple=aarch64-pc-windows-msvc -c -output-ll -of=%t.arm64.ll %s && FileCheck %s --check-prefixes=CHECK,MSVC64 < %t.arm64.ll
// RUN: %ldc -mtriple=i686-pc-windows-msvc    -c -output-ll -of=%t.x86.ll %s   && FileCheck %s --check-prefixes=CHECK,OTHER  < %t.x86.ll
// RUN: %ldc -mtriple=x86_64-windows-gnu      -c -output-ll -of=%t.gnu.ll %s   && FileCheck %s --check-prefixes=CHECK,OTHER  < %t.gnu.ll

extern (C++) struct S(size_t N) { int[N / 4] a; }
extern (C++) align(8) struct Align8 { long[8] a; }
extern (C++) align(32) struct Align32 { long[8] a; }
extern (C++) align(1) struct Packed { align(1): byte b; long[8] a; }

extern (C) __gshared
{
    // CHECK-DAG: @bytes1 = {{.*}}, align 1{{ |$}}
    ubyte[1] bytes1;
    // MSVC64-DAG: @bytes2 = {{.*}}, align 4
    // OTHER-DAG:  @bytes2 = {{.*}}, align 1{{ |$}}
    ubyte[2] bytes2;
    // MSVC64-DAG: @struct8 = {{.*}}, align 8
    // OTHER-DAG:  @struct8 = {{.*}}, align 4
    S!8 struct8;
    // MSVC64-DAG: @struct60 = {{.*}}, align 8
    // OTHER-DAG:  @struct60 = {{.*}}, align 4
    S!60 struct60;
    // MSVC64-DAG: @struct64 = {{.*}}, align 16
    // OTHER-DAG:  @struct64 = {{.*}}, align 4
    S!64 struct64;

    // An alignment of the type doesn't lower that of the global.
    // MSVC64-DAG: @typeAlign8 = {{.*}}, align 16
    // OTHER-DAG:  @typeAlign8 = {{.*}}, align 8
    Align8 typeAlign8;
    // CHECK-DAG: @typeAlign32 = {{.*}}, align 32
    Align32 typeAlign32;
    // MSVC64-DAG: @packed = {{.*}}, align 16
    // OTHER-DAG:  @packed = {{.*}}, align 1{{ |$}}
    Packed packed;
    // MSVC64-DAG: @packedArray = {{.*}}, align 16
    // OTHER-DAG:  @packedArray = {{.*}}, align 1{{ |$}}
    Packed[2] packedArray;

    // An alignment of the variable is respected.
    // CHECK-DAG: @explicit4 = {{.*}}, align 4
    align(4) S!64 explicit4;
    // CHECK-DAG: @explicit32 = {{.*}}, align 32
    align(32) S!64 explicit32;
    // CHECK-DAG: @explicit4TypeAlign8 = {{.*}}, align 4
    align(4) Align8 explicit4TypeAlign8;
    // CHECK-DAG: @explicit4Packed = {{.*}}, align 4
    align(4) Packed explicit4Packed;

    // Nothing is assumed about a global defined elsewhere.
    // CHECK-DAG: @external = external {{.*}}, align 4
    extern S!64 external;
}

// MSVC64-DAG: @"?cppGlobal@@{{.*}}, align 16
extern (C++) __gshared S!64 cppGlobal;

extern (C++) struct WithStatic
{
    // MSVC64-DAG: @"?instance@WithStatic@@{{.*}}, align 16
    __gshared S!64 instance;
}

// D globals keep the alignment of their type.
// CHECK-DAG: @{{.*}}7dGlobal{{.*}}, align 4
__gshared S!64 dGlobal;

int* use() { return external.a.ptr; }
