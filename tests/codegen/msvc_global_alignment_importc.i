// `#pragma pack` is about struct members and doesn't lower the size-based
// alignment of a C global for 64-bit MSVC targets.

// REQUIRES: target_X86

// RUN: %ldc -mtriple=x86_64-pc-windows-msvc -c -output-ll -of=%t.ll %s && FileCheck %s < %t.ll

#pragma pack(push, 1)
struct Packed { char b; long long a[8]; };
// CHECK-DAG: @insidePragma = {{.*}}, align 16
struct Packed insidePragma;
#pragma pack(pop)

// CHECK-DAG: @outsidePragma = {{.*}}, align 16
struct Packed outsidePragma;

// CHECK-DAG: @alignas32 = {{.*}}, align 32
_Alignas(32) struct Packed alignas32;
