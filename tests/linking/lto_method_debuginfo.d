// REQUIRES: internal_lld
// REQUIRES: target_X86

// RUN: %ldc -mtriple=x86_64-linux-gnu -betterC --platformlib= -link-internally -L--entry=entry -g -flto=full -of=%t_full %s 2>&1 | FileCheck %s --allow-empty
// RUN: %ldc -mtriple=x86_64-linux-gnu -betterC --platformlib= -link-internally -L--entry=entry -g -flto=thin -of=%t_thin %s 2>&1 | FileCheck %s --allow-empty

// CHECK-NOT: definition subprograms cannot be nested
// CHECK-NOT: invalid debug info

struct S
{
    int x;
    int get() { return x; }
}

extern (C) int entry(int x)
{
    auto s = S(x);
    return s.get();
}
