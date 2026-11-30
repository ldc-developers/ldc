// RUN: %ldc -O2 -c -output-ll -of=%t.ll %s && FileCheck %s < %t.ll
// RUN: %ldc -O3 -c -output-ll -of=%t.ll %s && FileCheck %s < %t.ll
// RUN: %ldc -O2 -disable-gc2stack -c -output-ll -of=%t.ll %s && FileCheck %s --check-prefix NOOPT < %t.ll

class Bar
{
  int i;
}

// CHECK: define{{.*foo1}}
int foo1()
{
  // NOOPT: call{{.*}}_d_newarrayT
  // CHECK-NOT: _d_newarrayT
  int[] i = new int[5];
  i[3] = 42;
  // CHECK: ret
  return i[3];
}

// CHECK: define{{.*foo2}}
int foo2()
{
  // NOOPT: call{{.*}}_d_allocmemoryT
  // CHECK-NOT: _d_allocmemoryT
  int* i = new int;
  *i = 42;
  // CHECK: ret
  return *i;
}

// CHECK: define{{.*foo3}}
int foo3()
{
  // NOOPT: call{{.*}}_d_allocclass
  // CHECK-NOT: _d_allocclass
  Bar i = new Bar;
  i.i = 42;
  // CHECK: ret
  return i.i;
}

// CHECK: define{{.*bar1}}
int[] bar1()
{
  // CHECK: _d_newarrayT
  int[] i = new int[5];
  // CHECK: ret
  return i;
}

// CHECK: define{{.*bar2}}
int* bar2()
{
  // CHECK: _d_allocmemoryT
  int* i = new int;
  // CHECK: ret
  return i;
}

// CHECK: define{{.*bar3}}
Bar bar3()
{
  // CHECK: _d_allocclass
  Bar i = new Bar;
  // CHECK: ret
  return i;
}

extern void fun(int[]);
extern void fun(int*);
extern void fun(Bar);

// CHECK: define{{.*baz1}}
int baz1()
{
  // CHECK: _d_newarrayT
  int[] i = new int[5];
  fun(i);
  i[3] = 42;
  // CHECK: ret
  return i[3];
}

// CHECK: define{{.*baz2}}
int baz2()
{
  // CHECK: _d_allocmemoryT
  int* i = new int;
  fun(i);
  *i = 42;
  // CHECK: ret
  return *i;
}

// CHECK: define{{.*baz3}}
int baz3()
{
  // CHECK: _d_allocclass
  Bar i = new Bar;
  fun(i);
  i.i = 42;
  // CHECK: ret
  return i.i;
}

__gshared int[] p1;
__gshared int* p2;
__gshared Bar p3;

// CHECK: define{{.*bzz1}}
int bzz1()
{
  // CHECK: _d_newarrayT
  int[] i = new int[5];
  p1 = i;
  i[3] = 42;
  // CHECK: ret
  return i[3];
}

// CHECK: define{{.*bzz2}}
int bzz2()
{
  // CHECK: _d_allocmemoryT
  int* i = new int;
  p2 = i;
  *i = 42;
  // CHECK: ret
  return *i;
}

// CHECK: define{{.*bzz3}}
int bzz3()
{
  // CHECK: _d_allocclass
  Bar i = new Bar;
  p3 = i;
  i.i = 42;
  // CHECK: ret
  return i.i;
}

// Regression tests for issue #5314. Dynamic allocas at these call sites
// would consume additional stack space on each iteration. Volatile stores
// keep the allocations observable without making their pointers escape.
import core.volatile : volatileStore;

extern(C) void* _d_allocmemory(size_t size);

// CHECK-LABEL: define{{.*}}gc2stackDynamicLoop
// CHECK-NOT: alloca
// CHECK: call{{.*}}@_d_newarrayT(
// CHECK-NOT: alloca
// CHECK: {{^}}}
void gc2stackDynamicLoop(size_t n)
{
    foreach (i; 0 .. n)
    {
        auto a = new ubyte[8 + i % 9];
        volatileStore(a.ptr, cast(ubyte)i);
    }
}

// Also covers a single basic block with an edge back to itself.
// CHECK-LABEL: define{{.*}}gc2stackDynamicUntypedLoop
// CHECK-NOT: alloca
// CHECK: call{{.*}}@_d_allocmemory(
// CHECK-NOT: alloca
// CHECK: {{^}}}
void gc2stackDynamicUntypedLoop(size_t n)
{
    foreach (i; 0 .. n)
    {
        auto p = cast(ubyte*)_d_allocmemory(8 + i % 9);
        volatileStore(p, cast(ubyte)i);
    }
}

// A loop-invariant runtime size would still require a call-site alloca,
// so it must remain a GC allocation inside the loop.
// CHECK-LABEL: define{{.*}}gc2stackInvariantLoop
// CHECK-NOT: alloca
// CHECK: call{{.*}}@_d_allocmemory(
// CHECK-NOT: alloca
// CHECK: {{^}}}
void gc2stackInvariantLoop(size_t n)
{
    const size = 8 + n % 9;
    foreach (i; 0 .. n)
    {
        auto p = cast(ubyte*)_d_allocmemory(size);
        volatileStore(p, cast(ubyte)i);
    }
}

// Multiple entries into this cycle prevent LoopInfo from describing it as
// a natural loop. Both entries must be considered when checking promotion.
// CHECK-LABEL: define{{.*}}gc2stackIrreducibleLoop
// CHECK-NOT: alloca
// CHECK: call{{.*}}@_d_allocmemory(
// CHECK-NOT: alloca
// CHECK: {{^}}}
void gc2stackIrreducibleLoop(size_t n, bool side)
{
    size_t i;
    if (side)
        goto right;
left:
    if (i >= n)
        return;
    volatileStore(cast(ubyte*)_d_allocmemory(8 + i % 9), cast(ubyte)i);
    ++i;
right:
    if (i & 1)
        goto left;
    if (i >= n)
        return;
    ++i;
    goto left;
}

// Constant sizes remain promotable in loops: the alloca is in the entry block.
// CHECK-LABEL: define{{.*}}gc2stackConstantLoop
// NOOPT-LABEL: define{{.*}}gc2stackConstantLoop
// NOOPT: call{{.*}}@_d_newarrayT(
// NOOPT: {{^}}}
// CHECK-NOT: @_d_newarrayT(
// CHECK: alloca i8, i32 16
// CHECK-NOT: @_d_newarrayT(
// CHECK: br
// CHECK-NOT: @_d_newarrayT(
// CHECK: {{^}}}
void gc2stackConstantLoop(size_t n)
{
    foreach (i; 0 .. n)
    {
        auto a = new ubyte[16];
        volatileStore(a.ptr, cast(ubyte)i);
    }
}

// CHECK-LABEL: define{{.*}}gc2stackConstantUntypedLoop
// NOOPT-LABEL: define{{.*}}gc2stackConstantUntypedLoop
// NOOPT: call{{.*}}@_d_allocmemory(
// NOOPT: {{^}}}
// CHECK-NOT: @_d_allocmemory(
// CHECK: alloca i8, i32 16
// CHECK-NOT: @_d_allocmemory(
// CHECK: br
// CHECK-NOT: @_d_allocmemory(
// CHECK: {{^}}}
void gc2stackConstantUntypedLoop(size_t n)
{
    foreach (i; 0 .. n)
    {
        auto p = cast(ubyte*)_d_allocmemory(16);
        volatileStore(p, cast(ubyte)i);
    }
}

// Dynamic sizes remain promotable outside cycles.
// CHECK-LABEL: define{{.*}}gc2stackDynamicOnce
// NOOPT-LABEL: define{{.*}}gc2stackDynamicOnce
// NOOPT: call{{.*}}@_d_newarrayT(
// NOOPT: {{^}}}
// CHECK-NOT: @_d_newarrayT(
// CHECK: alloca i8, i32 %
// CHECK-NOT: @_d_newarrayT(
// CHECK: {{^}}}
void gc2stackDynamicOnce(size_t n)
{
    auto a = new ubyte[8 + n % 9];
    volatileStore(a.ptr, cast(ubyte)n);
}

// CHECK-LABEL: define{{.*}}gc2stackDynamicUntypedOnce
// NOOPT-LABEL: define{{.*}}gc2stackDynamicUntypedOnce
// NOOPT: call{{.*}}@_d_allocmemory(
// NOOPT: {{^}}}
// CHECK-NOT: @_d_allocmemory(
// CHECK: alloca i8, i32 %
// CHECK-NOT: @_d_allocmemory(
// CHECK: {{^}}}
void gc2stackDynamicUntypedOnce(size_t n)
{
    auto p = cast(ubyte*)_d_allocmemory(8 + n % 9);
    volatileStore(p, cast(ubyte)n);
}
