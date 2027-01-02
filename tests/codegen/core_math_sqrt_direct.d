// Verify core.math.sqrt lowers directly to @llvm.sqrt without the obsolete
// pre-LLVM-7 `x < 0 ? NaN` branch/select guard.

// RUN: %ldc -O3 -boundscheck=off -c -output-ll -of=%t.ll %s && FileCheck %s < %t.ll

import core.math : sqrt;

// CHECK-LABEL: define {{.*}} @{{.*}}sqrtScalarF
// CHECK-NOT: fcmp {{.*}}olt
// CHECK-NOT: select
// CHECK: call float @llvm.sqrt.f32
float sqrtScalarF(float x) nothrow @nogc { return sqrt(x); }

// CHECK-LABEL: define {{.*}} @{{.*}}sqrtScalarD
// CHECK-NOT: fcmp {{.*}}olt
// CHECK-NOT: select
// CHECK: call double @llvm.sqrt.f64
double sqrtScalarD(double x) nothrow @nogc { return sqrt(x); }

// CHECK-LABEL: define {{.*}} @{{.*}}sqrtScalarR
// CHECK-NOT: fcmp {{.*}}olt
// CHECK-NOT: select
// CHECK: call {{.*}} @llvm.sqrt.
real sqrtScalarR(real x) nothrow @nogc { return sqrt(x); }

// CHECK-LABEL: define {{.*}} @{{.*}}sqrtLoopD
// CHECK-NOT: fcmp {{.*}}olt
// CHECK: call {{.*}}@llvm.sqrt
void sqrtLoopD(double[] dst, const(double)[] src) nothrow @nogc
{
    immutable n = src.length;
    for (size_t i = 0; i < n; ++i)
        dst[i] = sqrt(src[i]);
}

// CHECK-LABEL: define {{.*}} @{{.*}}sqrtLoopF
// CHECK-NOT: fcmp {{.*}}olt
// CHECK: call {{.*}}@llvm.sqrt
void sqrtLoopF(float[] dst, const(float)[] src) nothrow @nogc
{
    immutable n = src.length;
    for (size_t i = 0; i < n; ++i)
        dst[i] = sqrt(src[i]);
}
