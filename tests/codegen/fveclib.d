// Verify -fveclib exposes LLVM's vector math library mappings to the loop vectorizer.

// REQUIRES: target_X86
// RUN: %ldc -O3 -boundscheck=off -mtriple=x86_64-linux-gnu -mcpu=haswell -fveclib=libmvec -c -output-ll -of=%t_vec.ll %s && FileCheck %s --check-prefix=VEC < %t_vec.ll
// RUN: %ldc -O3 -boundscheck=off -mtriple=x86_64-linux-gnu -mcpu=haswell -fveclib=none -c -output-ll -of=%t_none.ll %s && FileCheck %s --check-prefix=NOVEC < %t_none.ll

import ldc.intrinsics : llvm_exp;

// VEC: call {{.*}}@_ZGVdN4v_exp
// NOVEC-NOT: _ZGVdN4v_exp
void expVec(double[] dst, const(double)[] src) nothrow @nogc
{
    immutable n = src.length;
    for (size_t i = 0; i < n; ++i)
        dst[i] = llvm_exp(src[i]);
}
