// Constant offsets from the address of a zero-length static array used to
// crash the compiler with a division by zero in SymOffExp codegen.

// RUN: %ldc -output-ll -of=%t.ll %s && FileCheck %s < %t.ll

extern(C) __gshared ubyte[0] z;
extern(C) __gshared int[0] zi;

// CHECK-LABEL: define {{.*}}3foo
ubyte* foo() {
    // CHECK: getelementptr inbounds i8, ptr @z, i{{32|64}} 1
    return z.ptr + 1;
}

// CHECK-LABEL: define {{.*}}3bar
int* bar() {
    // CHECK: getelementptr inbounds i8, ptr @zi, i{{32|64}} 8
    return zi.ptr + 2;
}
