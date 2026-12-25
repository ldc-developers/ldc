// Tests that the llvm.used globals of one module don't affect the sections of
// another module compiled by the same command.
//
// LLVM's ELF object file lowering remembers llvm.used globals by address. LDC
// frees each module before emitting the next one, so with enough globals, some
// of the 2nd module are allocated at remembered addresses.

// REQUIRES: target_X86

// RUN: split-file %s %t
// Modules are emitted in reverse command-line order, i.e., used.d first.
// RUN: %ldc -mtriple=x86_64-linux-gnu -betterC -c -output-s -od=%t %t/unused.d %t/used.d
// RUN: FileCheck %t/used.d < %t/used.s
// RUN: FileCheck %t/unused.d < %t/unused.s

//--- used.d
module used;

import ldc.attributes;

// CHECK: .section .bss.used0,"awR",@nobits
static foreach (i; 0 .. 3000)
    mixin("@assumeUsed extern(C) __gshared int used", i, ";");

//--- unused.d
module unused;

// CHECK-NOT: "awR"
// CHECK: .section .bss.unused0,"aw",@nobits
// CHECK-NOT: "awR"
static foreach (i; 0 .. 3000)
    mixin("extern(C) __gshared int unused", i, ";");
