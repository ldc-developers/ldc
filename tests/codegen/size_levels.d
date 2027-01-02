// Test that -Os and -Oz add the optsize/minsize attributes to function definitions.
// https://github.com/ldc-developers/ldc/issues/5339

// RUN: %ldc -output-ll -of=%t.ll -O3 %s     && FileCheck %s --check-prefixes=ALL,O3 < %t.ll
// RUN: %ldc -output-ll -of=%t.ll -Os %s     && FileCheck %s --check-prefixes=ALL,Os < %t.ll
// RUN: %ldc -output-ll -of=%t.ll -Oz %s     && FileCheck %s --check-prefixes=ALL,Oz < %t.ll

// The last switch wins.
// RUN: %ldc -output-ll -of=%t.ll -Os -O3 %s && FileCheck %s --check-prefixes=ALL,O3 < %t.ll
// RUN: %ldc -output-ll -of=%t.ll -O3 -Oz %s && FileCheck %s --check-prefixes=ALL,Oz < %t.ll

import ldc.attributes;

int a, b;
static this() { a = 1; }
static this() { b = 2; }

extern (C): // For easier name mangling

// ALL-LABEL: define{{.*}} @normal(
// ALL-SAME: #[[NORMAL:[0-9]+]]
void normal() {}

// Explicit strategies take precedence over the command line.

// ALL-LABEL: define{{.*}} @strategy_none(
// ALL-SAME: #[[STRATEGY_NONE:[0-9]+]]
@optStrategy("none") void strategy_none() {}

// ALL-LABEL: define{{.*}} @strategy_optsize(
// ALL-SAME: #[[STRATEGY_OPTSIZE:[0-9]+]]
pragma(inline, false) // for an attribute group of its own with -Os
@optStrategy("optsize") void strategy_optsize() {}

// ALL-LABEL: define{{.*}} @strategy_minsize(
// ALL-SAME: #[[STRATEGY_MINSIZE:[0-9]+]]
@optStrategy("minsize") void strategy_minsize() {}

// optdebug is incompatible with optsize and minsize.

// ALL-LABEL: define{{.*}} @attr_optdebug(
// ALL-SAME: #[[ATTR_OPTDEBUG:[0-9]+]]
@llvmAttr("optdebug") void attr_optdebug() {}

// The compiler-generated function calling both module constructors:
// ALL-LABEL: define{{.*}} @{{.*}}_D11size_levels6__ctorZ
// ALL-SAME: #[[MODULE_CTOR:[0-9]+]]

// ALL: attributes #[[NORMAL]] = {
// O3-NOT: {{minsize|optsize}}
// Os-NOT: minsize
// Os-SAME: optsize
// Oz-SAME: minsize
// Oz-SAME: optsize
// ALL-SAME: }

// ALL: attributes #[[STRATEGY_NONE]] = {
// ALL-NOT: {{minsize|optsize}}
// ALL-SAME: optnone
// ALL-NOT: {{minsize|optsize}}
// ALL-SAME: }

// ALL: attributes #[[STRATEGY_OPTSIZE]] = {
// ALL-NOT: minsize
// ALL-SAME: optsize
// ALL-SAME: }

// ALL: attributes #[[STRATEGY_MINSIZE]] = {
// ALL-SAME: minsize
// ALL-NOT: optsize
// ALL-SAME: }

// ALL: attributes #[[ATTR_OPTDEBUG]] = {
// ALL-NOT: {{minsize|optsize}}
// ALL-SAME: optdebug
// ALL-NOT: {{minsize|optsize}}
// ALL-SAME: }

// ALL: attributes #[[MODULE_CTOR]] = {
// O3-NOT: {{minsize|optsize}}
// Os-NOT: minsize
// Os-SAME: optsize
// Oz-SAME: minsize
// Oz-SAME: optsize
// ALL-SAME: }
