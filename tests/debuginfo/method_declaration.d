// RUN: %ldc -g -output-ll -of=%t.ll %s && FileCheck %s < %t.ll

struct S
{
    int x;

    // CHECK-DAG: ![[S:[0-9]+]] = !DICompositeType({{.*}}identifier: "S18method_declaration1S"
    // CHECK-DAG: distinct !DISubprogram(name: "{{[^"]*}}structMethod", {{.*}}scope: ![[S]],{{.*}} DISPFlagDefinition{{.*}} declaration: ![[S_DECL:[0-9]+]]
    // CHECK-DAG: ![[S_DECL]] = distinct !DISubprogram(name: "{{[^"]*}}structMethod", {{.*}}scope: ![[S]],
    int structMethod() { return x; }

    // CHECK-DAG: distinct !DISubprogram(name: "{{[^"]*}}staticMethod", {{.*}}scope: ![[S]],{{.*}} DISPFlagDefinition{{.*}} declaration: ![[STATIC_DECL:[0-9]+]]
    // CHECK-DAG: ![[STATIC_DECL]] = distinct !DISubprogram(name: "{{[^"]*}}staticMethod", {{.*}}scope: ![[S]],
    static int staticMethod() { return 1; }
}

class C
{
    int x;

    // CHECK-DAG: ![[C:[0-9]+]] = !DICompositeType({{.*}}identifier: "C18method_declaration1C"
    // CHECK-DAG: distinct !DISubprogram(name: "{{[^"]*}}classMethod", {{.*}}scope: ![[C]],{{.*}} DISPFlagDefinition{{.*}} declaration: ![[C_DECL:[0-9]+]]
    // CHECK-DAG: ![[C_DECL]] = distinct !DISubprogram(name: "{{[^"]*}}classMethod", {{.*}}scope: ![[C]],
    int classMethod() { return x; }
}
