module inputs.method_declaration_input;

struct S
{
    int x;
    auto get() { static struct R { int y; } return R(x); }
}
