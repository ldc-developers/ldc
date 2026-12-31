// RUN: %ldc -g -c -od=%t -I%S %S/inputs/method_declaration_input.d %s

import inputs.method_declaration_input;

int use(S s)
{
    auto r = s.get();
    return r.y;
}
