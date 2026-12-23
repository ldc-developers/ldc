// A nested function returning the result variable of the enclosing function's
// out contract needs to copy it to its own return value.

// RUN: %ldc -run %s

struct S {
    int[16] data; // large enough to be returned via sret
}

__gshared S global = S(123);

bool check(lazy S s) {
    return s.data[0] == 123;
}

S byValue() out (r; check(r)) {
    return global;
}

S nrvo() out (r; check(r)) {
    S s = global;
    return s;
}

ref S byRef() out (r; check(r)) {
    return global;
}

void main() {
    assert(byValue().data[0] == 123);
    assert(nrvo().data[0] == 123);
    assert(byRef().data[0] == 123);
}
