/*
https://github.com/ldc-developers/ldc/issues/3557

DISABLED: win32 win64 linux32
REQUIRED_ARGS: -m64
EXTRA_CPP_SOURCES: test3557.cpp
CXXFLAGS: -std=c++11
*/

align(16) struct S16
{
    long value;
}

align(16) struct Pair16
{
    long first;
    long second;
}

align(32) struct S32
{
    long value;
}

version (X86_64)
{
    extern(C) int cppAcceptS16_5(int, int, int, int, int, S16, S16, int);
    extern(C) int cppAcceptS16_6(int, int, int, int, int, int, S16, S16, int);
    extern(C) int cppAcceptPair16_7(int, int, int, int, int, int, int, Pair16, int);
    extern(C) int cppAcceptS32_6(int, int, int, int, int, int, S32, S32, int);

    extern(C) int cppCallD_S16_6();
    extern(C) int cppCallD_Pair16_7();
    extern(C) int cppCallD_S32_6();

    extern(C) int ldc3557AcceptS16_6(int a, int b, int c, int d, int e, int f,
                                     S16 x, S16 y, int tail)
    {
        return a == 1 && b == 2 && c == 3 && d == 4 && e == 5 && f == 6 &&
            x.value == 7 && y.value == 10 && tail == 99 ? 0 : 1;
    }

    extern(C) int ldc3557AcceptPair16_7(int a, int b, int c, int d, int e, int f,
                                        int g, Pair16 value, int tail)
    {
        return a == 1 && b == 2 && c == 3 && d == 4 && e == 5 && f == 6 &&
            g == 7 && value.first == 17 && value.second == 18 && tail == 99 ? 0 : 1;
    }

    extern(C) int ldc3557AcceptS32_6(int a, int b, int c, int d, int e, int f,
                                     S32 x, S32 y, int tail)
    {
        return a == 1 && b == 2 && c == 3 && d == 4 && e == 5 && f == 6 &&
            x.value == 7 && y.value == 10 && tail == 99 ? 0 : 1;
    }

    int main()
    {
        int failures;
        // One free GP register: the first S16 fits, and the second goes to the stack.
        if (cppAcceptS16_5(1, 2, 3, 4, 5, S16(7), S16(10), 99))
            failures |= 1;
        // Six integers exhaust the GP registers before the two padded S16 values.
        if (cppAcceptS16_6(1, 2, 3, 4, 5, 6, S16(7), S16(10), 99))
            failures |= 2;
        // A 16-byte payload after a stack integer isolates aggregate alignment from tail padding.
        if (cppAcceptPair16_7(1, 2, 3, 4, 5, 6, 7, Pair16(17, 18), 99))
            failures |= 4;
        // LDC #3557 reports this 32-byte-aligned counterpart as working.
        if (cppAcceptS32_6(1, 2, 3, 4, 5, 6, S32(7), S32(10), 99))
            failures |= 8;
        // Repeat representative cases with C++ as caller and D as callee.
        if (cppCallD_S16_6())
            failures |= 16;
        if (cppCallD_Pair16_7())
            failures |= 32;
        if (cppCallD_S32_6())
            failures |= 64;
        return failures;
    }
}
else
{
    // Keep the C++ fixture linkable on targets where this SysV x86-64 test is skipped.
    extern(C) int ldc3557AcceptS16_6(int, int, int, int, int, int, S16, S16, int)
    {
        return 0;
    }

    extern(C) int ldc3557AcceptPair16_7(int, int, int, int, int, int, int, Pair16, int)
    {
        return 0;
    }

    extern(C) int ldc3557AcceptS32_6(int, int, int, int, int, int, S32, S32, int)
    {
        return 0;
    }

    int main() { return 0; }
}
