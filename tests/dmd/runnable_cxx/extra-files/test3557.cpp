// See test3557.d. Only the SysV x86-64 calling convention is tested.
#if defined(__x86_64__) && !defined(_WIN32)

// D `long` is always 64 bits.
struct alignas(16) S16 {
  long long value;
};

struct alignas(16) Pair16 {
  long long first;
  long long second;
};

struct alignas(32) S32 {
  long long value;
};

extern "C" int ldc3557AcceptS16_6(int, int, int, int, int, int, S16, S16, int);
extern "C" int ldc3557AcceptPair16_7(int, int, int, int, int, int, int, Pair16,
                                     int);
extern "C" int ldc3557AcceptS32_6(int, int, int, int, int, int, S32, S32, int);

extern "C" int cppAcceptS16_5(int a, int b, int c, int d, int e, S16 x, S16 y,
                              int tail) {
  return (a == 1 && b == 2 && c == 3 && d == 4 && e == 5 && x.value == 7 &&
          y.value == 10 && tail == 99)
             ? 0
             : 1;
}

extern "C" int cppAcceptS16_6(int a, int b, int c, int d, int e, int f, S16 x,
                              S16 y, int tail) {
  return (a == 1 && b == 2 && c == 3 && d == 4 && e == 5 && f == 6 &&
          x.value == 7 && y.value == 10 && tail == 99)
             ? 0
             : 1;
}

extern "C" int cppAcceptPair16_7(int a, int b, int c, int d, int e, int f,
                                 int g, Pair16 value, int tail) {
  return (a == 1 && b == 2 && c == 3 && d == 4 && e == 5 && f == 6 && g == 7 &&
          value.first == 17 && value.second == 18 && tail == 99)
             ? 0
             : 1;
}

extern "C" int cppAcceptS32_6(int a, int b, int c, int d, int e, int f, S32 x,
                              S32 y, int tail) {
  return (a == 1 && b == 2 && c == 3 && d == 4 && e == 5 && f == 6 &&
          x.value == 7 && y.value == 10 && tail == 99)
             ? 0
             : 1;
}

extern "C" int cppCallD_S16_6() {
  return ldc3557AcceptS16_6(1, 2, 3, 4, 5, 6, S16{7}, S16{10}, 99);
}

extern "C" int cppCallD_Pair16_7() {
  return ldc3557AcceptPair16_7(1, 2, 3, 4, 5, 6, 7, Pair16{17, 18}, 99);
}

extern "C" int cppCallD_S32_6() {
  return ldc3557AcceptS32_6(1, 2, 3, 4, 5, 6, S32{7}, S32{10}, 99);
}

#endif
