// A program linked to schurilu::kernels must not fuse a * b + c into one
// rounding; otherwise its results drift from the Python package's in the
// last bits. Fails if the target's floating-point flags did not apply.
#include <cstdio>

int main() {
    // a * b = 1 - 2^-54 rounds to 1, so a * b + c is 0 when the product is
    // rounded on its own and -2^-54 when it is fused.
    volatile double a = 1.0 + 0x1p-27, b = 1.0 - 0x1p-27, c = -1.0;
    const double r = a * b + c;
    if (r != 0.0) {
        std::fprintf(stderr, "multiply-add was contracted (got %a); build with -ffp-contract=off\n", r);
        return 1;
    }
    std::puts("no contraction: ok");
    return 0;
}
