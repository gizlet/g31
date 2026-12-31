// Writes the text of every shader in compute.h into the file KERNELS, with a zero
// behind each. kernels.py runs it on the host. No check passes here.
#include <math.h>
#include <stdint.h>
#include "harness.h"
#include "compute.h"

static FILE *out;

static unsigned kernel(const char *text) {
    fwrite(text, 1, strlen(text) + 1, out);
    return 1;
}
static unsigned storage(unsigned binding, size_t words, const void *data) { return (void)words, (void)data, binding; }
static void use_kernel(unsigned kernel) { (void)kernel; }
static void set_word(unsigned kernel, uint32_t value) { (void)kernel, (void)value; }
static void uniform_buffer(unsigned binding, size_t bytes, const void *data) { (void)binding, (void)bytes, (void)data; }
static void bind_part(unsigned binding, unsigned buffer, size_t at, size_t bytes) { (void)binding, (void)buffer, (void)at, (void)bytes; }
static void bind_none(unsigned binding) { (void)binding; }
static size_t offset_step(void) { return 16; }
static void kernel_image(enum kind kind, int how, unsigned char (*texel)[16][16][4]) { (void)kind, (void)how, (void)texel; }
static void dispatch(int x, int y, int z) { (void)x, (void)y, (void)z; }
static void dispatch_from(unsigned buffer, size_t at) { (void)buffer, (void)at; }
static void change(unsigned buffer, size_t at, size_t bytes, const void *data) { (void)buffer, (void)at, (void)bytes, (void)data; }
static void copy_part(unsigned from, size_t at, unsigned to, size_t to_at, size_t bytes) { (void)from, (void)at, (void)to, (void)to_at, (void)bytes; }
static const uint32_t *look_into(unsigned buffer, size_t first, size_t words) { return (void)buffer, (void)first, (void)words, (void *)0; }
static void look_away(void) {}
static const char *careless(void) { return 0; }

static void with_drawing(int arg) {
    unsigned b[4];
    drawn_buffers(kernel(DRAWN_KERNEL), arg, 0, b);
    kernel(MOVE_KERNEL);
    drawn_squares(0, (int[64]){0});
    (void)moved_square, (void)move_word(0), (void)kernel_draws;
}
static void start(void) { out = fopen(getenv("KERNELS"), "ab"); }
static void end(void) { fclose(out); }

int main(int argc, char **argv) {
    add_kernels();
    add(with_drawing, 0, "drawing");
    return run_checks(argc, argv, start, end) > 1;
}
