#ifndef G31_INTEROP_H
#define G31_INTEROP_H
#include <stdbool.h>
#include <stdint.h>
struct g31_plane {
    int32_t fd;
    uint32_t offset, stride, pad;
    uint64_t modifier;
};
struct g31_image_desc {
    uint32_t width, height, format, count;
    uint32_t colorspace, range, horizontal, vertical;
    struct g31_plane planes[4];
};
struct g31_interop {
    int (*render_fd)(void *device);
    void *(*import_image)(void *device, const struct g31_image_desc *image);
    bool (*describe_image)(void *image, struct g31_image_desc *out);
    int (*export_image)(void *image, uint32_t plane);
    bool (*destroy_image)(void *image);
    void *(*create_fence)(void *device, int fd);
    int (*export_fence)(void *fence);
    int (*wait_fence)(void *fence, uint64_t timeout_ns);
    bool (*destroy_fence)(void *fence);
    void *(*tag_linear)(int fd, const struct g31_image_desc *image);
    bool (*untag_linear)(void *key);
};
#endif
