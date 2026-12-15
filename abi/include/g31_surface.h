#ifndef G31_SURFACE_H
#define G31_SURFACE_H
#include <stdint.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { G31_SURFACE_SLOTS = 3 };
struct g31_surface_info {
    uint64_t generation;
    void *device;
    uint32_t width, height, format, flags;
};
struct g31_surface_slot {
    void *bo, *storage;
    uint32_t stride, offset;
};
struct g31_surface_image {
    uint64_t ticket;
    void *render, *storage;
    uint32_t stride, offset;
};
struct g31_surface_registry {
    uint64_t (*register_surface)(void *surface, void *render, const struct g31_surface_info *info,
                                 const struct g31_surface_slot slots[G31_SURFACE_SLOTS]);
    void (*unregister_surface)(void *surface, uint64_t generation);
    bool (*describe)(void *surface, struct g31_surface_info *out);
    bool (*acquire)(void *surface, uint64_t generation, struct g31_surface_image *out);
    bool (*publish)(void *surface, uint64_t generation, uint64_t ticket);
    bool (*cancel)(void *surface, uint64_t generation, uint64_t ticket);
    void *(*lock_front)(void *surface, uint64_t generation);
    bool (*release)(void *surface, uint64_t generation, void *bo);
    bool (*has_free)(void *surface, uint64_t generation);
    uint64_t (*register_device)(void *key, void *render);
    void (*unregister_device)(void *key, uint64_t generation);
    void *(*pin_device)(void *key, uint64_t generation);
    uint64_t (*device_generation)(void *key);
};
#ifdef __cplusplus
}
#endif
#endif
