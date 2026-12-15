/* Compile against the pinned Wayland 1.26.0 egl/wayland-egl-backend.h. */
#include <stddef.h>
#include <wayland-egl-backend.h>
_Static_assert(WL_EGL_WINDOW_VERSION == 3, "wl_egl_window ABI generation");
_Static_assert(sizeof(struct wl_egl_window) == 64, "wl_egl_window LP64");
#define AT(field, n) _Static_assert(offsetof(struct wl_egl_window, field) == n, #field)
AT(version,0);
AT(width,8);
AT(height,12);
AT(dx,16);
AT(dy,20);
AT(attached_width,24);
AT(attached_height,28);
AT(driver_private,32);
AT(resize_callback,40);
AT(destroy_window_callback,48);
AT(surface,56);
