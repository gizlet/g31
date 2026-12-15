/* Probe the packaged ICD directly. No system Vulkan loader, native window,
 * display connection, render node or synthetic physical device is needed. */
#define _GNU_SOURCE
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum {
    SURFACE = 1, DISPLAY = 2, DIRECT = 4, DRM = 8,
    WAYLAND = 16, XCB = 32, XLIB = 64
};

/* The platform-specific headers also require X and Wayland development
 * headers. Their extension names and revisions are part of the public ABI. */
static const struct extension {
    unsigned bit;
    const char *name;
    uint32_t version;
} extensions[] = {
    {SURFACE, VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_SURFACE_SPEC_VERSION},
    {DISPLAY, VK_KHR_DISPLAY_EXTENSION_NAME, VK_KHR_DISPLAY_SPEC_VERSION},
    {DIRECT, VK_EXT_DIRECT_MODE_DISPLAY_EXTENSION_NAME, VK_EXT_DIRECT_MODE_DISPLAY_SPEC_VERSION},
    {DRM, VK_EXT_ACQUIRE_DRM_DISPLAY_EXTENSION_NAME, VK_EXT_ACQUIRE_DRM_DISPLAY_SPEC_VERSION},
    {WAYLAND, "VK_KHR_wayland_surface", 6},
    {XCB, "VK_KHR_xcb_surface", 6},
    {XLIB, "VK_KHR_xlib_surface", 6},
};
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

static const struct command {
    unsigned bit;
    int physical;
    const char *name;
} commands[] = {
    {SURFACE, 0, "vkDestroySurfaceKHR"},
    {SURFACE, 1, "vkGetPhysicalDeviceSurfaceSupportKHR"},
    {SURFACE, 1, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"},
    {SURFACE, 1, "vkGetPhysicalDeviceSurfaceFormatsKHR"},
    {SURFACE, 1, "vkGetPhysicalDeviceSurfacePresentModesKHR"},
    {DISPLAY, 0, "vkCreateDisplayPlaneSurfaceKHR"},
    {DISPLAY, 1, "vkGetPhysicalDeviceDisplayPropertiesKHR"},
    {DISPLAY, 1, "vkGetPhysicalDeviceDisplayPlanePropertiesKHR"},
    {DISPLAY, 1, "vkGetDisplayPlaneSupportedDisplaysKHR"},
    {DISPLAY, 1, "vkGetDisplayModePropertiesKHR"},
    {DISPLAY, 1, "vkCreateDisplayModeKHR"},
    {DISPLAY, 1, "vkGetDisplayPlaneCapabilitiesKHR"},
    {DIRECT, 1, "vkReleaseDisplayEXT"},
    {DRM, 1, "vkAcquireDrmDisplayEXT"},
    {DRM, 1, "vkGetDrmDisplayEXT"},
    {WAYLAND, 0, "vkCreateWaylandSurfaceKHR"},
    {WAYLAND, 1, "vkGetPhysicalDeviceWaylandPresentationSupportKHR"},
    {XCB, 0, "vkCreateXcbSurfaceKHR"},
    {XCB, 1, "vkGetPhysicalDeviceXcbPresentationSupportKHR"},
    {XLIB, 0, "vkCreateXlibSurfaceKHR"},
    {XLIB, 1, "vkGetPhysicalDeviceXlibPresentationSupportKHR"},
    {0, 0, "vkCreateHeadlessSurfaceEXT"},
    {0, 0, "vkGetPhysicalDeviceSurfaceCapabilities2KHR"},
    {0, 0, "vkCreateSwapchainKHR"},
    {0, 0, "vkQueuePresentKHR"},
};

static PFN_vkGetInstanceProcAddr instance_proc, physical_proc;
static PFN_vkCreateInstance create_instance;
static PFN_vkEnumerateInstanceExtensionProperties enumerate;

static void check(int valid, const char *what) {
    if (!valid) {
        fprintf(stderr, "G31 ICD WSI probe failed: %s\n", what);
        exit(1);
    }
}

/* Load libraries and inspect exported symbols only. Do not call a native
 * connection constructor, including when DISPLAY happens to be set. */
static int available(const char *soname, const char *fallback, const char *const symbols[]) {
    void *lib = dlopen(soname, RTLD_NOW | RTLD_LOCAL);
    if (!lib && fallback) lib = dlopen(fallback, RTLD_NOW | RTLD_LOCAL);
    if (!lib) return 0;
    int found = 1;
    for (size_t i = 0; symbols[i]; ++i)
        if (!dlsym(lib, symbols[i])) found = 0;
    dlclose(lib);
    return found;
}

static unsigned expected_platforms(void) {
    unsigned mask = SURFACE | DISPLAY | DIRECT | DRM;
    /* wayland-sys is built with its libwayland_client_1_23 feature. */
    if (available("libwayland-client.so.0", "libwayland-client.so", (const char *const[]){
            "wl_display_set_max_buffer_size", "wl_display_create_queue",
            "wl_proxy_add_dispatcher", "wl_display_prepare_read_queue", NULL}))
        mask |= WAYLAND;
    if (available("libxcb.so.1", NULL, (const char *const[]){
            "xcb_connect_to_fd", "xcb_disconnect", "xcb_send_request_with_fds64",
            "xcb_register_for_special_xge", "xcb_poll_for_special_event",
            "xcb_unregister_for_special_event", "xcb_prefetch_extension_data",
            "xcb_poll_for_reply64", "xcb_discard_reply64", "xcb_connection_has_error", NULL}) &&
        available("libxcb-present.so.0", NULL, (const char *const[]){"xcb_present_id", NULL}) &&
        available("libxshmfence.so.1", NULL, (const char *const[]){
            "xshmfence_alloc_shm", "xshmfence_map_shm", "xshmfence_query",
            "xshmfence_reset", "xshmfence_unmap_shm", NULL})) {
        mask |= XCB;
        if (available("libX11.so.6", NULL, (const char *const[]){
                "XLockDisplay", "XUnlockDisplay", "XFlush", NULL}) &&
            available("libX11-xcb.so.1", NULL, (const char *const[]){"XGetXCBConnection", NULL}))
            mask |= XLIB;
    }
    return mask;
}

static void inventory(unsigned expected) {
    VkExtensionProperties rows[COUNT(extensions) + 1];
    VkExtensionProperties sentinel;
    memset(&sentinel, 0xa5, sizeof sentinel);
    uint32_t total = UINT32_MAX;
    check(enumerate(NULL, &total, NULL) == VK_SUCCESS && total <= COUNT(extensions),
          "extension count");
    if (total) {
        uint32_t limited = total - 1;
        rows[limited] = sentinel;
        check(enumerate(NULL, &limited, rows) == VK_INCOMPLETE && limited == total - 1 &&
              !memcmp(&rows[limited], &sentinel, sizeof sentinel), "truncated extension array");
    }
    uint32_t n = COUNT(rows);
    rows[total] = sentinel;
    check(enumerate(NULL, &n, rows) == VK_SUCCESS && n == total &&
          !memcmp(&rows[n], &sentinel, sizeof sentinel), "extension array bounds");
    unsigned actual = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const char *name = rows[i].extensionName;
        check(memchr(name, 0, VK_MAX_EXTENSION_NAME_SIZE) != NULL, "unterminated extension");
        size_t j = 0;
        while (j < COUNT(extensions) && strcmp(name, extensions[j].name)) ++j;
        check(j < COUNT(extensions), name);
        check(!(actual & extensions[j].bit) && rows[i].specVersion == extensions[j].version, name);
        actual |= extensions[j].bit;
    }
    for (size_t i = 0; i < COUNT(extensions); ++i)
        check(((actual ^ expected) & extensions[i].bit) == 0, extensions[i].name);
}

static VkInstance make(unsigned mask, int success) {
    const char *names[COUNT(extensions)];
    uint32_t n = 0;
    for (size_t i = 0; i < COUNT(extensions); ++i)
        if (extensions[i].bit & mask) names[n++] = extensions[i].name;
    VkInstanceCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .enabledExtensionCount = n,
        .ppEnabledExtensionNames = n ? names : NULL,
    };
    VkInstance instance = VK_NULL_HANDLE;
    check(!getenv("G31_RENDER_NODE"), "render node present at instance creation");
    VkResult result = create_instance(&info, NULL, &instance);
    if (success)
        check(result == VK_SUCCESS && instance != VK_NULL_HANDLE, "create enabled instance");
    else
        check(result == VK_ERROR_EXTENSION_NOT_PRESENT && instance == VK_NULL_HANDLE,
              "accepted missing extension or dependency");
    return instance;
}

static void dispatch(VkInstance instance, unsigned enabled) {
    PFN_vkEnumeratePhysicalDevices devices = (PFN_vkEnumeratePhysicalDevices)
        instance_proc(instance, "vkEnumeratePhysicalDevices");
    check(devices && !physical_proc(instance, "vkEnumeratePhysicalDevices"), "instance dispatch");
    check(instance_proc(instance, "vkGetDeviceProcAddr") &&
          !physical_proc(instance, "vkGetDeviceProcAddr"), "device proc resolver scope");
    check(physical_proc(instance, "vkGetPhysicalDeviceProperties") &&
          instance_proc(instance, "vkGetPhysicalDeviceProperties"), "physical dispatch");
    uint32_t n = UINT32_MAX;
    check(devices(instance, &n, NULL) == VK_SUCCESS && n == 0, "unexpected physical device");
    VkPhysicalDevice untouched = VK_NULL_HANDLE;
    n = 1;
    check(devices(instance, &n, &untouched) == VK_SUCCESS && !n && untouched == VK_NULL_HANDLE,
          "nonempty device array");
    for (size_t i = 0; i < COUNT(commands); ++i) {
        const struct command *p = &commands[i];
        int visible = (p->bit & enabled) != 0;
        check((instance_proc(instance, p->name) != NULL) == visible, p->name);
        check((physical_proc(instance, p->name) != NULL) == (visible && p->physical), p->name);
    }
}

static void close_instance(VkInstance instance) {
    PFN_vkDestroyInstance destroy = (PFN_vkDestroyInstance)instance_proc(instance,"vkDestroyInstance");
    check(destroy && !physical_proc(instance,"vkDestroyInstance"), "destroy instance scope");
    destroy(instance, NULL);
}

int main(int argc, char **argv) {
    int base = argc == 3 && !strcmp(argv[2], "--base");
    if ((argc != 2 && !base) || !strchr(argv[1], '/')) {
        fprintf(stderr, "usage: wsi_loader PATH/TO/libvulkan_g31.so [--base]\n");
        return 64;
    }
    check(!unsetenv("G31_RENDER_NODE") && !unsetenv("G31_DIAGNOSTIC") &&
          !unsetenv("DISPLAY") && !unsetenv("WAYLAND_DISPLAY") && !unsetenv("WAYLAND_SOCKET"),
          "isolate graphics environment");
    void *icd = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!icd) {
        fprintf(stderr, "could not load ICD: %s\n", dlerror());
        return 1;
    }
    void *entry = dlsym(icd, "vk_icdGetInstanceProcAddr");
    Dl_info owner;
    struct stat expected, loaded;
    check(entry && dladdr(entry, &owner) && owner.dli_fname && !stat(argv[1], &expected) &&
          !stat(owner.dli_fname, &loaded) && expected.st_dev == loaded.st_dev &&
          expected.st_ino == loaded.st_ino, "ICD entry point owner");
    instance_proc = (PFN_vkGetInstanceProcAddr)entry;
    physical_proc = (PFN_vkGetInstanceProcAddr)dlsym(icd, "vk_icdGetPhysicalDeviceProcAddr");
    check(physical_proc && instance_proc(VK_NULL_HANDLE, "vk_icdGetPhysicalDeviceProcAddr") ==
          (PFN_vkVoidFunction)physical_proc, "ICD physical resolver");
    typedef VkResult (VKAPI_PTR *Negotiate)(uint32_t *);
    Negotiate negotiate = (Negotiate)dlsym(icd, "vk_icdNegotiateLoaderICDInterfaceVersion");
    uint32_t version = 7;
    check(negotiate && negotiate(&version) == VK_SUCCESS && version == 7, "loader interface 7");
    create_instance = (PFN_vkCreateInstance)instance_proc(VK_NULL_HANDLE, "vkCreateInstance");
    enumerate = (PFN_vkEnumerateInstanceExtensionProperties)
        instance_proc(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties");
    check(create_instance && enumerate, "global commands");
    inventory(0);
    VkInstance ordinary = make(0, 1);
    dispatch(ordinary, 0);
    make(SURFACE, 0);

    check(!setenv("G31_DIAGNOSTIC", "1", 1) && !unsetenv("G31_RENDER_NODE"),
          "enable diagnostic without a render node");
    unsigned mask = expected_platforms();
    inventory(mask);
    if (base) check(!(mask & (XCB | XLIB)), "base environment exposes X11 WSI");
    for (size_t i = 0; i < COUNT(commands); ++i) {
        check(!instance_proc(VK_NULL_HANDLE,commands[i].name) &&
              !physical_proc(VK_NULL_HANDLE,commands[i].name), commands[i].name);
    }
    make(DISPLAY, 0);
    make(SURFACE | DIRECT, 0);
    make(SURFACE | DISPLAY | DRM, 0);
    VkInstance all = make(mask, 1);
    for (size_t i = 0; i < COUNT(extensions); ++i) {
        unsigned group = extensions[i].bit | SURFACE;
        if (group & (DIRECT | DRM)) group |= DISPLAY;
        if (group & DRM) group |= DIRECT;
        int supported = (group & mask) == group;
        VkInstance one = make(group, supported);
        if (supported) {
            dispatch(one, group);
            close_instance(one);
        }
    }
    dispatch(ordinary, 0);
    dispatch(all, mask);
    close_instance(ordinary);
    close_instance(all);
    check(!unsetenv("G31_DIAGNOSTIC"), "disable diagnostic");
    inventory(0);
    check(!dlclose(icd), "unload ICD");
    printf("G31 WSI discovery passed, mask %#x, zero physical devices\n", mask);
    return 0;
}
