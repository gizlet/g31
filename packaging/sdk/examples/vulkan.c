/* cc -std=c11 vulkan.c -o vulkan -lvulkan
 * Without arguments, query the loader only. To let the loader enumerate
 * configured ICDs and physical devices, run ./vulkan --enumerate.
 * Exit 2 means unavailable, 1 means a failed operation, 64 means bad usage.
 */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failure(const char *operation, VkResult result)
{
    fprintf(stderr, "%s returned VkResult %d\n", operation, (int)result);
    if (result == VK_ERROR_INCOMPATIBLE_DRIVER || result == VK_ERROR_INITIALIZATION_FAILED)
        return 2;
    return 1;
}

static int enumerate(VkInstance instance)
{
    /* The device list may change between the count and fill calls. */
    for (unsigned attempt = 0; attempt < 4; ++attempt) {
        uint32_t count = 0;
        VkResult result = vkEnumeratePhysicalDevices(instance, &count, NULL);
        if (result != VK_SUCCESS)
            return failure("vkEnumeratePhysicalDevices", result);
        if (!count) {
            fputs("No Vulkan physical devices exposed by the loader\n", stderr);
            return 2;
        }

        VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
        if (!devices) {
            fputs("Device list allocation failed\n", stderr);
            return 1;
        }
        result = vkEnumeratePhysicalDevices(instance, &count, devices);
        if (result == VK_SUCCESS && count) {
            for (uint32_t i = 0; i < count; ++i) {
                VkPhysicalDeviceProperties props;
                vkGetPhysicalDeviceProperties(devices[i], &props);
                printf("Device %u  %s  vendor 0x%04x  device 0x%04x  type %d\n",
                       (unsigned)i, props.deviceName, (unsigned)props.vendorID,
                       (unsigned)props.deviceID, (int)props.deviceType);
            }
            free(devices);
            return 0;
        }
        free(devices);
        if (result != VK_INCOMPLETE && result != VK_SUCCESS)
            return failure("vkEnumeratePhysicalDevices", result);
    }
    fputs("Vulkan device list did not stabilize\n", stderr);
    return 1;
}

int main(int argc, char **argv)
{
    if (argc == 1) {
        if (!vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance")) {
            fputs("Vulkan loader entry point unavailable\n", stderr);
            return 2;
        }
        puts("Vulkan loader linked. No instance created or devices enumerated.");
        return 0;
    }
    if (argc != 2 || strcmp(argv[1], "--enumerate")) {
        fprintf(stderr, "Usage: %s [--enumerate]\n", argv[0]);
        return 64;
    }

    const VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "Vulkan enumeration example",
        .apiVersion = VK_API_VERSION_1_0,
    };
    const VkInstanceCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkResult result = vkCreateInstance(&info, NULL, &instance);
    if (result != VK_SUCCESS)
        return failure("vkCreateInstance", result);
    int status = enumerate(instance);
    vkDestroyInstance(instance, NULL);
    return status;
}
