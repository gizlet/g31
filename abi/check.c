#include "g31_core.h"
_Static_assert(sizeof(struct g31_header) == 16, "g31_header size");
_Static_assert(_Alignof(struct g31_header) == 8, "g31_header alignment");
_Static_assert(sizeof(struct g31_api_v1) == 120, "g31_api_v1 size");
_Static_assert(offsetof(struct g31_api_v1,open) == 16, "ABI prefix");
_Static_assert(offsetof(struct g31_api_v1,transfer) == 72, "transfer call offset");
_Static_assert(offsetof(struct g31_api_v1,surfaces) == 88, "surface registry");
_Static_assert(sizeof(struct g31_surface_registry) == 104, "surface callbacks");
_Static_assert(sizeof(struct g31_surface_image) == 32, "surface lease");

int main(void) {
    const struct g31_header *h=g31_get_api_v1(1,0,sizeof(struct g31_api_v1),G31_LINEAR|G31_PRIME);
    if (!h || h->major != 1 || h->bytes != sizeof(struct g31_api_v1) ||
        g31_get_api_v1(2,0,16,0) || g31_get_api_v1(1,0,sizeof(struct g31_api_v1)+1,0)) return 1;
    const struct g31_api_v1 *api=(const struct g31_api_v1 *)h;
    if (api->open(-1) || api->create(NULL,1) || api->export_fd(NULL) >= 0) return 2;
    if (api->surfaces() == NULL || api->surfaces()->has_free(NULL, 0)) return 3;
    if (api->clear_async(NULL, NULL, 1, 1, 64, 0) != NULL || api->fence_status(NULL) >= 0) return 4;
    api->fence_destroy(NULL);
    api->close(NULL);
    api->destroy(NULL);
    return 0;
}
