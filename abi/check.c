#include "g31_core.h"
_Static_assert(sizeof(struct g31_header) == 16, "g31_header size");
_Static_assert(_Alignof(struct g31_header) == 8, "g31_header alignment");
_Static_assert(sizeof(struct g31_api_v1) == 88, "g31_api_v1 size");
_Static_assert(offsetof(struct g31_api_v1,open) == 16, "ABI prefix");
_Static_assert(offsetof(struct g31_api_v1,transfer) == 72, "transfer call offset");

int main(void) {
    const struct g31_header *h=g31_get_api_v1(1,0,sizeof(struct g31_api_v1),G31_LINEAR|G31_PRIME);
    if (!h || h->major != 1 || h->bytes != sizeof(struct g31_api_v1) ||
        g31_get_api_v1(2,0,16,0) || g31_get_api_v1(1,0,sizeof(struct g31_api_v1)+1,0)) return 1;
    const struct g31_api_v1 *api=(const struct g31_api_v1 *)h;
    if (api->open(-1) || api->create(NULL,1) || api->export_fd(NULL) >= 0) return 2;
    api->close(NULL);
    api->destroy(NULL);
    return 0;
}
