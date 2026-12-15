/* Compile for LP64 Linux against headers_install or the pinned raw v7.1.2
 * include/uapi files. No GPU or DRM privileges required. */
#include <stddef.h>
#ifndef __user
#define __user
#endif
#include <drm/panfrost_drm.h>
#include <linux/sync_file.h>
#include <linux/dma-buf.h>
#define CHECK(x) _Static_assert((x), #x)
#define AT(tag, field, expected) CHECK(offsetof(struct tag, field) == expected)
CHECK(sizeof(void *) == 8);
CHECK(DRM_IOCTL_VERSION == 0xc0406400);
CHECK(DRM_IOCTL_GET_CAP == 0xc010640c);
CHECK(DRM_IOCTL_GEM_CLOSE == 0x40086409);
CHECK(DRM_IOCTL_PRIME_HANDLE_TO_FD == 0xc00c642d);
CHECK(DRM_IOCTL_PRIME_FD_TO_HANDLE == 0xc00c642e);
CHECK(DRM_IOCTL_PANFROST_SUBMIT == 0x40306440);
CHECK(DRM_IOCTL_PANFROST_WAIT_BO == 0x40106441);
CHECK(DRM_IOCTL_PANFROST_CREATE_BO == 0xc0186442);
CHECK(DRM_IOCTL_PANFROST_MMAP_BO == 0xc0106443);
CHECK(DRM_IOCTL_PANFROST_GET_PARAM == 0xc0106444);
CHECK(DRM_IOCTL_PANFROST_GET_BO_OFFSET == 0xc0106445);
CHECK(DRM_IOCTL_PANFROST_SYNC_BO == 0xc010644c);
CHECK(DRM_IOCTL_PANFROST_QUERY_BO_INFO == 0xc010644d);
CHECK(DRM_IOCTL_SYNCOBJ_CREATE == 0xc00864bf);
CHECK(DRM_IOCTL_SYNCOBJ_DESTROY == 0xc00864c0);
CHECK(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD == 0xc01864c1);
CHECK(DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE == 0xc01864c2);
CHECK(DRM_IOCTL_SYNCOBJ_WAIT == 0xc02864c3);
CHECK(SYNC_IOC_FILE_INFO == 0xc0383e04);
CHECK(DMA_BUF_IOCTL_SYNC == 0x40086200);
CHECK(DRM_IOCTL_MODE_CREATE_DUMB == 0xc02064b2);
CHECK(DRM_IOCTL_MODE_DESTROY_DUMB == 0xc00464b4);
CHECK(DRM_IOCTL_MODE_PAGE_FLIP == 0xc01864b0);
CHECK(DRM_PANFROST_PARAM_GPU_PROD_ID == 0);
CHECK(DRM_PANFROST_PARAM_GPU_REVISION == 1);
CHECK(DRM_PANFROST_PARAM_SHADER_PRESENT == 2);
CHECK(DRM_PANFROST_PARAM_JS_PRESENT == 7);
CHECK(DRM_PANFROST_PARAM_TILER_FEATURES == 10);
CHECK(DRM_PANFROST_PARAM_THREAD_MAX_WORKGROUP_SZ == 15);
CHECK(DRM_PANFROST_PARAM_TEXTURE_FEATURES0 == 18);
CHECK(DRM_PANFROST_PARAM_JS_FEATURES0 == 22);
CHECK(DRM_PANFROST_PARAM_THREAD_TLS_ALLOC == 39);
CHECK(DRM_PANFROST_PARAM_SYSTEM_TIMESTAMP == 41);
CHECK(DRM_PANFROST_PARAM_SYSTEM_TIMESTAMP_FREQUENCY == 42);
CHECK(DRM_PANFROST_PARAM_SELECTED_COHERENCY == 44);
CHECK(PANFROST_JD_REQ_FS == 1);
CHECK(PANFROST_JD_REQ_CYCLE_COUNT == 2);
CHECK(PANFROST_BO_NOEXEC == 1);
CHECK(PANFROST_BO_HEAP == 2);
CHECK(PANFROST_BO_WB_MMAP == 4);
CHECK(sizeof(struct drm_panfrost_bo_sync_op) == 16);
CHECK(sizeof(struct sync_fence_info) == 80);
CHECK(sizeof(struct drm_event_vblank) == 32);
CHECK(_Alignof(struct drm_panfrost_submit) == 8);
AT(drm_version, name_len, 16);
AT(drm_panfrost_submit, in_syncs, 8);
AT(drm_panfrost_submit, in_sync_count, 16);
AT(drm_panfrost_submit, out_sync, 20);
AT(drm_panfrost_submit, bo_handles, 24);
AT(drm_panfrost_submit, bo_handle_count, 32);
AT(drm_panfrost_submit, requirements, 36);
AT(drm_panfrost_submit, jm_ctx_handle, 40);
AT(drm_panfrost_create_bo, offset, 16);
AT(drm_panfrost_query_bo_info, create_flags, 8);
AT(drm_syncobj_handle, point, 16);
AT(sync_file_info, sync_fence_info, 48);
AT(drm_mode_create_dumb, size, 24);
AT(drm_mode_crtc_page_flip, user_data, 16);
AT(drm_event_vblank, crtc_id, 28);
CHECK(DRM_IOCTL_MODE_GETRESOURCES == 0xc04064a0);
CHECK(DRM_IOCTL_MODE_GETCRTC == 0xc06864a1);
CHECK(DRM_IOCTL_MODE_SETCRTC == 0xc06864a2);
CHECK(DRM_IOCTL_MODE_GETENCODER == 0xc01464a6);
CHECK(DRM_IOCTL_MODE_GETCONNECTOR == 0xc05064a7);
CHECK(sizeof(struct drm_mode_modeinfo) == 68);
AT(drm_mode_crtc, mode, 36);
AT(drm_mode_get_connector, connector_id, 48);
