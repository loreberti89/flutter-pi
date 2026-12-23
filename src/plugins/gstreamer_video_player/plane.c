// SPDX-License-Identifier: MIT
/*
 * Video plane importer
 *
 * Turns decoded video samples into DRM framebuffers that can be scanned out directly on a KMS plane
 * (see window_add_video_layer), without the GPU:
 *  - NV12_128C8 / NV12:SAND128 (Raspberry Pi HEVC decoder): imported as is.
 *  - NV12 / I420 dmabufs (e.g. the Pi 4 H.264 decoder): imported as is.
 *  - NV12 / I420 in normal memory (software decoders, e.g. H.264 on the Pi 5): copied into a dumb buffer.
 */
#include <errno.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include <drm_fourcc.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#include <gst/allocators/gstdmabuf.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include "plugins/gstreamer_video_player.h"
#include "util/logging.h"
#include "util/refcounting.h"
#include "window.h"

#define N_COPY_BUFFERS 4

/// State of a copy buffer. Only the streaming thread takes buffers (FREE -> BUSY) and retires them; the frame release
/// (presenter thread) gives them back.
enum copy_buffer_state {
    kCopyBufferFree,
    kCopyBufferBusy,
    /// Queued or on screen, and of an old size or format: freed when it's given back.
    kCopyBufferRetiredBusy,
};

struct copy_buffer {
    atomic_int state;
    uint32_t handle;
    uint32_t fb_id;
    uint8_t *map;
    size_t size;
    uint32_t pitches[3];
    uint32_t offsets[3];
};

struct plane_importer {
    refcount_t n_refs;
    int drm_fd;

    // Copy buffers for frames that are not in dmabufs. Allocated for one format & size at a time; when it changes,
    // the old ones still in use are retired (see enum copy_buffer_state).
    bool has_copy_buffers;
    GstVideoFormat copy_format;
    int copy_width, copy_height;
    struct copy_buffer *copy_buffers[N_COPY_BUFFERS];

    bool logged_format;
};

struct plane_frame {
    struct plane_importer *importer;
    uint32_t fb_id;
    bool owns_fb;
    GstSample *sample;
    struct copy_buffer *copy_buffer;

    /// Layout of the frame, for screenshots (see read_plane_frame_rgba): size, colorimetry, and NV12 or I420
    /// (NV12 for SAND128).
    GstVideoInfo info;
    bool is_sand;
};

static void free_copy_buffer(int drm_fd, struct copy_buffer *buf) {
    if (buf->fb_id != 0) {
        drmModeRmFB(drm_fd, buf->fb_id);
    }
    if (buf->map != NULL) {
        munmap(buf->map, buf->size);
    }
    if (buf->handle != 0) {
        struct drm_mode_destroy_dumb destroy = { .handle = buf->handle };
        drmIoctl(drm_fd, DRM_IOCTL_MODE_DESTROY_DUMB, &destroy);
    }
    free(buf);
}

/// Drops the current copy buffers: the free ones now, the ones in use when they're given back.
static void free_copy_buffers(struct plane_importer *importer) {
    if (!importer->has_copy_buffers) {
        return;
    }

    for (int i = 0; i < N_COPY_BUFFERS; i++) {
        struct copy_buffer *buf = importer->copy_buffers[i];
        importer->copy_buffers[i] = NULL;
        if (buf == NULL) {
            continue;
        }

        int expected = kCopyBufferBusy;
        if (!atomic_compare_exchange_strong(&buf->state, &expected, kCopyBufferRetiredBusy)) {
            // Free: nobody else can take it (only this thread takes buffers).
            free_copy_buffer(importer->drm_fd, buf);
        }
    }

    importer->has_copy_buffers = false;
}

static void plane_importer_destroy(struct plane_importer *importer) {
    free_copy_buffers(importer);
    free(importer);
}

DEFINE_REF_OPS(plane_importer, n_refs)

struct plane_importer *plane_importer_new(int drm_fd) {
    struct plane_importer *importer;

    importer = calloc(1, sizeof *importer);
    if (importer == NULL) {
        return NULL;
    }

    importer->n_refs = REFCOUNT_INIT_1;
    importer->drm_fd = drm_fd;
    return importer;
}

static void on_release_plane_frame(void *userdata) {
    struct plane_frame *frame = userdata;

    if (frame->owns_fb) {
        drmModeRmFB(frame->importer->drm_fd, frame->fb_id);
    }
    if (frame->copy_buffer != NULL) {
        if (atomic_exchange(&frame->copy_buffer->state, kCopyBufferFree) == kCopyBufferRetiredBusy) {
            free_copy_buffer(frame->importer->drm_fd, frame->copy_buffer);
        }
    }
    if (frame->sample != NULL) {
        gst_sample_unref(frame->sample);
    }
    plane_importer_unref(frame->importer);
    free(frame);
}

static uint32_t add_fb_from_dmabufs(
    struct plane_importer *importer,
    int width,
    int height,
    uint32_t fourcc,
    int n_planes,
    const int fds[3],
    const uint32_t pitches[3],
    const uint32_t offsets[3],
    bool has_modifier,
    uint64_t modifier
) {
    uint32_t handles[4] = { 0 }, fb_pitches[4] = { 0 }, fb_offsets[4] = { 0 };
    uint64_t modifiers[4] = { 0 };
    uint32_t fb_id = 0;
    int ok, n_imported = 0;

    for (int i = 0; i < n_planes; i++) {
        ok = drmPrimeFDToHandle(importer->drm_fd, fds[i], handles + i);
        if (ok < 0) {
            LOG_ERROR("Couldn't import video frame dmabuf. drmPrimeFDToHandle: %s\n", strerror(errno));
            goto close_handles;
        }
        n_imported = i + 1;
        fb_pitches[i] = pitches[i];
        fb_offsets[i] = offsets[i];
        modifiers[i] = modifier;
    }

    if (has_modifier) {
        ok = drmModeAddFB2WithModifiers(
            importer->drm_fd,
            width,
            height,
            fourcc,
            handles,
            fb_pitches,
            fb_offsets,
            modifiers,
            &fb_id,
            DRM_MODE_FB_MODIFIERS
        );
    } else {
        ok = drmModeAddFB2(importer->drm_fd, width, height, fourcc, handles, fb_pitches, fb_offsets, &fb_id, 0);
    }
    if (ok < 0) {
        LOG_ERROR("Couldn't add video frame as DRM framebuffer. drmModeAddFB2: %s\n", strerror(errno));
        fb_id = 0;
    }

close_handles:
    // The framebuffer holds its own references on the buffers, so the GEM handles can be closed right away.
    // Planes in the same dmabuf share a handle, so close each one once.
    for (int i = 0; i < n_imported; i++) {
        bool seen = false;
        for (int j = 0; j < i; j++) {
            seen = seen || handles[j] == handles[i];
        }
        if (!seen) {
            struct drm_gem_close close_args = { .handle = handles[i] };
            drmIoctl(importer->drm_fd, DRM_IOCTL_GEM_CLOSE, &close_args);
        }
    }

    return fb_id;
}

/// Raspberry Pi HEVC decoder output: NV12 in 128 byte wide columns. The plane column heights are given in
/// pitches, with an unparameterized SAND128 modifier (vc4 then uses a separate column height for each plane;
/// the modifier parameter would apply the luma column height to the chroma plane too).
static uint32_t import_sand128(struct plane_importer *importer, GstBuffer *buffer, int width, int height) {
    unsigned n_memories = gst_buffer_n_memory(buffer);
    size_t n_columns = (width + 127) / 128;
    int fds[3] = { 0 };
    uint32_t pitches[3] = { 0 }, offsets[3] = { 0 };

    if (n_memories != 1 && n_memories != 2) {
        return 0;
    }

    for (unsigned i = 0; i < n_memories; i++) {
        GstMemory *memory = gst_buffer_peek_memory(buffer, i);
        if (!gst_is_dmabuf_memory(memory) || memory->size % (n_columns * 128) != 0) {
            return 0;
        }
        fds[i] = gst_dmabuf_memory_get_fd(memory);
        offsets[i] = memory->offset;
        pitches[i] = memory->size / (n_columns * 128);
    }

    if (n_memories == 1) {
        // Luma and chroma share the columns: luma lines, then half as many chroma lines.
        uint32_t column_height = pitches[0];
        if (column_height % 3 != 0) {
            return 0;
        }
        fds[1] = fds[0];
        offsets[1] = offsets[0] + column_height / 3 * 2 * 128;
        pitches[1] = column_height;
    }

    return add_fb_from_dmabufs(importer, width, height, DRM_FORMAT_NV12, 2, fds, pitches, offsets, true, DRM_FORMAT_MOD_BROADCOM_SAND128);
}

/// Linear NV12 / I420 frame in dmabufs (Raspberry Pi 4 H.264 decoder): imported as is, every plane from the dmabuf
/// that holds it. Returns 0 if the frame can't be imported (e.g. a plane not in a dmabuf).
static uint32_t import_linear_dmabuf(struct plane_importer *importer, GstBuffer *buffer, const GstVideoInfo *info, uint32_t fourcc) {
    int n_planes = GST_VIDEO_INFO_N_PLANES(info);
    GstVideoMeta *meta = gst_buffer_get_video_meta(buffer);
    int fds[3] = { 0 };
    uint32_t pitches[3] = { 0 }, offsets[3] = { 0 };

    if (n_planes < 1 || n_planes > 3) {
        return 0;
    }

    for (int p = 0; p < n_planes; p++) {
        gsize plane_offset = meta != NULL ? meta->offset[p] : GST_VIDEO_INFO_PLANE_OFFSET(info, p);
        gint plane_stride = meta != NULL ? meta->stride[p] : GST_VIDEO_INFO_PLANE_STRIDE(info, p);
        guint index, length;
        gsize skip;

        if (!gst_buffer_find_memory(buffer, plane_offset, 1, &index, &length, &skip)) {
            return 0;
        }
        GstMemory *memory = gst_buffer_peek_memory(buffer, index);
        if (!gst_is_dmabuf_memory(memory) || plane_stride <= 0) {
            return 0;
        }
        fds[p] = gst_dmabuf_memory_get_fd(memory);
        offsets[p] = memory->offset + skip;
        pitches[p] = plane_stride;
    }

    return add_fb_from_dmabufs(
        importer,
        GST_VIDEO_INFO_WIDTH(info),
        GST_VIDEO_INFO_HEIGHT(info),
        fourcc,
        n_planes,
        fds,
        pitches,
        offsets,
        false,
        DRM_FORMAT_MOD_LINEAR
    );
}

/// FLUTTERPI_PLANE_COPY_LINEAR=1: copy linear dmabuf frames too (as before 2026-12-16), for comparison and as a way back.
static bool copy_linear_dmabufs(void) {
    static int value = -1;
    if (value < 0) {
        const char *env = getenv("FLUTTERPI_PLANE_COPY_LINEAR");
        value = env != NULL && strcmp(env, "1") == 0;
    }
    return value;
}

static int alloc_copy_buffers(struct plane_importer *importer, const GstVideoInfo *info, uint32_t fourcc) {
    int width = GST_VIDEO_INFO_WIDTH(info), height = GST_VIDEO_INFO_HEIGHT(info);
    int n_planes = GST_VIDEO_INFO_N_PLANES(info);
    uint32_t luma_pitch = (width + 63) & ~63u;

    free_copy_buffers(importer);

    importer->has_copy_buffers = true;
    for (int i = 0; i < N_COPY_BUFFERS; i++) {
        struct copy_buffer *buf = calloc(1, sizeof *buf);
        uint32_t handles[4] = { 0 }, pitches[4] = { 0 }, offsets[4] = { 0 };
        uint32_t offset = 0;

        if (buf == NULL) {
            goto fail;
        }
        atomic_store(&buf->state, kCopyBufferFree);
        importer->copy_buffers[i] = buf;

        // 8 bits per pixel, 2x the height covers the 4:2:0 chroma planes.
        struct drm_mode_create_dumb create = { .width = luma_pitch, .height = height * 2, .bpp = 8 };
        if (drmIoctl(importer->drm_fd, DRM_IOCTL_MODE_CREATE_DUMB, &create) < 0) {
            LOG_ERROR("Couldn't create dumb buffer for video frame copies: %s\n", strerror(errno));
            goto fail;
        }
        buf->handle = create.handle;
        buf->size = create.size;

        struct drm_mode_map_dumb map = { .handle = create.handle };
        if (drmIoctl(importer->drm_fd, DRM_IOCTL_MODE_MAP_DUMB, &map) < 0) {
            goto fail;
        }
        buf->map = mmap(NULL, create.size, PROT_READ | PROT_WRITE, MAP_SHARED, importer->drm_fd, map.offset);
        if (buf->map == MAP_FAILED) {
            buf->map = NULL;
            goto fail;
        }

        for (int p = 0; p < n_planes; p++) {
            buf->pitches[p] = p == 0 || fourcc == DRM_FORMAT_NV12 ? luma_pitch : luma_pitch / 2;
            buf->offsets[p] = offset;
            handles[p] = create.handle;
            pitches[p] = buf->pitches[p];
            offsets[p] = offset;
            offset += buf->pitches[p] * GST_VIDEO_INFO_COMP_HEIGHT(info, p);
        }

        if (drmModeAddFB2(importer->drm_fd, width, height, fourcc, handles, pitches, offsets, &buf->fb_id, 0) < 0) {
            LOG_ERROR("Couldn't add video copy buffer as DRM framebuffer: %s\n", strerror(errno));
            buf->fb_id = 0;
            goto fail;
        }

    }

    importer->copy_format = GST_VIDEO_INFO_FORMAT(info);
    importer->copy_width = width;
    importer->copy_height = height;
    return 0;

fail:
    free_copy_buffers(importer);
    return EIO;
}

static struct copy_buffer *copy_frame(struct plane_importer *importer, GstBuffer *buffer, const GstVideoInfo *info, uint32_t fourcc) {
    struct copy_buffer *buf = NULL;
    GstVideoFrame vframe;

    if (!importer->has_copy_buffers || importer->copy_format != GST_VIDEO_INFO_FORMAT(info) ||
        importer->copy_width != GST_VIDEO_INFO_WIDTH(info) || importer->copy_height != GST_VIDEO_INFO_HEIGHT(info)) {
        // New size or format (e.g. the next clip of a timeline): new buffers right away. The old ones still on
        // screen are freed once replaced (waiting for them would never end: the last frame stays on screen until
        // a new one replaces it).
        if (importer->has_copy_buffers) {
            LOG_ERROR_UNPREFIXED("[PLANE] copied video frames now %dx%d %s\n", GST_VIDEO_INFO_WIDTH(info), GST_VIDEO_INFO_HEIGHT(info),
                gst_video_format_to_string(GST_VIDEO_INFO_FORMAT(info)));
        }
        if (alloc_copy_buffers(importer, info, fourcc) != 0) {
            return NULL;
        }
    }

    for (int i = 0; i < N_COPY_BUFFERS; i++) {
        int expected = kCopyBufferFree;
        if (atomic_compare_exchange_strong(&importer->copy_buffers[i]->state, &expected, kCopyBufferBusy)) {
            buf = importer->copy_buffers[i];
            break;
        }
    }
    if (buf == NULL) {
        // All buffers are queued or on screen; drop this frame.
        return NULL;
    }

    if (!gst_video_frame_map(&vframe, info, buffer, GST_MAP_READ)) {
        atomic_store(&buf->state, kCopyBufferFree);
        return NULL;
    }

    for (unsigned p = 0; p < GST_VIDEO_FRAME_N_PLANES(&vframe); p++) {
        const uint8_t *src = GST_VIDEO_FRAME_PLANE_DATA(&vframe, p);
        int src_stride = GST_VIDEO_FRAME_PLANE_STRIDE(&vframe, p);
        int row_bytes = GST_VIDEO_FRAME_COMP_WIDTH(&vframe, p) * GST_VIDEO_FRAME_COMP_PSTRIDE(&vframe, p);
        int rows = GST_VIDEO_FRAME_COMP_HEIGHT(&vframe, p);

        for (int y = 0; y < rows; y++) {
            memcpy(buf->map + buf->offsets[p] + y * buf->pitches[p], src + y * src_stride, row_bytes);
        }
    }

    gst_video_frame_unmap(&vframe);
    return buf;
}

static uint32_t drm_fourcc_for_video_format(GstVideoFormat format) {
    switch (format) {
        case GST_VIDEO_FORMAT_NV12: return DRM_FORMAT_NV12;
        case GST_VIDEO_FORMAT_I420: return DRM_FORMAT_YUV420;
        default: return 0;
    }
}

static enum pixfmt pixfmt_for_drm_fourcc(uint32_t fourcc) {
    return fourcc == DRM_FORMAT_NV12 ? PIXFMT_NV12 : PIXFMT_YUV420;
}

/// Where the 4:2:0 planes of a frame are in memory, for reading single pixels.
struct yuv_planes {
    /// SAND128: 128 byte wide columns; the strides are then the distance between columns.
    bool sand;
    /// NV12 (u is the interleaved UV plane) or I420.
    bool nv12;
    const uint8_t *y, *u, *v;
    size_t y_stride, u_stride, v_stride;
};

static inline const uint8_t *yuv_luma_at(const struct yuv_planes *p, int x, int y) {
    if (p->sand) {
        return p->y + (size_t) (x >> 7) * p->y_stride + (size_t) y * 128 + (x & 127);
    }
    return p->y + (size_t) y * p->y_stride + x;
}

/// Reads Cb, Cr of pixel (x, y).
static inline void yuv_chroma_at(const struct yuv_planes *p, int x, int y, int *cb, int *cr) {
    int cx = x >> 1, cy = y >> 1;
    if (p->sand) {
        int bx = cx * 2;
        const uint8_t *uv = p->u + (size_t) (bx >> 7) * p->u_stride + (size_t) cy * 128 + (bx & 127);
        *cb = uv[0];
        *cr = uv[1];
    } else if (p->nv12) {
        const uint8_t *uv = p->u + (size_t) cy * p->u_stride + cx * 2;
        *cb = uv[0];
        *cr = uv[1];
    } else {
        *cb = p->u[(size_t) cy * p->u_stride + cx];
        *cr = p->v[(size_t) cy * p->v_stride + cx];
    }
}

static inline uint8_t clamp_u8(float v) {
    return v <= 0 ? 0 : v >= 255 ? 255 : (uint8_t) (v + 0.5f);
}

/// Nearest-neighbour scale of an area of the frame to RGBA (enough for a preview, and it reads only the pixels
/// it needs: the frame can be in uncached memory).
static void yuv_planes_to_rgba(
    const struct yuv_planes *planes,
    const GstVideoInfo *info,
    double src_x,
    double src_y,
    double src_w,
    double src_h,
    int out_w,
    int out_h,
    uint8_t *rgba_out
) {
    int width = GST_VIDEO_INFO_WIDTH(info), height = GST_VIDEO_INFO_HEIGHT(info);
    bool bt601 = GST_VIDEO_INFO_COLORIMETRY(info).matrix == GST_VIDEO_COLOR_MATRIX_BT601;
    bool full_range = GST_VIDEO_INFO_COLORIMETRY(info).range == GST_VIDEO_COLOR_RANGE_0_255;
    float kr = bt601 ? 1.402f : 1.5748f, kgb = bt601 ? 0.344136f : 0.1873f, kgr = bt601 ? 0.714136f : 0.4681f,
          kb = bt601 ? 1.772f : 1.8556f;
    float ys = full_range ? 1.0f : 255.0f / 219.0f, yo = full_range ? 0 : 16, cs = full_range ? 1.0f : 255.0f / 224.0f;
    int *xs = malloc(sizeof(int) * out_w);

    if (xs == NULL) {
        memset(rgba_out, 0, (size_t) out_w * out_h * 4);
        return;
    }
    for (int ox = 0; ox < out_w; ox++) {
        int x = (int) (src_x + (ox + 0.5) * src_w / out_w);
        xs[ox] = x < 0 ? 0 : x >= width ? width - 1 : x;
    }

    for (int oy = 0; oy < out_h; oy++) {
        int y = (int) (src_y + (oy + 0.5) * src_h / out_h);
        y = y < 0 ? 0 : y >= height ? height - 1 : y;
        uint8_t *out = rgba_out + (size_t) oy * out_w * 4;

        for (int ox = 0; ox < out_w; ox++) {
            int cb, cr;
            float l = (*yuv_luma_at(planes, xs[ox], y) - yo) * ys;
            yuv_chroma_at(planes, xs[ox], y, &cb, &cr);
            float u = (cb - 128) * cs, v = (cr - 128) * cs;

            out[0] = clamp_u8(l + kr * v);
            out[1] = clamp_u8(l - kgb * u - kgr * v);
            out[2] = clamp_u8(l + kb * u);
            out[3] = 255;
            out += 4;
        }
    }
    free(xs);
}

/// window_video_frame.read_rgba of the plane frames.
static int read_plane_frame_rgba(void *userdata, double src_x, double src_y, double src_w, double src_h, int out_w, int out_h, uint8_t *rgba_out) {
    struct plane_frame *frame = userdata;
    const GstVideoInfo *info = &frame->info;
    struct yuv_planes planes = { .nv12 = GST_VIDEO_INFO_FORMAT(info) == GST_VIDEO_FORMAT_NV12 };

    if (frame->copy_buffer != NULL) {
        // Copied into a dumb buffer (see copy_frame): the copy is read, the decoder buffer is gone.
        struct copy_buffer *buf = frame->copy_buffer;
        planes.y = buf->map + buf->offsets[0];
        planes.y_stride = buf->pitches[0];
        planes.u = buf->map + buf->offsets[1];
        planes.u_stride = buf->pitches[1];
        if (!planes.nv12) {
            planes.v = buf->map + buf->offsets[2];
            planes.v_stride = buf->pitches[2];
        }
        yuv_planes_to_rgba(&planes, info, src_x, src_y, src_w, src_h, out_w, out_h, rgba_out);
        return 0;
    }

    if (frame->sample == NULL) {
        return EINVAL;
    }
    GstBuffer *buffer = gst_sample_get_buffer(frame->sample);

    if (frame->is_sand) {
        // As in import_sand128: one memory per plane, or luma and chroma lines in the same columns.
        unsigned n_memories = gst_buffer_n_memory(buffer);
        size_t n_columns = (GST_VIDEO_INFO_WIDTH(info) + 127) / 128;
        GstMapInfo maps[2];
        unsigned n_mapped = 0;
        int ok = 0;

        if (n_memories != 1 && n_memories != 2) {
            return ENOTSUP;
        }
        for (; n_mapped < n_memories; n_mapped++) {
            if (!gst_memory_map(gst_buffer_peek_memory(buffer, n_mapped), &maps[n_mapped], GST_MAP_READ)) {
                ok = EIO;
                goto out_unmap_sand;
            }
        }

        planes.sand = true;
        planes.nv12 = true;
        planes.y = maps[0].data;
        planes.y_stride = maps[0].size / n_columns;
        if (n_memories == 2) {
            planes.u = maps[1].data;
            planes.u_stride = maps[1].size / n_columns;
        } else {
            size_t column_height = maps[0].size / (n_columns * 128);
            planes.u = maps[0].data + column_height / 3 * 2 * 128;
            planes.u_stride = planes.y_stride;
        }
        yuv_planes_to_rgba(&planes, info, src_x, src_y, src_w, src_h, out_w, out_h, rgba_out);

out_unmap_sand:
        for (unsigned i = 0; i < n_mapped; i++) {
            gst_memory_unmap(gst_buffer_peek_memory(buffer, i), &maps[i]);
        }
        return ok;
    }

    // Linear NV12 / I420, in dmabufs or normal memory: mapped plane by plane (with the video meta, if any).
    GstVideoFrame vframe;
    if (!gst_video_frame_map(&vframe, (GstVideoInfo *) info, buffer, GST_MAP_READ)) {
        return EIO;
    }
    planes.y = GST_VIDEO_FRAME_PLANE_DATA(&vframe, 0);
    planes.y_stride = GST_VIDEO_FRAME_PLANE_STRIDE(&vframe, 0);
    planes.u = GST_VIDEO_FRAME_PLANE_DATA(&vframe, 1);
    planes.u_stride = GST_VIDEO_FRAME_PLANE_STRIDE(&vframe, 1);
    if (!planes.nv12) {
        planes.v = GST_VIDEO_FRAME_PLANE_DATA(&vframe, 2);
        planes.v_stride = GST_VIDEO_FRAME_PLANE_STRIDE(&vframe, 2);
    }
    yuv_planes_to_rgba(&planes, info, src_x, src_y, src_w, src_h, out_w, out_h, rgba_out);
    gst_video_frame_unmap(&vframe);
    return 0;
}

int plane_importer_import(struct plane_importer *importer, GstSample *sample, struct window_video_frame *frame_out) {
    struct plane_frame *frame;
    GstVideoInfo info;
    GstBuffer *buffer;
    GstCaps *caps;
    uint32_t fourcc, fb_id;
    uint64_t drm_modifier;
    bool is_sand, is_dmabuf, has_modifier;
    struct copy_buffer *copy_buffer;
    const char *path;

    buffer = gst_sample_get_buffer(sample);
    caps = gst_sample_get_caps(sample);
    if (buffer == NULL || caps == NULL || gst_buffer_n_memory(buffer) == 0) {
        return EINVAL;
    }

    fourcc = 0;
    drm_modifier = DRM_FORMAT_MOD_LINEAR;
    if (gst_video_is_dma_drm_caps(caps)) {
        GstVideoInfoDmaDrm drm_info;

        if (!gst_video_info_dma_drm_from_caps(&drm_info, caps)) {
            return EINVAL;
        }

        fourcc = drm_info.drm_fourcc;
        drm_modifier = drm_info.drm_modifier;
        if (!gst_video_info_dma_drm_to_video_info(&drm_info, &info)) {
            // e.g. NV12:SAND128, which has no GstVideoFormat equivalent. Only the size is needed then.
            gst_video_info_set_format(&info, GST_VIDEO_FORMAT_NV12, drm_info.vinfo.width, drm_info.vinfo.height);
        }
    } else if (!gst_video_info_from_caps(&info, caps)) {
        return EINVAL;
    }

    is_sand = GST_VIDEO_INFO_FORMAT(&info) == gst_video_format_from_string("NV12_128C8") ||
              (fourcc == DRM_FORMAT_NV12 && fourcc_mod_broadcom_mod(drm_modifier) == DRM_FORMAT_MOD_BROADCOM_SAND128);
    is_dmabuf = gst_is_dmabuf_memory(gst_buffer_peek_memory(buffer, 0));
    if (!is_sand && fourcc == 0) {
        fourcc = drm_fourcc_for_video_format(GST_VIDEO_INFO_FORMAT(&info));
    }
    if (!is_sand && (fourcc != DRM_FORMAT_NV12 && fourcc != DRM_FORMAT_YUV420)) {
        LOG_ERROR("Video format %s can't be shown on a plane.\n", gst_video_format_to_string(GST_VIDEO_INFO_FORMAT(&info)));
        return ENOTSUP;
    }
    if (!is_sand && drm_modifier != DRM_FORMAT_MOD_LINEAR) {
        LOG_ERROR("Video frame modifier 0x%" PRIx64 " can't be shown on a plane.\n", drm_modifier);
        return ENOTSUP;
    }

    copy_buffer = NULL;
    has_modifier = false;
    if (is_sand && is_dmabuf) {
        fb_id = import_sand128(importer, buffer, GST_VIDEO_INFO_WIDTH(&info), GST_VIDEO_INFO_HEIGHT(&info));
        fourcc = DRM_FORMAT_NV12;
        has_modifier = true;
        path = "SAND128 dmabuf";
    } else if (is_sand) {
        LOG_ERROR("SAND128 video frame is not in a dmabuf.\n");
        return ENOTSUP;
    } else if (is_dmabuf && !copy_linear_dmabufs() && (fb_id = import_linear_dmabuf(importer, buffer, &info, fourcc)) != 0) {
        // Raspberry Pi 4 H.264 decoder (bcm2835-codec): shown as is, the decoder buffer stays held until replaced
        // on screen. These frames used to be copied, because the decoder hung when stopped while one of its buffers
        // wasn't back; the cause turned out to be the WebKit processes inheriting the decoder's file descriptors
        // (fixed with fds_set_cloexec, see util/cloexec.h).
        path = "linear dmabuf";
    } else {
        // Frames in normal memory (software decoders, e.g. H.264 on the Pi 5), or linear dmabufs that couldn't be
        // imported: copied into a dumb buffer.
        copy_buffer = copy_frame(importer, buffer, &info, fourcc);
        if (copy_buffer == NULL) {
            // No free buffer right now (or out of memory): skip this frame.
            return EAGAIN;
        }
        fb_id = copy_buffer->fb_id;
        path = "copy";
    }

    if (fb_id == 0) {
        return EIO;
    }

    if (!importer->logged_format) {
        importer->logged_format = true;
        LOG_ERROR_UNPREFIXED(
            "[PLANE] video frames: %dx%d %s, %s\n",
            GST_VIDEO_INFO_WIDTH(&info),
            GST_VIDEO_INFO_HEIGHT(&info),
            is_sand ? "NV12_128C8" : gst_video_format_to_string(GST_VIDEO_INFO_FORMAT(&info)),
            path
        );
    }

    frame = malloc(sizeof *frame);
    if (frame == NULL) {
        if (copy_buffer != NULL) {
            atomic_store(&copy_buffer->state, kCopyBufferFree);
        } else {
            drmModeRmFB(importer->drm_fd, fb_id);
        }
        return ENOMEM;
    }

    frame->importer = plane_importer_ref(importer);
    frame->fb_id = fb_id;
    frame->owns_fb = copy_buffer == NULL;
    frame->copy_buffer = copy_buffer;
    // A copied frame doesn't need the decoder buffer anymore.
    frame->sample = copy_buffer == NULL ? gst_sample_ref(sample) : NULL;
    frame->info = info;
    frame->is_sand = is_sand;

    int32_t src_x = 0, src_y = 0, src_w = GST_VIDEO_INFO_WIDTH(&info), src_h = GST_VIDEO_INFO_HEIGHT(&info);
    GstVideoCropMeta *crop = gst_buffer_get_video_crop_meta(buffer);
    if (crop != NULL) {
        src_x = crop->x;
        src_y = crop->y;
        src_w = crop->width;
        src_h = crop->height;
    }

    *frame_out = (struct window_video_frame){
        .drm_fb_id = fb_id,
        .format = pixfmt_for_drm_fourcc(fourcc),
        .has_modifier = has_modifier,
        .modifier = has_modifier ? DRM_FORMAT_MOD_BROADCOM_SAND128 : DRM_FORMAT_MOD_LINEAR,
        .src_x = src_x,
        .src_y = src_y,
        .src_w = src_w,
        .src_h = src_h,
        .release = on_release_plane_frame,
        .userdata = frame,
        .read_rgba = read_plane_frame_rgba,
    };
    return 0;
}
