// SPDX-License-Identifier: MIT
/*
 * window object
 *
 * - a window is something where flutter graphics can be presented on.
 *
 * Copyright (c) 2022, Hannes Winkler <hanneswinkler2000@web.de>
 */

#define _GNU_SOURCE
#include "window.h"
#include <stdio.h>
#include <errno.h>
#include <math.h>
#include <stdlib.h>

#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>

#include <flutter_embedder.h>

#include "compositor_ng.h"
#include "cursor.h"
#include "flutter-pi.h"
#include "frame_scheduler.h"
#include "modesetting.h"
#include "render_surface.h"
#include "surface.h"
#include "tracer.h"
#include "util/collection.h"
#include "util/list.h"
#include "util/logging.h"
#include "util/refcounting.h"
#include <time.h>
#include "config.h"

#ifdef HAVE_EGL_GLES2
    #include "egl_gbm_render_surface.h"
    #include "gl_renderer.h"
#endif

#ifdef HAVE_VULKAN
    #include "vk_gbm_render_surface.h"
    #include "vk_renderer.h"
#endif

struct window {
    pthread_mutex_t lock;
    refcount_t n_refs;

    /**
     * @brief Event tracing interface.
     *
     * Used to report timing information to the dart observatory.
     *
     */
    struct tracer *tracer;

    /**
     * @brief Manages the frame scheduling for this window.
     *
     */
    struct frame_scheduler *frame_scheduler;

    /**
     * @brief Refresh rate of the selected video mode / display.
     *
     */
    double refresh_rate;

    /**
     * @brief Flutter device pixel ratio (in the horizontal axis). Number of physical pixels per logical pixel.
     *
     * There are always 38 logical pixels per cm, or 96 per inch. This is roughly equivalent to DPI / 100.
     * A device pixel ratio of 1.0 is roughly a dpi of 96, which is the most common dpi for full-hd desktop displays.
     * To calculate this, the physical dimensions of the display are required. If there are no physical dimensions,
     * this will default to 1.0.
     */
    double pixel_ratio;

    /**
     * @brief Flutter renders at the display size divided by this factor; the display hardware scales its layers up
     * (see kms_window_new). The view and display geometry below are in the scaled down (UI) space. 1 = no scaling.
     */
    double ui_scale;

    /**
     * @brief Whether we have physical screen dimensions and @ref width_mm and @ref height_mm contain usable values.
     *
     */
    bool has_dimensions;

    /**
     * @brief Width, height of the display in millimeters.
     *
     */
    int width_mm, height_mm;

    /**
     * @brief The size of the view, as reported to flutter, in pixels.
     *
     * If no rotation and scaling is applied, this probably equals the display size.
     * For example, if flutter-pi should render at 1/2 the resolution of a full-hd display, this would be
     * 960x540 and the display size 1920x1080.
     */
    struct vec2f view_size;

    /**
     * @brief The actual size of the view on the display, pixels.
     *
     */
    struct vec2f display_size;

    /**
     * @brief The rotation we should apply to the flutter layers to present them on screen.
     */
    drm_plane_transform_t rotation;

    /**
     * @brief The current device orientation and the original (startup) device orientation.
     *
     * @ref original_orientation is kLandscapeLeft for displays that are more wide than high, and kPortraitUp for displays that are
     * more high than wide. Though this can also be anything else theoretically, if the user specifies weird combinations of rotation
     * and orientation via cmdline arguments.
     *
     * @ref orientation should always equal to rotating @ref original_orientation clock-wise by the angle in the @ref rotation field.
     */
    enum device_orientation orientation, original_orientation;

    /**
     * @brief Matrix for transforming display coordinates to view coordinates.
     *
     * For example for transforming pointer events (which are in the display coordinate space) to flutter coordinates.
     * Useful if for example flutter has specified a custom device orientation (for example kPortraitDown), in that case we of course
     * also need to transform the touch coords.
     *
     */
    struct mat3f display_to_view_transform;

    /**
     * @brief Matrix for transforming view coordinates to display coordinates.
     *
     * Can be used as a root surface transform, for fitting the flutter view into the desired display frame.
     *
     * Useful if for example flutter has specified a custom device orientation (for example kPortraitDown),
     * because we need to rotate the flutter view in that case.
     */
    struct mat3f view_to_display_transform;

    /**
     * @brief True if we should use a specific pixel format.
     *
     */
    bool has_forced_pixel_format;

    /**
     * @brief The forced pixel format if @ref has_forced_pixel_format is true.
     *
     */
    enum pixfmt forced_pixel_format;

    /**
     * @brief The current flutter layer composition that should be output on screen.
     *
     */
    struct fl_layer_composition *composition;

    /**
     * @brief KMS-specific fields if this is a KMS window.
     *
     */
    struct {
        struct drmdev *drmdev;
        struct drm_connector *connector;
        struct drm_encoder *encoder;
        struct drm_crtc *crtc;
        drmModeModeInfo *mode;

        bool should_apply_mode;

        const struct pointer_icon *pointer_icon;
        struct cursor_buffer *cursor;

        bool logged_cursor_plane_allocation_failed;
        bool has_cursor_plane;

        /// Video layers (see @ref window_add_video_layer), bottom-most first.
        struct list_head video_layers;

        /// Protects the pending video frames, video_dirty and stop_video_presenter, so that producers can queue
        /// frames while a (blocking) commit holds the window lock. Taken after the window lock, never before.
        pthread_mutex_t video_lock;

        /// True if a video layer changed since the last commit (new frame, geometry, removed layer).
        bool video_dirty;

        /// Commits video changes without waiting for a new flutter frame. Started with the first video layer.
        bool has_video_presenter;
        bool stop_video_presenter;
        pthread_t video_presenter;
        pthread_cond_t video_presenter_cond;

        /// Once the video presenter runs, flutter's compositions are committed by it, together with the video
        /// frames, instead of in a commit of their own: two threads committing in turn would each get only some of
        /// the refreshes. pushed_composition_seq counts the pushed compositions (under the window lock),
        /// committed_composition_seq the ones on screen (under video_lock, signalled by composition_committed_cond).
        uint64_t pushed_composition_seq;
        uint64_t committed_composition_seq;

        /// Number of video frames pushed so far, over all layers. Under video_lock.
        uint64_t video_frame_seq;
        pthread_cond_t composition_committed_cond;
    } kms;

    /**
     * @brief The type of rendering that should be used. (gl, vk)
     *
     */
    enum renderer_type renderer_type;

    /**
     * @brief The OpenGL renderer if OpenGL rendering should be used.
     *
     */
    struct gl_renderer *gl_renderer;

    /**
     * @brief The Vulkan renderer if Vulkan rendering should be used.
     *
     */
    struct vk_renderer *vk_renderer;

    /**
     * @brief Our main render surface, if we have one yet.
     *
     * Otherwise a new one should be created using the render surface interface.
     *
     */
    struct render_surface *render_surface;

#ifdef HAVE_EGL_GLES2
    /**
     * @brief The EGLSurface of this window, if any.
     *
     * Should be EGL_NO_SURFACE if this window is not associated with any EGL surface.
     * This is really just a workaround because flutter doesn't support arbitrary EGL surfaces as render targets right now.
     * (Just one global EGLSurface)
     *
     */
    EGLSurface egl_surface;
#endif

    /**
     * @brief Whether this window currently shows a mouse cursor.
     *
     */
    bool cursor_enabled;

    /**
     * @brief The position of the mouse cursor.
     *
     */
    struct vec2i cursor_pos;

    int (*push_composition)(struct window *window, struct fl_layer_composition *composition);
    struct render_surface *(*get_render_surface)(struct window *window, struct vec2i size);

#ifdef HAVE_EGL_GLES2
    bool (*has_egl_surface)(struct window *window);
    EGLSurface (*get_egl_surface)(struct window *window);
#endif

    int (*set_cursor_locked)(
        struct window *window,
        bool has_enabled,
        bool enabled,
        bool has_kind,
        enum pointer_kind kind,
        bool has_pos,
        struct vec2i pos
    );
    void (*deinit)(struct window *window);
};

void window_destroy(struct window *window);

DEFINE_STATIC_LOCK_OPS(window, lock)
DEFINE_REF_OPS(window, n_refs)

static void fill_view_matrices(
    drm_plane_transform_t transform,
    int display_width,
    int display_height,
    struct mat3f *display_to_view_transform_out,
    struct mat3f *view_to_display_transform_out
) {
    assert(PLANE_TRANSFORM_IS_ONLY_ROTATION(transform));

    if (transform.rotate_0) {
        *view_to_display_transform_out = MAT3F_TRANSLATION(0, 0);

        *display_to_view_transform_out = MAT3F_TRANSLATION(0, 0);
    } else if (transform.rotate_90) {
        *view_to_display_transform_out = MAT3F_ROTZ(90);
        view_to_display_transform_out->transX = display_width;

        *display_to_view_transform_out = MAT3F_ROTZ(-90);
        display_to_view_transform_out->transY = display_width;
    } else if (transform.rotate_180) {
        *view_to_display_transform_out = MAT3F_ROTZ(180);
        view_to_display_transform_out->transX = display_width;
        view_to_display_transform_out->transY = display_height;

        *display_to_view_transform_out = MAT3F_ROTZ(-180);
        display_to_view_transform_out->transX = display_width;
        display_to_view_transform_out->transY = display_height;
    } else if (transform.rotate_270) {
        *view_to_display_transform_out = MAT3F_ROTZ(270);
        view_to_display_transform_out->transY = display_height;

        *display_to_view_transform_out = MAT3F_ROTZ(-270);
        display_to_view_transform_out->transX = display_height;
    }
}

static void window_deinit(struct window *window);

static int window_init(
    // clang-format off
    struct window *window,
    struct tracer *tracer,
    struct frame_scheduler *scheduler,
    bool has_rotation, drm_plane_transform_t rotation,
    bool has_orientation, enum device_orientation orientation,
    int width, int height,
    bool has_dimensions, int width_mm, int height_mm,
    bool has_explicit_pixel_ratio, double explicit_pixel_ratio,
    double refresh_rate,
    bool has_forced_pixel_format, enum pixfmt forced_pixel_format
    // clang-format on
) {
    enum device_orientation original_orientation;
    double pixel_ratio;

    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(tracer);
    ASSERT_NOT_NULL(scheduler);
    assert(!has_rotation || PLANE_TRANSFORM_IS_ONLY_ROTATION(rotation));
    assert(!has_orientation || ORIENTATION_IS_VALID(orientation));
    assert(!has_dimensions || (width_mm > 0 && height_mm > 0));

    if (has_explicit_pixel_ratio) {
        pixel_ratio = explicit_pixel_ratio;
    } else if (has_dimensions == false) {
        LOG_DEBUG(
            "WARNING: display didn't provide valid physical dimensions. The device-pixel ratio will default "
            "to 1.0, which may not be the fitting device-pixel ratio for your display. \n"
            "Use the `-d` commandline parameter to specify the physical dimensions of your display.\n"
        );
        pixel_ratio = 1.0;
    } else {
        pixel_ratio = (10.0 * width) / (width_mm * 38.0);

        int horizontal_dpi = (int) (width / (width_mm / 25.4));
        int vertical_dpi = (int) (height / (height_mm / 25.4));

        if (horizontal_dpi != vertical_dpi) {
            // See https://github.com/flutter/flutter/issues/71865 for current status of this issue.
            LOG_DEBUG("INFO: display has non-square pixels. Non-square-pixels are not supported by flutter.\n");
        }
    }

    assert(!has_rotation || PLANE_TRANSFORM_IS_ONLY_ROTATION(rotation));

    if (width > height) {
        original_orientation = kLandscapeLeft;
    } else {
        original_orientation = kPortraitUp;
    }

    if (!has_rotation && !has_orientation) {
        rotation = PLANE_TRANSFORM_ROTATE_0;
        orientation = original_orientation;
        has_rotation = true;
        has_orientation = true;
    } else if (!has_orientation) {
        drm_plane_transform_t r = rotation;
        orientation = original_orientation;
        while (r.u64 != PLANE_TRANSFORM_ROTATE_0.u64) {
            orientation = ORIENTATION_ROTATE_CW(orientation);
            r = PLANE_TRANSFORM_ROTATE_CCW(r);
        }
        has_orientation = true;
    } else if (!has_rotation) {
        enum device_orientation o = orientation;
        rotation = PLANE_TRANSFORM_ROTATE_0;
        while (o != original_orientation) {
            rotation = PLANE_TRANSFORM_ROTATE_CW(rotation);
            o = ORIENTATION_ROTATE_CCW(o);
        }
        has_rotation = true;
    } else {
        enum device_orientation o = orientation;
        drm_plane_transform_t r = rotation;
        while (r.u64 != PLANE_TRANSFORM_ROTATE_0.u64) {
            r = PLANE_TRANSFORM_ROTATE_CCW(r);
            o = ORIENTATION_ROTATE_CCW(o);
        }

        if (ORIENTATION_IS_LANDSCAPE(o) && !(width >= height)) {
            LOG_DEBUG(
                "Explicit orientation and rotation given, but orientation is inconsistent with orientation. (display "
                "is more high than wide, but de-rotated orientation is landscape)\n"
            );
        } else if (ORIENTATION_IS_PORTRAIT(o) && !(height >= width)) {
            LOG_DEBUG(
                "Explicit orientation and rotation given, but orientation is inconsistent with orientation. (display "
                "is more wide than high, but de-rotated orientation is portrait)\n"
            );
        }

        original_orientation = o;
    }

    assert(has_orientation && has_rotation);

    fill_view_matrices(rotation, width, height, &window->display_to_view_transform, &window->view_to_display_transform);

    pthread_mutex_init(&window->lock, NULL);
    window->n_refs = REFCOUNT_INIT_1;
    window->tracer = tracer_ref(tracer);
    window->frame_scheduler = frame_scheduler_ref(scheduler);
    window->refresh_rate = refresh_rate;
    window->pixel_ratio = pixel_ratio;
    window->ui_scale = 1.0;
    window->has_dimensions = has_dimensions;
    window->width_mm = width_mm;
    window->height_mm = height_mm;
    window->view_size = rotation.rotate_90 || rotation.rotate_270 ? VEC2F(height, width) : VEC2F(width, height);
    window->display_size = VEC2F(width, height);
    window->rotation = rotation;
    window->orientation = orientation;
    window->original_orientation = original_orientation;
    window->has_forced_pixel_format = has_forced_pixel_format;
    window->forced_pixel_format = forced_pixel_format;
    window->composition = NULL;
    window->renderer_type = kOpenGL_RendererType;
    window->gl_renderer = NULL;
    window->vk_renderer = NULL;
    window->render_surface = NULL;
    window->cursor_enabled = false;
    window->cursor_pos = VEC2I(0, 0);
    window->push_composition = NULL;
    window->get_render_surface = NULL;
#ifdef HAVE_EGL_GLES2
    window->has_egl_surface = NULL;
    window->get_egl_surface = NULL;
#endif
    window->set_cursor_locked = NULL;
    window->deinit = window_deinit;
    return 0;
}

static void window_deinit(struct window *window) {
    // It's possible we're destroying the window before any frame was presented.
    if (window->composition != NULL) {
        fl_layer_composition_unref(window->composition);
    }

    frame_scheduler_unref(window->frame_scheduler);
    tracer_unref(window->tracer);
    pthread_mutex_destroy(&window->lock);
}

void window_destroy(struct window *window) {
    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(window->deinit);

    window->deinit(window);
    free(window);
}

int window_push_composition(struct window *window, struct fl_layer_composition *composition) {
    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(composition);
    ASSERT_NOT_NULL(window->push_composition);
    return window->push_composition(window, composition);
}

struct view_geometry window_get_view_geometry(struct window *window) {
    ASSERT_NOT_NULL(window);

    window_lock(window);
    struct view_geometry geometry = {
        .view_size = window->view_size,
        .display_size = window->display_size,
        .display_to_view_transform = window->display_to_view_transform,
        .view_to_display_transform = window->view_to_display_transform,
        .device_pixel_ratio = window->pixel_ratio,
    };
    window_unlock(window);

    return geometry;
}

double window_get_refresh_rate(struct window *window) {
    ASSERT_NOT_NULL(window);

    return window->refresh_rate;
}

int window_get_next_vblank(struct window *window, uint64_t *next_vblank_ns_out) {
    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(next_vblank_ns_out);
    (void) window;
    (void) next_vblank_ns_out;

    /// TODO: Implement
    UNIMPLEMENTED();

    return 0;
}

#ifdef HAVE_EGL_GLES2
bool window_has_egl_surface(struct window *window) {
    return window->has_egl_surface(window);
}

EGLSurface window_get_egl_surface(struct window *window) {
    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(window->get_egl_surface);
    return window->get_egl_surface(window);
}
#endif

struct render_surface *window_get_render_surface(struct window *window, struct vec2i size) {
    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(window->get_render_surface);
    return window->get_render_surface(window, size);
}

bool window_is_cursor_enabled(struct window *window) {
    bool enabled;

    ASSERT_NOT_NULL(window);

    window_lock(window);
    enabled = window->cursor_enabled;
    window_unlock(window);

    return enabled;
}

int window_set_cursor(
    // clang-format off
    struct window *window,
    bool has_enabled, bool enabled,
    bool has_kind, enum pointer_kind kind,
    bool has_pos, struct vec2i pos
    // clang-format on
) {
    int ok;

    ASSERT_NOT_NULL(window);

    window_lock(window);

    ok = window->set_cursor_locked(window, has_enabled, enabled, has_kind, kind, has_pos, pos);

    window_unlock(window);

    return ok;
}

struct cursor_buffer {
    refcount_t n_refs;

    const struct pointer_icon *icon;
    enum pixfmt format;
    int width, height;
    drm_plane_transform_t rotation;

    struct drmdev *drmdev;
    int drm_fb_id;
    struct gbm_bo *bo;

    struct vec2i hotspot;
};

static struct vec2i get_rotated_hotspot(const struct pointer_icon *icon, drm_plane_transform_t rotation) {
    struct vec2i size;
    struct vec2i hotspot;

    assert(PLANE_TRANSFORM_IS_ONLY_ROTATION(rotation));
    size = pointer_icon_get_size(icon);
    hotspot = pointer_icon_get_hotspot(icon);

    if (rotation.rotate_0) {
        return hotspot;
    } else if (rotation.rotate_90) {
        return VEC2I(size.y - hotspot.y - 1, hotspot.x);
    } else if (rotation.rotate_180) {
        return VEC2I(size.x - hotspot.x - 1, size.y - hotspot.y - 1);
    } else {
        ASSUME(rotation.rotate_270);
        return VEC2I(hotspot.y, size.x - hotspot.x - 1);
    }
}

static struct cursor_buffer *cursor_buffer_new(struct drmdev *drmdev, const struct pointer_icon *icon, drm_plane_transform_t rotation) {
    struct cursor_buffer *b;
    struct gbm_bo *bo;
    uint32_t fb_id;
    struct vec2i size, rotated_size;
    int ok;

    ASSERT_NOT_NULL(drmdev);
    assert(PLANE_TRANSFORM_IS_ONLY_ROTATION(rotation));

    size = pointer_icon_get_size(icon);
    rotated_size = size;

    b = malloc(sizeof *b);
    if (b == NULL) {
        return NULL;
    }

    if (rotation.rotate_90 || rotation.rotate_270) {
        rotated_size = vec2i_swap_xy(size);
    }

    bo = gbm_bo_create(
        drmdev_get_gbm_device(drmdev),
        rotated_size.x,
        rotated_size.y,
        get_pixfmt_info(PIXFMT_ARGB8888)->gbm_format,
        GBM_BO_USE_LINEAR | GBM_BO_USE_SCANOUT | GBM_BO_USE_WRITE | GBM_BO_USE_CURSOR
    );
    if (bo == NULL) {
        LOG_ERROR("Could not create GBM buffer for uploading mouse cursor icon. gbm_bo_create: %s\n", strerror(errno));
        goto fail_free_b;
    }

    if (gbm_bo_get_stride(bo) != rotated_size.x * 4) {
        LOG_ERROR("GBM BO has unsupported framebuffer stride %u, expected was: %d\n", gbm_bo_get_stride(bo), size.x * 4);
        goto fail_destroy_bo;
    }

    uint32_t *pixel_data = pointer_icon_dup_pixels(icon);
    if (pixel_data == NULL) {
        goto fail_destroy_bo;
    }

    if (rotation.rotate_0) {
        ok = gbm_bo_write(bo, pixel_data, gbm_bo_get_stride(bo) * size.y);
        if (ok != 0) {
            LOG_ERROR("Couldn't write cursor icon to GBM BO. gbm_bo_write: %s\n", strerror(errno));
            goto fail_free_duped_pixel_data;
        }
    } else {
        ASSUME(rotation.rotate_90 || rotation.rotate_180 || rotation.rotate_270);

        uint32_t *rotated = malloc(size.x * size.y * 4);
        if (rotated == NULL) {
            goto fail_free_duped_pixel_data;
        }

        for (int y = 0; y < size.y; y++) {
            for (int x = 0; x < size.x; x++) {
                int buffer_x, buffer_y;
                if (rotation.rotate_90) {
                    buffer_x = size.y - y - 1;
                    buffer_y = x;
                } else if (rotation.rotate_180) {
                    buffer_x = size.y - y - 1;
                    buffer_y = size.x - x - 1;
                } else {
                    ASSUME(rotation.rotate_270);
                    buffer_x = y;
                    buffer_y = size.x - x - 1;
                }

                int buffer_offset = rotated_size.x * buffer_y + buffer_x;
                int cursor_offset = size.x * y + x;

                rotated[buffer_offset] = pixel_data[cursor_offset];
            }
        }

        ok = gbm_bo_write(bo, rotated, gbm_bo_get_stride(bo) * rotated_size.y);

        free(rotated);

        if (ok != 0) {
            LOG_ERROR("Couldn't write rotated cursor icon to GBM BO. gbm_bo_write: %s\n", strerror(errno));
            goto fail_free_duped_pixel_data;
        }
    }

    free(pixel_data);

    fb_id = drmdev_add_fb(
        drmdev,
        rotated_size.x,
        rotated_size.y,
        PIXFMT_ARGB8888,
        gbm_bo_get_handle(bo).u32,
        gbm_bo_get_stride(bo),
        gbm_bo_get_offset(bo, 0),
        gbm_bo_get_modifier(bo) != DRM_FORMAT_MOD_INVALID,
        gbm_bo_get_modifier(bo)
    );
    if (fb_id == 0) {
        goto fail_destroy_bo;
    }

    b->n_refs = REFCOUNT_INIT_1;
    b->icon = icon;
    b->format = PIXFMT_ARGB8888;
    b->width = rotated_size.x;
    b->height = rotated_size.y;
    b->rotation = rotation;
    b->drmdev = drmdev_ref(drmdev);
    b->drm_fb_id = fb_id;
    b->bo = bo;
    b->hotspot = get_rotated_hotspot(icon, rotation);
    return b;

fail_free_duped_pixel_data:
    free(pixel_data);

fail_destroy_bo:
    gbm_bo_destroy(bo);

fail_free_b:
    free(b);
    return NULL;
}

static void cursor_buffer_destroy(struct cursor_buffer *buffer) {
    drmdev_rm_fb(buffer->drmdev, buffer->drm_fb_id);
    gbm_bo_destroy(buffer->bo);
    drmdev_unref(buffer->drmdev);
    free(buffer);
}

static void cursor_buffer_destroy_with_locked_drmdev(struct cursor_buffer *buffer) {
    drmdev_rm_fb_locked(buffer->drmdev, buffer->drm_fb_id);
    gbm_bo_destroy(buffer->bo);
    drmdev_unref(buffer->drmdev);
    free(buffer);
}

DEFINE_STATIC_REF_OPS(cursor_buffer, n_refs)

static void cursor_buffer_unref_with_locked_drmdev(void *userdata) {
    struct cursor_buffer *cursor;

    ASSERT_NOT_NULL(userdata);
    cursor = userdata;

    if (refcount_dec(&cursor->n_refs) == false) {
        cursor_buffer_destroy_with_locked_drmdev(cursor);
    }
}

static int select_mode(
    struct drmdev *drmdev,
    struct drm_connector **connector_out,
    struct drm_encoder **encoder_out,
    struct drm_crtc **crtc_out,
    drmModeModeInfo **mode_out,
    const char *desired_videomode
) {
    struct drm_connector *connector;
    struct drm_encoder *encoder;
    struct drm_crtc *crtc;
    drmModeModeInfo *mode, *mode_iter;
    int ok;

    // find any connected connector
    for_each_connector_in_drmdev(drmdev, connector) {
        if (connector->variable_state.connection_state == kConnected_DrmConnectionState) {
            break;
        }
    }

    if (connector == NULL) {
        LOG_ERROR("Could not find a connected connector!\n");
        return EINVAL;
    }

    mode = NULL;
    if (desired_videomode != NULL) {
        for_each_mode_in_connector(connector, mode_iter) {
            char *modeline = NULL, *modeline_nohz = NULL;

            ok = asprintf(&modeline, "%" PRIu16 "x%" PRIu16 "@%" PRIu32, mode_iter->hdisplay, mode_iter->vdisplay, mode_iter->vrefresh);
            if (ok < 0) {
                return ENOMEM;
            }

            ok = asprintf(&modeline_nohz, "%" PRIu16 "x%" PRIu16, mode_iter->hdisplay, mode_iter->vdisplay);
            if (ok < 0) {
                return ENOMEM;
            }

            if (streq(modeline, desired_videomode)) {
                // Probably a bit superfluos, but the refresh rate can still vary in the decimal places.
                if (mode == NULL || (mode_get_vrefresh(mode_iter) > mode_get_vrefresh(mode))) {
                    mode = mode_iter;
                }
            } else if (streq(modeline_nohz, desired_videomode)) {
                if (mode == NULL || (mode_get_vrefresh(mode_iter) > mode_get_vrefresh(mode))) {
                    mode = mode_iter;
                }
            }

            free(modeline);
            free(modeline_nohz);
        }

        if (mode == NULL) {
            LOG_ERROR("Didn't find a videomode matching \"%s\"! Falling back to display preferred mode.\n", desired_videomode);
        }
    }

    // Find the preferred mode (GPU drivers _should_ always supply a preferred mode, but of course, they don't)
    // Alternatively, find the mode with the highest width*height. If there are multiple modes with the same w*h,
    // prefer higher refresh rates. After that, prefer progressive scanout modes.
    if (mode == NULL) {
        for_each_mode_in_connector(connector, mode_iter) {
            if (mode_iter->type & DRM_MODE_TYPE_PREFERRED) {
                mode = mode_iter;
                break;
            } else if (mode == NULL) {
                mode = mode_iter;
            } else {
                int area = mode_iter->hdisplay * mode_iter->vdisplay;
                int old_area = mode->hdisplay * mode->vdisplay;

                if ((area > old_area) || ((area == old_area) && (mode_iter->vrefresh > mode->vrefresh)) ||
                    ((area == old_area) && (mode_iter->vrefresh == mode->vrefresh) && ((mode->flags & DRM_MODE_FLAG_INTERLACE) == 0))) {
                    mode = mode_iter;
                }
            }
        }

        if (mode == NULL) {
            LOG_ERROR("Could not find a preferred output mode!\n");
            return EINVAL;
        }
    }

    ASSERT_NOT_NULL(mode);

    // Find the encoder that's linked to the connector right now
    for_each_encoder_in_drmdev(drmdev, encoder) {
        if (encoder->encoder->encoder_id == connector->committed_state.encoder_id) {
            break;
        }
    }

    // Otherwise use use any encoder that the connector supports linking to
    if (encoder == NULL) {
        for (int i = 0; i < connector->n_encoders; i++, encoder = NULL) {
            for_each_encoder_in_drmdev(drmdev, encoder) {
                if (encoder->encoder->encoder_id == connector->encoders[i]) {
                    break;
                }
            }

            if (encoder->encoder->possible_crtcs) {
                // only use this encoder if there's a crtc we can use with it
                break;
            }
        }
    }

    if (encoder == NULL) {
        LOG_ERROR("Could not find a suitable DRM encoder.\n");
        return EINVAL;
    }

    // Find the CRTC that's currently linked to this encoder
    for_each_crtc_in_drmdev(drmdev, crtc) {
        if (crtc->id == encoder->encoder->crtc_id) {
            break;
        }
    }

    // Otherwise use any CRTC that this encoder supports linking to
    if (crtc == NULL) {
        for_each_crtc_in_drmdev(drmdev, crtc) {
            if (encoder->encoder->possible_crtcs & crtc->bitmask) {
                // find a CRTC that is possible to use with this encoder
                break;
            }
        }
    }

    if (crtc == NULL) {
        LOG_ERROR("Could not find a suitable DRM CRTC.\n");
        return EINVAL;
    }

    *connector_out = connector;
    *encoder_out = encoder;
    *crtc_out = crtc;
    *mode_out = mode;
    return 0;
}

static int kms_window_push_composition(struct window *window, struct fl_layer_composition *composition);
static struct render_surface *kms_window_get_render_surface(struct window *window, struct vec2i size);

#ifdef HAVE_EGL_GLES2
static bool kms_window_has_egl_surface(struct window *window);
static EGLSurface kms_window_get_egl_surface(struct window *window);
#endif

static void kms_window_deinit(struct window *window);
static void kms_window_stop_video_presenter(struct window *window);
static int kms_window_set_cursor_locked(
    // clang-format off
    struct window *window,
    bool has_enabled, bool enabled,
    bool has_kind, enum pointer_kind kind,
    bool has_pos, struct vec2i pos
    // clang-format on
);

MUST_CHECK struct window *kms_window_new(
    // clang-format off
    struct tracer *tracer,
    struct frame_scheduler *scheduler,
    enum renderer_type renderer_type,
    struct gl_renderer *gl_renderer,
    struct vk_renderer *vk_renderer,
    bool has_rotation, drm_plane_transform_t rotation,
    bool has_orientation, enum device_orientation orientation,
    bool has_explicit_dimensions, int width_mm, int height_mm,
    bool has_explicit_pixel_ratio, double pixel_ratio,
    double ui_scale,
    bool has_forced_pixel_format, enum pixfmt forced_pixel_format,
    struct drmdev *drmdev,
    const char *desired_videomode
    // clang-format on
) {
    struct window *window;
    struct drm_connector *selected_connector;
    struct drm_encoder *selected_encoder;
    struct drm_crtc *selected_crtc;
    drmModeModeInfo *selected_mode;
    bool has_dimensions;
    int ok;

    ASSERT_NOT_NULL(drmdev);

#if !defined(HAVE_VULKAN)
    ASSUME(renderer_type != kVulkan_RendererType);
#endif

#if !defined(HAVE_EGL_GLES2)
    ASSUME(renderer_type != kOpenGL_RendererType);
#endif

    // if opengl --> gl_renderer != NULL && vk_renderer == NULL
    assert(renderer_type != kOpenGL_RendererType || (gl_renderer != NULL && vk_renderer == NULL));

    // if vulkan --> vk_renderer != NULL && gl_renderer == NULL
    assert(renderer_type != kVulkan_RendererType || (vk_renderer != NULL && gl_renderer == NULL));

    window = malloc(sizeof *window);
    if (window == NULL) {
        return NULL;
    }

    ok = select_mode(drmdev, &selected_connector, &selected_encoder, &selected_crtc, &selected_mode, desired_videomode);
    if (ok != 0) {
        goto fail_free_window;
    }

    if (has_explicit_dimensions) {
        has_dimensions = true;
    } else if (selected_connector->variable_state.width_mm % 10 || selected_connector->variable_state.height_mm % 10) {
        // as a heuristic, assume the physical dimensions are valid if they're not both multiples of 10.
        // dimensions like 160x90mm, 150x100mm are often bogus.
        has_dimensions = true;
        width_mm = selected_connector->variable_state.width_mm;
        height_mm = selected_connector->variable_state.height_mm;
    } else if (selected_connector->type == DRM_MODE_CONNECTOR_DSI
        && selected_connector->variable_state.width_mm == 0
        && selected_connector->variable_state.height_mm == 0) {
        // assume this is the official Raspberry Pi DSI display.
        has_dimensions = true;
        width_mm = 155;
        height_mm = 86;
    } else {
        has_dimensions = false;
    }

    ok = window_init(
        // clang-format off
        window,
        tracer,
        scheduler,
        has_rotation, rotation,
        has_orientation, orientation,
        // Flutter's view (and everything about its geometry) is the scaled down display.
        (int) lround(selected_mode->hdisplay / ui_scale), (int) lround(selected_mode->vdisplay / ui_scale),
        has_dimensions, width_mm, height_mm,
        has_explicit_pixel_ratio, pixel_ratio,
        mode_get_vrefresh(selected_mode),
        has_forced_pixel_format, forced_pixel_format
        // clang-format on
    );
    if (ok != 0) {
        free(window);
        return NULL;
    }
    window->ui_scale = ui_scale;
    if (ui_scale != 1.0) {
        LOG_DEBUG("UI rendered at %.0f x %.0f, scaled up %.2fx by the display hardware.\n", window->display_size.x, window->display_size.y, ui_scale);
    }

    LOG_DEBUG_UNPREFIXED(
        "display mode:\n"
        "  resolution: %" PRIu16 " x %" PRIu16
        "\n"
        "  refresh rate: %fHz\n"
        "  physical size: %dmm x %dmm\n"
        "  flutter device pixel ratio: %f\n"
        "  pixel format: %s\n",
        selected_mode->hdisplay,
        selected_mode->vdisplay,
        mode_get_vrefresh(selected_mode),
        width_mm,
        height_mm,
        window->pixel_ratio,
        has_forced_pixel_format ? get_pixfmt_info(forced_pixel_format)->name : "(any)"
    );

    window->kms.drmdev = drmdev_ref(drmdev);
    window->kms.connector = selected_connector;
    window->kms.encoder = selected_encoder;
    window->kms.crtc = selected_crtc;
    window->kms.mode = selected_mode;
    window->kms.should_apply_mode = true;
    window->kms.cursor = NULL;
    window->kms.pointer_icon = NULL;
    list_inithead(&window->kms.video_layers);
    window->kms.video_dirty = false;
    window->kms.has_video_presenter = false;
    window->kms.stop_video_presenter = false;
    pthread_mutex_init(&window->kms.video_lock, NULL);
    pthread_cond_init(&window->kms.video_presenter_cond, NULL);
    window->kms.pushed_composition_seq = 0;
    window->kms.committed_composition_seq = 0;
    window->kms.video_frame_seq = 0;
    pthread_cond_init(&window->kms.composition_committed_cond, NULL);
    window->renderer_type = renderer_type;
    if (gl_renderer != NULL) {
#ifdef HAVE_EGL_GLES2
        window->gl_renderer = gl_renderer_ref(gl_renderer);
#else
        UNREACHABLE();
#endif
    }
    if (vk_renderer != NULL) {
#ifdef HAVE_VULKAN
        window->vk_renderer = vk_renderer_ref(vk_renderer);
#else
        UNREACHABLE();
#endif
    } else {
        window->vk_renderer = NULL;
    }
    window->push_composition = kms_window_push_composition;
    window->get_render_surface = kms_window_get_render_surface;
#ifdef HAVE_EGL_GLES2
    window->has_egl_surface = kms_window_has_egl_surface;
    window->get_egl_surface = kms_window_get_egl_surface;
#endif
    window->deinit = kms_window_deinit;
    window->set_cursor_locked = kms_window_set_cursor_locked;
    return window;

fail_free_window:
    free(window);
    return NULL;
}

void kms_window_deinit(struct window *window) {
    kms_window_stop_video_presenter(window);
    pthread_cond_destroy(&window->kms.video_presenter_cond);
    pthread_cond_destroy(&window->kms.composition_committed_cond);
    pthread_mutex_destroy(&window->kms.video_lock);

    /// TODO: Do we really need to do this?
    /*
    struct kms_req_builder *builder;
    struct kms_req *req;
    int ok;

    builder = drmdev_create_request_builder(window->kms.drmdev, window->kms.crtc->id);
    ASSERT_NOT_NULL(builder);

    ok = kms_req_builder_unset_mode(builder);
    ASSERT_EQUALS(ok, 0);

    req = kms_req_builder_build(builder);
    ASSERT_NOT_NULL(req);

    kms_req_builder_unref(builder);

    ok = kms_req_commit_blocking(req, NULL);
    ASSERT_EQUALS(ok, 0);
    (void) ok;

    kms_req_unref(req);
    */

    if (window->kms.cursor != NULL) {
        cursor_buffer_unref(window->kms.cursor);
    }
    if (window->render_surface != NULL) {
        surface_unref(CAST_SURFACE(window->render_surface));
    }
    if (window->gl_renderer != NULL) {
#ifdef HAVE_EGL_GLES2
        gl_renderer_unref(window->gl_renderer);
#else
        UNREACHABLE();
#endif
    }
    if (window->vk_renderer != NULL) {
#ifdef HAVE_VULKAN
        vk_renderer_unref(window->vk_renderer);
#else
        UNREACHABLE();
#endif
    }
    drmdev_unref(window->kms.drmdev);
    window_deinit(window);
}

/*
 * Video layers
 */

struct video_frame_box {
    refcount_t n_refs;
    struct window_video_frame frame;
    /// Order of the frame among all pushed frames (see window_video_layer_animate_geometry's wait_new_frame).
    uint64_t seq;
};

struct window_video_layer {
    struct list_head entry;

    /// Stacking order among video layers: higher is on top (see window_video_layer_set_z).
    int z;

    window_video_layer_failed_cb_t failed_cb;
    void *failed_cb_userdata;
    atomic_bool failed;

    bool visible;
    bool has_geometry;
    struct aa_rect rect;
    struct aa_rect crop;

    /// Geometry animation (see window_video_layer_animate_geometry): rect and crop are recomputed at each commit
    /// while it runs. Under the window lock.
    bool animating;
    struct aa_rect anim_from_rect, anim_from_crop, anim_to_rect, anim_to_crop;
    uint64_t anim_start_ns, anim_duration_ns;
    enum window_video_layer_curve anim_curve;

    /// Hidden until a frame newer than hold_after_seq is on it, then raised above the other video layers of its z
    /// (see window_video_layer_animate_geometry's wait_new_frame). Under the window lock.
    bool hold_until_new_frame;
    uint64_t hold_after_seq;

    /// The newest frame, not committed yet. Under the window's video_lock.
    struct video_frame_box *pending;

    /// The last committed frame. (The KMS requests using it hold their own references.)
    struct video_frame_box *current;
};

static struct video_frame_box *video_frame_box_new(const struct window_video_frame *frame) {
    struct video_frame_box *box;

    box = malloc(sizeof *box);
    if (box == NULL) {
        return NULL;
    }

    box->n_refs = REFCOUNT_INIT_1;
    box->frame = *frame;
    box->seq = 0;
    return box;
}

static struct video_frame_box *video_frame_box_ref(struct video_frame_box *box) {
    refcount_inc(&box->n_refs);
    return box;
}

static void video_frame_box_unref(struct video_frame_box *box) {
    if (!refcount_dec(&box->n_refs)) {
        box->frame.release(box->frame.userdata);
        free(box);
    }
}

static void on_release_video_frame_layer(void *userdata) {
    video_frame_box_unref(userdata);
}

static void video_layer_mark_failed_locked(struct window_video_layer *layer) {
    if (!layer->failed) {
        layer->failed = true;
        if (layer->failed_cb != NULL) {
            layer->failed_cb(layer->failed_cb_userdata);
        }
    }
}

/**
 * Computes the KMS source & destination rectangles of a video layer.
 * Returns false if the layer is not visible on screen.
 */
static uint32_t double_to_fp1616(double v) {
    return (uint32_t) llround(v * 65536.0);
}

static bool video_layer_get_kms_rects_locked(
    struct window *window,
    struct window_video_layer *layer,
    const struct video_frame_box *box,
    struct kms_fb_layer *out
) {
    struct aa_rect dst;
    struct quad quad;
    double src_x, src_y, src_w, src_h;
    double display_w, display_h;

    quad = transform_aa_rect(window->view_to_display_transform, layer->rect);
    dst = quad_get_aa_bounding_rect(quad);
    // The view is the scaled down display (see ui_scale): the video plane keeps the display's resolution.
    dst.offset.x *= window->ui_scale;
    dst.offset.y *= window->ui_scale;
    dst.size.x *= window->ui_scale;
    dst.size.y *= window->ui_scale;

    // The visible part of the video, in framebuffer pixels.
    src_x = box->frame.src_x + layer->crop.offset.x * box->frame.src_w;
    src_y = box->frame.src_y + layer->crop.offset.y * box->frame.src_h;
    src_w = layer->crop.size.x * box->frame.src_w;
    src_h = layer->crop.size.y * box->frame.src_h;

    if (dst.size.x < 1 || dst.size.y < 1 || src_w < 1 || src_h < 1) {
        return false;
    }

    // Clip the destination to the display, and the source accordingly.
    // With a 180° display rotation the source is clipped from the other side.
    display_w = window->kms.mode->hdisplay;
    display_h = window->kms.mode->vdisplay;
    bool flipped = window->rotation.rotate_180;
    double scale_x = src_w / dst.size.x, scale_y = src_h / dst.size.y;

    if (dst.offset.x < 0) {
        double d = -dst.offset.x;
        if (!flipped) src_x += d * scale_x;
        src_w -= d * scale_x;
        dst.size.x -= d;
        dst.offset.x = 0;
    }
    if (dst.offset.y < 0) {
        double d = -dst.offset.y;
        if (!flipped) src_y += d * scale_y;
        src_h -= d * scale_y;
        dst.size.y -= d;
        dst.offset.y = 0;
    }
    if (dst.offset.x + dst.size.x > display_w) {
        double d = dst.offset.x + dst.size.x - display_w;
        if (flipped) src_x += d * scale_x;
        src_w -= d * scale_x;
        dst.size.x -= d;
    }
    if (dst.offset.y + dst.size.y > display_h) {
        double d = dst.offset.y + dst.size.y - display_h;
        if (flipped) src_y += d * scale_y;
        src_h -= d * scale_y;
        dst.size.y -= d;
    }

    if (dst.size.x < 1 || dst.size.y < 1 || src_w < 1 || src_h < 1) {
        return false;
    }

    out->drm_fb_id = box->frame.drm_fb_id;
    out->format = box->frame.format;
    out->has_modifier = box->frame.has_modifier;
    out->modifier = box->frame.modifier;
    out->src_x = double_to_fp1616(src_x);
    out->src_y = double_to_fp1616(src_y);
    out->src_w = double_to_fp1616(src_w);
    out->src_h = double_to_fp1616(src_h);
    out->dst_x = (int32_t) round(dst.offset.x);
    out->dst_y = (int32_t) round(dst.offset.y);
    out->dst_w = (int32_t) round(dst.size.x);
    out->dst_h = (int32_t) round(dst.size.y);
    out->has_rotation = true;
    out->rotation = flipped ? PLANE_TRANSFORM_ROTATE_180 : PLANE_TRANSFORM_ROTATE_0;
    out->enforce_rotation = true;
    out->has_in_fence_fd = false;
    out->in_fence_fd = 0;
    out->prefer_cursor = false;
    return true;
}

static double ease(enum window_video_layer_curve curve, double t) {
    switch (curve) {
        case kVideoLayerCurveEaseInOutCubic: return t < 0.5 ? 4 * t * t * t : 1 - pow(-2 * t + 2, 3) / 2;
        case kVideoLayerCurveLinear:
        default: return t;
    }
}

static struct aa_rect lerp_rect(struct aa_rect a, struct aa_rect b, double t) {
    return (struct aa_rect){
        .offset = VEC2F(a.offset.x + (b.offset.x - a.offset.x) * t, a.offset.y + (b.offset.y - a.offset.y) * t),
        .size = VEC2F(a.size.x + (b.size.x - a.size.x) * t, a.size.y + (b.size.y - a.size.y) * t),
    };
}

/// Sets the layer's geometry for the time @p now_ns of its animation, if it has one; ends it when it's over.
static void video_layer_apply_animation_locked(struct window_video_layer *layer, uint64_t now_ns) {
    double t;

    if (!layer->animating) {
        return;
    }

    if (now_ns <= layer->anim_start_ns) {
        t = 0;
    } else if (layer->anim_duration_ns == 0 || now_ns >= layer->anim_start_ns + layer->anim_duration_ns) {
        t = 1;
    } else {
        t = (double) (now_ns - layer->anim_start_ns) / (double) layer->anim_duration_ns;
    }

    t = ease(layer->anim_curve, t);
    layer->rect = lerp_rect(layer->anim_from_rect, layer->anim_to_rect, t);
    layer->crop = lerp_rect(layer->anim_from_crop, layer->anim_to_crop, t);

    if (now_ns >= layer->anim_start_ns + layer->anim_duration_ns) {
        layer->animating = false;
    }
}

/// True if a video layer is animating: the presenter keeps committing at every refresh.
static bool kms_window_has_animating_video_layer_locked(struct window *window) {
    list_for_each_entry(struct window_video_layer, layer, &window->kms.video_layers, entry) {
        if (layer->animating && !layer->failed) {
            return true;
        }
    }
    return false;
}

/**
 * Pushes all presentable video layers. Returns true if at least one was pushed.
 */
/// Moves @p layer above the other video layers of its z.
static void kms_window_raise_video_layer_locked(struct window *window, struct window_video_layer *layer) {
    list_del(&layer->entry);
    struct list_head *before = &window->kms.video_layers;
    list_for_each_entry(struct window_video_layer, other, &window->kms.video_layers, entry) {
        if (other->z > layer->z) {
            before = &other->entry;
            break;
        }
    }
    list_addtail(&layer->entry, before);
}

static bool kms_window_push_video_layers_locked(struct window *window, struct kms_req_builder *builder) {
    struct window_video_layer *revealed[4];
    size_t n_revealed = 0;
    bool pushed_any = false;
    uint64_t now_ns = get_monotonic_time();
    int ok;

    list_for_each_entry(struct window_video_layer, layer, &window->kms.video_layers, entry) {
        struct kms_fb_layer fb_layer;

        if (layer->failed) {
            continue;
        }

        // From now on, the newest frame is the current one.
        pthread_mutex_lock(&window->kms.video_lock);
        struct video_frame_box *pending = layer->pending;
        layer->pending = NULL;
        pthread_mutex_unlock(&window->kms.video_lock);
        if (pending != NULL) {
            if (layer->current != NULL) {
                video_frame_box_unref(layer->current);
            }
            layer->current = pending;
        }

        video_layer_apply_animation_locked(layer, now_ns);

        if (!layer->visible || !layer->has_geometry || layer->current == NULL) {
            continue;
        }

        if (layer->hold_until_new_frame) {
            // Its last frame is from before (e.g. the end of the previous clip): not shown until a new one comes.
            if (layer->current->seq <= layer->hold_after_seq) {
                continue;
            }
            layer->hold_until_new_frame = false;
            if (n_revealed < ARRAY_SIZE(revealed)) {
                revealed[n_revealed++] = layer;
            }
        }

        // Video planes can only be rotated by 0° or 180°.
        if (window->rotation.rotate_90 || window->rotation.rotate_270) {
            LOG_ERROR("Video layers are not supported with a 90° or 270° rotated display.\n");
            video_layer_mark_failed_locked(layer);
            continue;
        }

        if (!video_layer_get_kms_rects_locked(window, layer, layer->current, &fb_layer)) {
            continue;
        }

        ok = kms_req_builder_push_fb_layer(
            builder,
            &fb_layer,
            on_release_video_frame_layer,
            NULL,
            video_frame_box_ref(layer->current),
            NULL
        );
        if (ok != 0) {
            LOG_ERROR("Couldn't find a fitting KMS plane for a video layer. Falling back.\n");
            video_frame_box_unref(layer->current);
            video_layer_mark_failed_locked(layer);
            continue;
        }

        pushed_any = true;
    }

    // From the next commit on, a revealed layer is above the layer it replaces (which can then be hidden).
    for (size_t i = 0; i < n_revealed; i++) {
        kms_window_raise_video_layer_locked(window, revealed[i]);
    }

    return pushed_any;
}

static struct kms_req *kms_window_build_req_locked(struct window *window, bool with_video, bool *has_video_out) {
    struct kms_req_builder *builder;
    struct kms_req *req;
    bool has_video;
    int ok;

    builder = drmdev_create_request_builder(window->kms.drmdev, window->kms.crtc->id);
    if (builder == NULL) {
        return NULL;
    }

    // We only set the mode once, at the first atomic request.
    if (window->kms.should_apply_mode) {
        ok = kms_req_builder_set_connector(builder, window->kms.connector->id);
        if (ok != 0) {
            LOG_ERROR("Couldn't select connector.\n");
            goto fail_unref_builder;
        }

        ok = kms_req_builder_set_mode(builder, window->kms.mode);
        if (ok != 0) {
            LOG_ERROR("Couldn't apply output mode.\n");
            goto fail_unref_builder;
        }
    }

    // Video layers go below the flutter layers.
    has_video = with_video && kms_window_push_video_layers_locked(window, builder);

    if (window->composition != NULL) {
        for (size_t i = 0; i < fl_layer_composition_get_n_layers(window->composition); i++) {
            struct fl_layer *layer = fl_layer_composition_peek_layer(window->composition, i);
            struct fl_layer_props props = layer->props;

            // Flutter rendered at the scaled down size (see ui_scale): the plane scales it up to the display.
            if (window->ui_scale != 1.0) {
                props.aa_rect.offset.x *= window->ui_scale;
                props.aa_rect.offset.y *= window->ui_scale;
                props.aa_rect.size.x *= window->ui_scale;
                props.aa_rect.size.y *= window->ui_scale;
                props.quad.top_left = VEC2F(props.quad.top_left.x * window->ui_scale, props.quad.top_left.y * window->ui_scale);
                props.quad.top_right = VEC2F(props.quad.top_right.x * window->ui_scale, props.quad.top_right.y * window->ui_scale);
                props.quad.bottom_left = VEC2F(props.quad.bottom_left.x * window->ui_scale, props.quad.bottom_left.y * window->ui_scale);
                props.quad.bottom_right = VEC2F(props.quad.bottom_right.x * window->ui_scale, props.quad.bottom_right.y * window->ui_scale);
            }

            ok = surface_present_kms(layer->surface, &props, builder);
            if (ok != 0) {
                LOG_ERROR("Couldn't present flutter layer on screen. surface_present_kms: %s\n", strerror(ok));
                goto fail_unref_builder;
            }
        }
    }

    // add cursor infos
    if (window->kms.cursor != NULL) {
        ok = kms_req_builder_push_fb_layer(
            builder,
            &(const struct kms_fb_layer){
                .drm_fb_id = window->kms.cursor->drm_fb_id,
                .format = window->kms.cursor->format,
                .has_modifier = true,
                .modifier = DRM_FORMAT_MOD_LINEAR,
                .src_x = 0,
                .src_y = 0,
                .src_w = ((uint16_t) window->kms.cursor->width) << 16,
                .src_h = ((uint16_t) window->kms.cursor->height) << 16,
                .dst_x = window->cursor_pos.x - window->kms.cursor->hotspot.x,
                .dst_y = window->cursor_pos.y - window->kms.cursor->hotspot.y,
                .dst_w = window->kms.cursor->width,
                .dst_h = window->kms.cursor->height,

                .has_rotation = true,
                .rotation = PLANE_TRANSFORM_ROTATE_0,
                .enforce_rotation = false,

                .has_in_fence_fd = false,
                .in_fence_fd = 0,
                .prefer_cursor = true,
            },
            cursor_buffer_unref_with_locked_drmdev,
            NULL,
            window->kms.cursor,
            &window->kms.has_cursor_plane
        );
        if (ok != 0) {
            window->kms.has_cursor_plane = false;
            if (!window->kms.logged_cursor_plane_allocation_failed) {
                window->kms.logged_cursor_plane_allocation_failed = true;
                LOG_ERROR("Couldn't present cursor.\n");
            }
        } else {
            cursor_buffer_ref(window->kms.cursor);
        }
    }

    req = kms_req_builder_build(builder);
    kms_req_builder_unref(builder);
    if (req == NULL) {
        return NULL;
    }

    *has_video_out = has_video;
    return req;

fail_unref_builder:
    kms_req_builder_unref(builder);
    return NULL;
}

/**
 * Commits the current flutter composition together with the newest frame of every video layer.
 * Blocks until the commit is on screen.
 */
static int kms_window_commit_locked(struct window *window) {
    struct kms_req *req;
    bool has_video;
    int ok;

    // The commit below includes the newest video frames and the newest flutter composition.
    uint64_t composition_seq = window->kms.pushed_composition_seq;
    pthread_mutex_lock(&window->kms.video_lock);
    window->kms.video_dirty = false;
    pthread_mutex_unlock(&window->kms.video_lock);

    req = kms_window_build_req_locked(window, true, &has_video);
    if (req == NULL) {
        return EIO;
    }

    TRACER_BEGIN(window->tracer, "kms_req_commit_blocking");
    ok = kms_req_commit_blocking(req, NULL);
    TRACER_END(window->tracer, "kms_req_commit_blocking");
    kms_req_unref(req);

    if (ok != 0 && has_video) {
        // The driver didn't accept the video layers (scaling limits, bandwidth, ...).
        // Show the flutter layers at least, the videos fall back.
        LOG_ERROR("Couldn't commit video layers. Falling back.\n");
        list_for_each_entry(struct window_video_layer, layer, &window->kms.video_layers, entry) {
            if (layer->visible && layer->current != NULL) {
                video_layer_mark_failed_locked(layer);
            }
        }

        req = kms_window_build_req_locked(window, false, &has_video);
        if (req == NULL) {
            return EIO;
        }

        ok = kms_req_commit_blocking(req, NULL);
        kms_req_unref(req);
    }

    if (ok != 0) {
        LOG_ERROR("Could not commit frame request.\n");
    }

    // Even if the commit failed: the composition won't be retried, flutter mustn't wait for it.
    pthread_mutex_lock(&window->kms.video_lock);
    window->kms.committed_composition_seq = composition_seq;
    pthread_cond_broadcast(&window->kms.composition_committed_cond);
    pthread_mutex_unlock(&window->kms.video_lock);

    return ok;
}

static void kms_window_mark_video_dirty(struct window *window);

static void *video_presenter_entry(void *userdata) {
    struct window *window = userdata;

    pthread_setname_np(pthread_self(), "video-presenter");

    pthread_mutex_lock(&window->kms.video_lock);
    while (true) {
        while (!window->kms.stop_video_presenter && !window->kms.video_dirty) {
            pthread_cond_wait(&window->kms.video_presenter_cond, &window->kms.video_lock);
        }

        if (window->kms.stop_video_presenter) {
            break;
        }

        // Producers keep queueing frames (under video_lock only) while this commit waits for the flip.
        pthread_mutex_unlock(&window->kms.video_lock);
        window_lock(window);
        kms_window_commit_locked(window);
        // An animation moves the video at every refresh, even when there's no new frame (the commit above
        // waited for the flip, so this runs once per refresh).
        bool animating = kms_window_has_animating_video_layer_locked(window);
        window_unlock(window);
        if (animating) {
            kms_window_mark_video_dirty(window);
        }

        // With a video playing there's always a new frame by now: without a pause this thread would take
        // the window lock again right away, and the other threads waiting for it (flutter's rasterizer,
        // platform tasks such as disposing a player) could wait for seconds. The next frame is due only at
        // the next refresh anyway.
        usleep(2000);

        pthread_mutex_lock(&window->kms.video_lock);
    }
    pthread_mutex_unlock(&window->kms.video_lock);

    return NULL;
}

/// Wakes the video presenter. Can be called with or without the window lock, but not with video_lock held.
static void kms_window_mark_video_dirty(struct window *window) {
    pthread_mutex_lock(&window->kms.video_lock);
    window->kms.video_dirty = true;
    pthread_cond_signal(&window->kms.video_presenter_cond);
    pthread_mutex_unlock(&window->kms.video_lock);
}

struct window_video_layer *window_add_video_layer(struct window *window, window_video_layer_failed_cb_t failed_cb, void *userdata) {
    struct window_video_layer *layer;
    int ok;

    ASSERT_NOT_NULL(window);

    if (window->push_composition != kms_window_push_composition) {
        return NULL;
    }

    layer = malloc(sizeof *layer);
    if (layer == NULL) {
        return NULL;
    }

    list_inithead(&layer->entry);
    layer->failed_cb = failed_cb;
    layer->failed_cb_userdata = userdata;
    layer->failed = false;
    layer->visible = false;
    layer->has_geometry = false;
    layer->rect = (struct aa_rect){ 0 };
    layer->crop = (struct aa_rect){ .offset = VEC2F(0, 0), .size = VEC2F(1, 1) };
    layer->pending = NULL;
    layer->current = NULL;
    layer->animating = false;
    layer->hold_until_new_frame = false;
    layer->hold_after_seq = 0;

    window_lock(window);

    if (!window->kms.has_video_presenter) {
        pthread_mutex_lock(&window->kms.video_lock);
        window->kms.stop_video_presenter = false;
        pthread_mutex_unlock(&window->kms.video_lock);
        ok = pthread_create(&window->kms.video_presenter, NULL, video_presenter_entry, window);
        if (ok != 0) {
            LOG_ERROR("Couldn't start the video presenter thread. pthread_create: %s\n", strerror(ok));
            window_unlock(window);
            free(layer);
            return NULL;
        }
        window->kms.has_video_presenter = true;
    }

    // z 0, below layers with a higher z already there (see window_video_layer_set_z).
    layer->z = 0;
    struct list_head *before = &window->kms.video_layers;
    list_for_each_entry(struct window_video_layer, other, &window->kms.video_layers, entry) {
        if (other->z > 0) {
            before = &other->entry;
            break;
        }
    }
    list_addtail(&layer->entry, before);

    window_unlock(window);

    return layer;
}

static void video_layer_release_frames(struct window *window, struct window_video_layer *layer) {
    pthread_mutex_lock(&window->kms.video_lock);
    struct video_frame_box *pending = layer->pending;
    layer->pending = NULL;
    pthread_mutex_unlock(&window->kms.video_lock);
    if (pending != NULL) {
        video_frame_box_unref(pending);
    }
    if (layer->current != NULL) {
        video_frame_box_unref(layer->current);
        layer->current = NULL;
    }
}

void window_remove_video_layer(struct window *window, struct window_video_layer *layer) {
    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(layer);

    window_lock(window);

    list_del(&layer->entry);
    video_layer_release_frames(window, layer);

    // Commit once more so the video disappears from the screen.
    kms_window_mark_video_dirty(window);

    window_unlock(window);

    free(layer);
}

void window_video_layer_set_geometry(
    struct window *window,
    struct window_video_layer *layer,
    bool visible,
    struct aa_rect rect,
    struct aa_rect crop
) {
    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(layer);

    window_lock(window);

    layer->visible = visible;
    layer->has_geometry = true;
    layer->rect = rect;
    layer->crop = crop;
    layer->animating = false;
    layer->hold_until_new_frame = false;

    if (!layer->failed) {
        kms_window_mark_video_dirty(window);
    }

    window_unlock(window);
}

void window_video_layer_animate_geometry(
    struct window *window,
    struct window_video_layer *layer,
    struct aa_rect from_rect,
    struct aa_rect from_crop,
    struct aa_rect to_rect,
    struct aa_rect to_crop,
    uint64_t start_ns,
    uint64_t duration_ns,
    enum window_video_layer_curve curve,
    bool wait_new_frame
) {
    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(layer);

    window_lock(window);

    if (wait_new_frame) {
        pthread_mutex_lock(&window->kms.video_lock);
        layer->hold_after_seq = window->kms.video_frame_seq;
        pthread_mutex_unlock(&window->kms.video_lock);
    }
    layer->hold_until_new_frame = wait_new_frame;
    layer->visible = true;
    layer->has_geometry = true;
    layer->animating = true;
    layer->anim_from_rect = from_rect;
    layer->anim_from_crop = from_crop;
    layer->anim_to_rect = to_rect;
    layer->anim_to_crop = to_crop;
    layer->anim_start_ns = start_ns;
    layer->anim_duration_ns = duration_ns;
    layer->anim_curve = curve;
    video_layer_apply_animation_locked(layer, get_monotonic_time());

    if (!layer->failed) {
        kms_window_mark_video_dirty(window);
    }

    window_unlock(window);
}

void window_video_layer_push_frame(struct window *window, struct window_video_layer *layer, const struct window_video_frame *frame) {
    struct video_frame_box *box;

    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(layer);
    ASSERT_NOT_NULL(frame);

    box = video_frame_box_new(frame);
    if (box == NULL) {
        frame->release(frame->userdata);
        return;
    }

    // Only video_lock: a commit can hold the window lock until the next flip, and producers (decoder, web
    // view) must not wait for it.
    pthread_mutex_lock(&window->kms.video_lock);

    if (layer->failed) {
        pthread_mutex_unlock(&window->kms.video_lock);
        video_frame_box_unref(box);
        return;
    }

    box->seq = ++window->kms.video_frame_seq;

    // Only the newest frame is shown. If the previous one wasn't committed yet, it's dropped.
    struct video_frame_box *dropped = layer->pending;
    layer->pending = box;
    window->kms.video_dirty = true;
    pthread_cond_signal(&window->kms.video_presenter_cond);

    pthread_mutex_unlock(&window->kms.video_lock);

    if (dropped != NULL) {
        video_frame_box_unref(dropped);
    }
}

void window_video_layer_set_z(struct window *window, struct window_video_layer *layer, int z) {
    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(layer);

    window_lock(window);
    layer->z = z;

    // Keep the list sorted by z (bottom-most first), in creation order among equal z.
    list_del(&layer->entry);
    struct list_head *before = &window->kms.video_layers;
    list_for_each_entry(struct window_video_layer, other, &window->kms.video_layers, entry) {
        if (other->z > z) {
            before = &other->entry;
            break;
        }
    }
    list_addtail(&layer->entry, before);
    window_unlock(window);

    kms_window_mark_video_dirty(window);
}

bool window_video_layer_has_failed(struct window *window, struct window_video_layer *layer) {
    bool failed;

    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(layer);

    window_lock(window);
    failed = layer->failed;
    window_unlock(window);

    return failed;
}

#define MAX_VIDEO_SNAPSHOTS 8

int window_snapshot_video_layers(
    struct window *window,
    double scale,
    struct window_video_snapshot **snapshots_out,
    size_t *n_snapshots_out
) {
    struct {
        struct video_frame_box *box;
        struct aa_rect rect, crop;
    } shown[MAX_VIDEO_SNAPSHOTS];
    struct window_video_snapshot *snapshots;
    size_t n_shown = 0;

    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(snapshots_out);
    ASSERT_NOT_NULL(n_snapshots_out);

    *snapshots_out = NULL;
    *n_snapshots_out = 0;
    if (window->push_composition != kms_window_push_composition || !(scale > 0)) {
        return 0;
    }

    // The layers as the last commit put them on screen (same order and conditions as
    // kms_window_push_video_layers_locked). The frames are held, so they can be read without the lock.
    window_lock(window);
    list_for_each_entry(struct window_video_layer, layer, &window->kms.video_layers, entry) {
        if (n_shown == MAX_VIDEO_SNAPSHOTS) {
            break;
        }
        if (layer->failed || !layer->visible || !layer->has_geometry || layer->current == NULL) {
            continue;
        }
        if (layer->hold_until_new_frame && layer->current->seq <= layer->hold_after_seq) {
            continue;
        }
        shown[n_shown].box = video_frame_box_ref(layer->current);
        shown[n_shown].rect = layer->rect;
        shown[n_shown].crop = layer->crop;
        n_shown++;
    }
    window_unlock(window);

    if (n_shown == 0) {
        return 0;
    }

    snapshots = calloc(n_shown, sizeof *snapshots);
    if (snapshots == NULL) {
        for (size_t i = 0; i < n_shown; i++) {
            video_frame_box_unref(shown[i].box);
        }
        return ENOMEM;
    }

    for (size_t i = 0; i < n_shown; i++) {
        const struct window_video_frame *frame = &shown[i].box->frame;
        struct aa_rect crop = shown[i].crop;
        int width = (int) lround(shown[i].rect.size.x * scale);
        int height = (int) lround(shown[i].rect.size.y * scale);

        snapshots[i].rect = shown[i].rect;
        if (frame->read_rgba != NULL && width > 0 && height > 0 && width <= 8192 && height <= 8192) {
            uint8_t *rgba = malloc((size_t) width * height * 4);
            if (rgba != NULL) {
                int ok = frame->read_rgba(
                    frame->userdata,
                    frame->src_x + crop.offset.x * frame->src_w,
                    frame->src_y + crop.offset.y * frame->src_h,
                    crop.size.x * frame->src_w,
                    crop.size.y * frame->src_h,
                    width,
                    height,
                    rgba
                );
                if (ok == 0) {
                    snapshots[i].rgba = rgba;
                    snapshots[i].width = width;
                    snapshots[i].height = height;
                } else {
                    free(rgba);
                }
            }
        }
        video_frame_box_unref(shown[i].box);
    }

    *snapshots_out = snapshots;
    *n_snapshots_out = n_shown;
    return 0;
}

void window_video_snapshots_free(struct window_video_snapshot *snapshots, size_t n_snapshots) {
    if (snapshots == NULL) {
        return;
    }
    for (size_t i = 0; i < n_snapshots; i++) {
        free(snapshots[i].rgba);
    }
    free(snapshots);
}

static void kms_window_stop_video_presenter(struct window *window) {
    window_lock(window);
    bool running = window->kms.has_video_presenter;
    pthread_mutex_lock(&window->kms.video_lock);
    window->kms.stop_video_presenter = true;
    pthread_cond_signal(&window->kms.video_presenter_cond);
    pthread_mutex_unlock(&window->kms.video_lock);
    window_unlock(window);

    if (running) {
        pthread_join(window->kms.video_presenter, NULL);
        window->kms.has_video_presenter = false;
    }

    list_for_each_entry_safe(struct window_video_layer, layer, &window->kms.video_layers, entry) {
        list_del(&layer->entry);
        video_layer_release_frames(window, layer);
        free(layer);
    }
}

static int kms_window_push_composition_locked(struct window *window, struct fl_layer_composition *composition) {
    ASSERT_NOT_NULL(window);
    ASSERT_NOT_NULL(composition);

    /// TODO: If we don't have new revisions, we don't need to scanout anything.
    fl_layer_composition_swap_ptrs(&window->composition, composition);
    window->kms.pushed_composition_seq++;

    return kms_window_commit_locked(window);
}
static int kms_window_push_composition(struct window *window, struct fl_layer_composition *composition) {
    struct timespec deadline;
    uint64_t seq;
    int ok;

    window_lock(window);

    if (!window->kms.has_video_presenter) {
        ok = kms_window_push_composition_locked(window, composition);
        window_unlock(window);
        return ok;
    }

    // The video presenter commits it at the next refresh, with the video frames (see pushed_composition_seq).
    fl_layer_composition_swap_ptrs(&window->composition, composition);
    seq = ++window->kms.pushed_composition_seq;
    window_unlock(window);

    // Like a commit of our own, return once it's on screen: flutter paces its frames on that.
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_nsec += 200 * 1000000;
    if (deadline.tv_nsec >= 1000000000) {
        deadline.tv_sec += 1;
        deadline.tv_nsec -= 1000000000;
    }

    pthread_mutex_lock(&window->kms.video_lock);
    window->kms.video_dirty = true;
    pthread_cond_signal(&window->kms.video_presenter_cond);
    ok = 0;
    while (window->kms.committed_composition_seq < seq && ok == 0) {
        ok = pthread_cond_timedwait(&window->kms.composition_committed_cond, &window->kms.video_lock, &deadline);
    }
    pthread_mutex_unlock(&window->kms.video_lock);

    // A timeout only means the presenter is slow: the composition is still committed with its next commit.
    return 0;
}

static bool count_modifiers_for_pixel_format(
    UNUSED struct drm_plane *plane,
    UNUSED int index,
    enum pixfmt pixel_format,
    UNUSED uint64_t modifier,
    void *userdata
) {
    struct {
        enum pixfmt format;
        uint64_t *modifiers;
        size_t n_modifiers;
        int index;
    } *context = userdata;

    if (pixel_format == context->format) {
        context->n_modifiers++;
    }

    return true;
}

static bool extract_modifiers_for_pixel_format(
    UNUSED struct drm_plane *plane,
    UNUSED int index,
    enum pixfmt pixel_format,
    uint64_t modifier,
    void *userdata
) {
    struct {
        enum pixfmt format;
        uint64_t *modifiers;
        size_t n_modifiers;
        int index;
    } *context = userdata;

    if (pixel_format == context->format) {
        context->modifiers[context->index++] = modifier;
    }

    return true;
}

static struct render_surface *kms_window_get_render_surface_internal(struct window *window, bool has_size, UNUSED struct vec2i size) {
    struct render_surface *render_surface;

    ASSERT_NOT_NULL(window);

    if (window->render_surface != NULL) {
        return window->render_surface;
    }

    if (!has_size) {
        // Flutter wants a render surface, but hasn't told us the backing store dimensions yet.
        // Just make a good guess about the dimensions.
        LOG_DEBUG("Flutter requested render surface before supplying surface dimensions.\n");
        size = vec2f_round_to_integer(window->display_size);
    }

    enum pixfmt pixel_format;
    if (window->has_forced_pixel_format) {
        pixel_format = window->forced_pixel_format;
    } else {
        // Actually, more devices support ARGB8888 might sometimes not be supported by devices,
        // for example for primary planes. But we can just cast ARGB8888 to XRGB8888 if we need to,
        // and ARGB8888 is still a good default choice because casting XRGB to ARGB might not work,
        // and sometimes we need alpha for overlay planes.
        // Also vulkan doesn't work with XRGB yet so we definitely need to use ARGB to vulkan too.
        pixel_format = PIXFMT_ARGB8888;
    }

    // Possibly populate this with the supported modifiers for this pixel format.
    // If no plane lists modifiers for this pixel format, this will be left at NULL,
    // and egl_gbm_render_surface_new... will create the GBM surface using usage flags
    // (GBM_USE_SCANOUT | GBM_USE_RENDER) instead.
    uint64_t *allowed_modifiers = NULL;
    size_t n_allowed_modifiers = 0;

    // For now just set the supported modifiers for the first plane that supports this pixel format
    // as the allowed modifiers.
    /// TODO: Find a way to rank pixel formats, maybe by number of planes that support them for scanout.
    {
        struct drm_plane *plane;
        for_each_plane_in_drmdev(window->kms.drmdev, plane) {
            if (!(plane->possible_crtcs & window->kms.crtc->bitmask)) {
                // Only query planes that are possible to connect to the CRTC we're using.
                continue;
            }

            if (plane->type != kPrimary_DrmPlaneType && plane->type != kOverlay_DrmPlaneType) {
                // We explicitly only look for primary and overlay planes.
                continue;
            }

            if (!plane->supports_modifiers) {
                // The plane does not have an IN_FORMATS property and does not support
                // explicit modifiers.
                //
                // Calling drm_plane_for_each_modified_format below will segfault.
                continue;
            }

            struct {
                enum pixfmt format;
                uint64_t *modifiers;
                size_t n_modifiers;
                int index;
            } context = {
                .format = pixel_format,
                .modifiers = NULL,
                .n_modifiers = 0,
                .index = 0,
            };

            // First, count the allowed modifiers for this pixel format.
            drm_plane_for_each_modified_format(plane, count_modifiers_for_pixel_format, &context);

            n_allowed_modifiers = context.n_modifiers;
            allowed_modifiers = calloc(n_allowed_modifiers, sizeof(*context.modifiers));
            context.modifiers = allowed_modifiers;

            // Next, fill context.modifiers with the allowed modifiers.
            drm_plane_for_each_modified_format(plane, extract_modifiers_for_pixel_format, &context);
            break;
        }
    }

    if (window->renderer_type == kOpenGL_RendererType) {
        // opengl
#ifdef HAVE_EGL_GLES2
    // EGL_NO_CONFIG_KHR is defined by EGL_KHR_no_config_context.
    #ifndef EGL_KHR_no_config_context
        #error "EGL header definitions for extension EGL_KHR_no_config_context are required."
    #endif

        struct egl_gbm_render_surface *egl_surface = egl_gbm_render_surface_new_with_egl_config(
            window->tracer,
            size,
            gl_renderer_get_gbm_device(window->gl_renderer),
            window->gl_renderer,
            pixel_format,
            EGL_NO_CONFIG_KHR,
            allowed_modifiers,
            n_allowed_modifiers
        );
        if (egl_surface == NULL) {
            LOG_ERROR("Couldn't create EGL GBM rendering surface.\n");
            render_surface = NULL;
        } else {
            render_surface = CAST_RENDER_SURFACE(egl_surface);
        }

#else
        UNREACHABLE();
#endif
    } else {
        ASSUME(window->renderer_type == kVulkan_RendererType);

        // vulkan
#ifdef HAVE_VULKAN
        struct vk_gbm_render_surface *vk_surface =
            vk_gbm_render_surface_new(window->tracer, size, drmdev_get_gbm_device(window->kms.drmdev), window->vk_renderer, pixel_format);
        if (vk_surface == NULL) {
            LOG_ERROR("Couldn't create Vulkan GBM rendering surface.\n");
            render_surface = NULL;
        } else {
            render_surface = CAST_RENDER_SURFACE(vk_surface);
        }
#else
        UNREACHABLE();
#endif
    }

    if (allowed_modifiers != NULL) {
        free(allowed_modifiers);
    }

    window->render_surface = render_surface;
    return render_surface;
}

static struct render_surface *kms_window_get_render_surface(struct window *window, struct vec2i size) {
    ASSERT_NOT_NULL(window);
    return kms_window_get_render_surface_internal(window, true, size);
}

#ifdef HAVE_EGL_GLES2
static bool kms_window_has_egl_surface(struct window *window) {
    if (window->renderer_type == kOpenGL_RendererType) {
        return window->render_surface != NULL;
    } else {
        return false;
    }
}

static EGLSurface kms_window_get_egl_surface(struct window *window) {
    if (window->renderer_type == kOpenGL_RendererType) {
        struct render_surface *render_surface = kms_window_get_render_surface_internal(window, false, VEC2I(0, 0));
        return egl_gbm_render_surface_get_egl_surface(CAST_EGL_GBM_RENDER_SURFACE(render_surface));
    } else {
        return EGL_NO_SURFACE;
    }
}
#endif

static int kms_window_set_cursor_locked(
    // clang-format off
    struct window *window,
    bool has_enabled, bool enabled,
    bool has_kind, enum pointer_kind kind,
    bool has_pos, struct vec2i pos
    // clang-format on
) {
    const struct pointer_icon *icon;
    struct cursor_buffer *cursor;

    if (has_kind) {
        if (window->kms.pointer_icon == NULL || pointer_icon_get_kind(window->kms.pointer_icon) != kind) {
            window->kms.pointer_icon = pointer_icon_for_details(kind, window->pixel_ratio);
            ASSERT_NOT_NULL(window->kms.pointer_icon);
        }
    }

    enabled = has_enabled ? enabled : window->cursor_enabled;
    icon = has_kind ? pointer_icon_for_details(kind, window->pixel_ratio) : window->kms.pointer_icon;
    pos = has_pos ? pos : window->cursor_pos;
    cursor = window->kms.cursor;

    if (enabled && icon == NULL) {
        // default to the arrow icon.
        icon = pointer_icon_for_details(POINTER_KIND_BASIC, window->pixel_ratio);
        ASSERT_NOT_NULL(icon);
    }

    if (window->kms.pointer_icon != icon) {
        window->kms.pointer_icon = icon;
    }

    if (enabled) {
        if (cursor == NULL || icon != cursor->icon) {
            cursor = cursor_buffer_new(window->kms.drmdev, window->kms.pointer_icon, window->rotation);
            if (cursor == NULL) {
                return EIO;
            }

            cursor_buffer_swap_ptrs(&window->kms.cursor, cursor);

            // cursor is created with refcount 1. cursor_buffer_swap_ptrs
            // increases refcount by one. deref here so we don't leak a
            // reference.
            cursor_buffer_unrefp(&cursor);

            // apply the new cursor icon & position by scanning out a new frame.
            window->cursor_pos = pos;
            if (window->composition != NULL) {
                kms_window_push_composition_locked(window, window->composition);
            }
        } else if (has_pos) {
            // apply the new cursor position using drmModeMoveCursor
            window->cursor_pos = pos;

            // if we have a hardware cursor plane, just move the cursor.
            // this is very fast and we can do that a lot of times per frame.
            //
            // if we don't have a hardware cursor plane, we need to do a full commit.
            // However, we can only do one commit per vsync, so if flutter also later
            // wants to present a frame, we wouldn't be able to present it. Even later
            // cursor movements in the same vsync interval we couldn't show on screen anymore.
            //
            // Mutter (GNOME's compositor) has an extra KMS cursor thread with high priority for that purpose.
            if (window->kms.has_cursor_plane) {
                drmdev_move_cursor(window->kms.drmdev, window->kms.crtc->id, vec2i_sub(pos, window->kms.cursor->hotspot));
            } else {
                // for now just don't do anything.
            }
        }
    } else {
        if (window->kms.cursor != NULL) {
            cursor_buffer_unrefp(&window->kms.cursor);
        }
    }

    window->cursor_enabled = enabled;
    return 0;
}

static int dummy_window_push_composition(struct window *window, struct fl_layer_composition *composition);
static struct render_surface *dummy_window_get_render_surface_internal(struct window *window, bool has_size, UNUSED struct vec2i size);
static struct render_surface *dummy_window_get_render_surface(struct window *window, struct vec2i size);

#ifdef HAVE_EGL_GLES2
static bool dummy_window_has_egl_surface(struct window *window);
static EGLSurface dummy_window_get_egl_surface(struct window *window);
#endif

static void dummy_window_deinit(struct window *window);
static int dummy_window_set_cursor_locked(
    // clang-format off
    struct window *window,
    bool has_enabled, bool enabled,
    bool has_kind, enum pointer_kind kind,
    bool has_pos, struct vec2i pos
    // clang-format on
);

MUST_CHECK struct window *dummy_window_new(
    // clang-format off
    struct tracer *tracer,
    struct frame_scheduler *scheduler,
    enum renderer_type renderer_type,
    struct gl_renderer *gl_renderer,
    struct vk_renderer *vk_renderer,
    struct vec2i size,
    bool has_explicit_dimensions, int width_mm, int height_mm,
    bool has_explicit_pixel_ratio, double pixel_ratio,
    double refresh_rate
    // clang-format on
) {
    struct window *window;

    window = malloc(sizeof *window);
    if (window == NULL) {
        return NULL;
    }

    window_init(
        // clang-format off
        window,
        tracer,
        scheduler,
        false, PLANE_TRANSFORM_NONE,
        false, kLandscapeLeft,
        size.x, size.y,
        has_explicit_dimensions, width_mm, height_mm,
        has_explicit_pixel_ratio, pixel_ratio,
        refresh_rate,
        false, PIXFMT_RGB565
        // clang-format on
    );

    window->renderer_type = renderer_type;
    if (gl_renderer != NULL) {
#ifdef HAVE_EGL_GLES2
        window->gl_renderer = gl_renderer_ref(gl_renderer);
#else
        UNREACHABLE();
#endif
    }
    if (vk_renderer != NULL) {
#ifdef HAVE_VULKAN
        window->vk_renderer = vk_renderer_ref(vk_renderer);
#else
        UNREACHABLE();
#endif
    } else {
        window->vk_renderer = NULL;
    }
    window->push_composition = dummy_window_push_composition;
    window->get_render_surface = dummy_window_get_render_surface;
#ifdef HAVE_EGL_GLES2
    window->has_egl_surface = dummy_window_has_egl_surface;
    window->get_egl_surface = dummy_window_get_egl_surface;
#endif
    window->deinit = dummy_window_deinit;
    window->set_cursor_locked = dummy_window_set_cursor_locked;
    return window;
}

static int dummy_window_push_composition(struct window *window, struct fl_layer_composition *composition) {
    window_lock(window);

    /// TODO: Maybe allow to export the layer composition as an image, for testing purposes.
    (void) composition;

    window_unlock(window);

    return 0;
}

static struct render_surface *dummy_window_get_render_surface_internal(struct window *window, bool has_size, UNUSED struct vec2i size) {
    struct render_surface *render_surface;

    ASSERT_NOT_NULL(window);

    if (!has_size) {
        size = vec2f_round_to_integer(window->view_size);
    }

    if (window->render_surface != NULL) {
        return window->render_surface;
    }

    if (window->renderer_type == kOpenGL_RendererType) {
        // opengl
#ifdef HAVE_EGL_GLES2
    // EGL_NO_CONFIG_KHR is defined by EGL_KHR_no_config_context.
    #ifndef EGL_KHR_no_config_context
        #error "EGL header definitions for extension EGL_KHR_no_config_context are required."
    #endif

        struct egl_gbm_render_surface *egl_surface = egl_gbm_render_surface_new_with_egl_config(
            window->tracer,
            size,
            gl_renderer_get_gbm_device(window->gl_renderer),
            window->gl_renderer,
            window->has_forced_pixel_format ? window->forced_pixel_format : PIXFMT_ARGB8888,
            EGL_NO_CONFIG_KHR,
            NULL,
            0
        );
        if (egl_surface == NULL) {
            LOG_ERROR("Couldn't create EGL GBM rendering surface.\n");
            render_surface = NULL;
        } else {
            render_surface = CAST_RENDER_SURFACE(egl_surface);
        }

#else
        UNREACHABLE();
#endif
    } else {
        ASSUME(window->renderer_type == kVulkan_RendererType);

        // vulkan
#ifdef HAVE_VULKAN
        UNIMPLEMENTED();
#else
        UNREACHABLE();
#endif
    }

    window->render_surface = render_surface;
    return render_surface;
}

static struct render_surface *dummy_window_get_render_surface(struct window *window, struct vec2i size) {
    ASSERT_NOT_NULL(window);
    return dummy_window_get_render_surface_internal(window, true, size);
}

#ifdef HAVE_EGL_GLES2
static bool dummy_window_has_egl_surface(struct window *window) {
    ASSERT_NOT_NULL(window);

    if (window->renderer_type == kOpenGL_RendererType) {
        return window->render_surface != NULL;
    } else {
        return false;
    }
}

static EGLSurface dummy_window_get_egl_surface(struct window *window) {
    ASSERT_NOT_NULL(window);

    if (window->renderer_type == kOpenGL_RendererType) {
        struct render_surface *render_surface = dummy_window_get_render_surface_internal(window, false, VEC2I(0, 0));
        return egl_gbm_render_surface_get_egl_surface(CAST_EGL_GBM_RENDER_SURFACE(render_surface));
    } else {
        return EGL_NO_SURFACE;
    }
}
#endif

static void dummy_window_deinit(struct window *window) {
    ASSERT_NOT_NULL(window);

    if (window->render_surface != NULL) {
        surface_unref(CAST_SURFACE(window->render_surface));
    }

    if (window->gl_renderer != NULL) {
#ifdef HAVE_EGL_GLES2
        gl_renderer_unref(window->gl_renderer);
#else
        UNREACHABLE();
#endif
    }

    if (window->vk_renderer != NULL) {
#ifdef HAVE_VULKAN
        vk_renderer_unref(window->vk_renderer);
#else
        UNREACHABLE();
#endif
    }

    window_deinit(window);
}

static int dummy_window_set_cursor_locked(
    // clang-format off
    struct window *window,
    bool has_enabled, bool enabled,
    bool has_kind, enum pointer_kind kind,
    bool has_pos, struct vec2i pos
    // clang-format on
) {
    ASSERT_NOT_NULL(window);

    (void) window;
    (void) has_enabled;
    (void) enabled;
    (void) has_kind;
    (void) kind;
    (void) has_pos;
    (void) pos;

    return 0;
}
