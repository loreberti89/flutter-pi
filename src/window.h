// SPDX-License-Identifier: MIT
/*
 * Window
 *
 * - a window is a 2D rect inside a real, physical display where flutter content can be displayed, and input events can be routed.
 *
 * Copyright (c) 2022, Hannes Winkler <hanneswinkler2000@web.de>
 */

#ifndef _FLUTTERPI_SRC_WINDOW_H
#define _FLUTTERPI_SRC_WINDOW_H

#include "compositor_ng.h"
#include "modesetting.h"
#include "pixel_format.h"
#include "util/refcounting.h"

#include "config.h"

struct surface;
struct window;
struct tracer;
struct frame_scheduler;
struct fl_layer_composition;

struct view_geometry {
    struct vec2f view_size, display_size;
    struct mat3f display_to_view_transform;
    struct mat3f view_to_display_transform;
    double device_pixel_ratio;
};

enum renderer_type { kOpenGL_RendererType, kVulkan_RendererType };

DECLARE_REF_OPS(window)

/**
 * @brief Creates a new KMS window.
 *
 * @param tracer
 * @param scheduler
 * @param render_surface_interface
 * @param has_rotation
 * @param rotation
 * @param has_orientation
 * @param orientation
 * @param has_explicit_dimensions
 * @param width_mm
 * @param height_mm
 * @param has_forced_pixel_format
 * @param forced_pixel_format
 * @param drmdev
 * @param desired_videomode
 * @return struct window* The new KMS window.
 */
struct window *kms_window_new(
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
);

/**
 * Creates a new dummy window.
 *
 * @param tracer The tracer object.
 * @param scheduler The frame scheduler object.
 * @param renderer_type The type of renderer.
 * @param gl_renderer The GL renderer object.
 * @param vk_renderer The Vulkan renderer object.
 * @param size The size of the window.
 * @param has_explicit_dimensions Indicates if the window has explicit dimensions.
 * @param width_mm The width of the window in millimeters.
 * @param height_mm The height of the window in millimeters.
 * @param refresh_rate The refresh rate of the window.
 * @return A pointer to the newly created window.
 */
MUST_CHECK struct window *dummy_window_new(
    struct tracer *tracer,
    struct frame_scheduler *scheduler,
    enum renderer_type renderer_type,
    struct gl_renderer *gl_renderer,
    struct vk_renderer *vk_renderer,
    struct vec2i size,
    bool has_explicit_dimensions,
    int width_mm,
    int height_mm,
    bool has_explicit_pixel_ratio,
    double pixel_ratio,
    double refresh_rate
);

/**
 * @brief Push a new flutter composition to the window, outputting a new frame.
 *
 * @param window The window instance.
 * @param composition The composition that should be presented.
 * @return int Zero if successful, errno-code otherwise.
 */
int window_push_composition(struct window *window, struct fl_layer_composition *composition);

/**
 * @brief Get the current view geometry of this window.
 *
 * @param window The window instance.
 * @return struct view_geometry
 */
struct view_geometry window_get_view_geometry(struct window *window);

/**
 * @brief Returns the vertical refresh rate of the chosen mode & display.
 *
 * @param window The window instance.
 * @return double The refresh rate.
 */
ATTR_PURE double window_get_refresh_rate(struct window *window);

/**
 * @brief Returns the timestamp of the next vblank signal in @param next_vblank_ns_out.
 *
 * @param window The window instance.
 * @param next_vblank_ns_out Next vblank timestamp will be stored here. Must be non-null.
 * @return int Zero if successful, errno-code otherwise.
 */
int window_get_next_vblank(struct window *window, uint64_t *next_vblank_ns_out);

#ifdef HAVE_EGL_GLES2
bool window_has_egl_surface(struct window *window);

EGLSurface window_get_egl_surface(struct window *window);
#endif

/**
 * @brief Gets a render surface, used as the backing store for an engine layer.
 *
 * This only makes sense if there's a single UI (engine) layer. If there's multiple ones, lifetimes become weird.
 *
 */
struct render_surface *window_get_render_surface(struct window *window, struct vec2i size);

bool window_is_cursor_enabled(struct window *window);

int window_set_cursor(
    // clang-format off
    struct window *window,
    bool has_enabled, bool enabled,
    bool has_kind, enum pointer_kind kind,
    bool has_pos, struct vec2i pos
    // clang-format on
);

/**
 * Video layers: decoded video frames scanned out directly on a KMS plane *below* the flutter layers,
 * without rendering them with the GPU. Flutter has to leave the video area transparent.
 *
 * New video frames are presented together with the last flutter composition, so flutter doesn't need to
 * render a new frame for every video frame. A video frame is committed by a presenter thread, never on the
 * caller's thread, and if frames arrive faster than the display can show them, only the newest one is kept.
 *
 * If a video layer can't be presented (no fitting plane, unsupported format or scaling, rotated display),
 * it's marked as failed, the failed callback is called (with the window locked, so it must not call into
 * the window) and the layer isn't presented anymore. The caller should then show the video some other way.
 */
struct window_video_layer;

/**
 * @brief A decoded video frame, as a DRM framebuffer.
 *
 * @ref release is called once the framebuffer is not used anymore, i.e. after it was replaced on screen.
 * It can be called on any thread, possibly with the drmdev locked, so it should only remove the framebuffer
 * directly (drmModeRmFB) and release the frame, not call into the drmdev.
 */
struct window_video_frame {
    uint32_t drm_fb_id;
    enum pixfmt format;
    bool has_modifier;
    uint64_t modifier;

    /// The visible part of the framebuffer, in pixels.
    int32_t src_x, src_y, src_w, src_h;

    void (*release)(void *userdata);
    void *userdata;

    /// Optional, for screenshots (see @ref window_snapshot_video_layers): scales the area @p src_x, @p src_y,
    /// @p src_w, @p src_h (framebuffer pixels) of the frame to @p out_w x @p out_h opaque RGBA8888 pixels in
    /// @p rgba_out. Called on any thread while the frame is held. Returns 0 on success. NULL if the frame can't
    /// be read.
    int (*read_rgba)(void *userdata, double src_x, double src_y, double src_w, double src_h, int out_w, int out_h, uint8_t *rgba_out);
};

typedef void (*window_video_layer_failed_cb_t)(void *userdata);

/**
 * @brief Adds a video layer to the window. Returns NULL if the window doesn't support video layers
 * (not a KMS window).
 */
struct window_video_layer *window_add_video_layer(struct window *window, window_video_layer_failed_cb_t failed_cb, void *userdata);

/**
 * @brief Removes the video layer from the window and from the screen, and releases its frames.
 */
void window_remove_video_layer(struct window *window, struct window_video_layer *layer);

/**
 * @brief Sets where the video is shown.
 *
 * @param rect The video area, in physical pixels of the flutter view (logical pixels * device pixel ratio).
 * @param crop The visible part of the video, as fractions of the video size (0..1), for example for a video wall.
 */
void window_video_layer_set_geometry(
    struct window *window,
    struct window_video_layer *layer,
    bool visible,
    struct aa_rect rect,
    struct aa_rect crop
);

/// Easing of a video layer animation (see @ref window_video_layer_animate_geometry).
enum window_video_layer_curve {
    kVideoLayerCurveLinear = 0,
    kVideoLayerCurveEaseInOutCubic = 1,
};

/**
 * @brief Moves the video from one geometry to another over time, computed for every commit (refresh) by the
 * window itself, so the movement is smooth whatever flutter's frame rate. Before @p start_ns the video is at
 * @p from_rect, after @p start_ns + @p duration_ns at @p to_rect (and stays there). The layer becomes visible.
 * A later @ref window_video_layer_set_geometry or animation replaces it.
 *
 * @param start_ns Start time, CLOCK_MONOTONIC (see get_monotonic_time).
 * @param wait_new_frame Keep the layer hidden until a frame pushed after this call is on it, then raise it above the
 *        other video layers of its z. For a video that comes back after a pause (e.g. another player showed in the
 *        meantime): its last frame is from before and mustn't flash on screen.
 */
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
);

/**
 * @brief Queues a new frame for the video layer. The window takes ownership of the frame (it'll call
 * frame->release), even if the layer has failed.
 */
void window_video_layer_push_frame(struct window *window, struct window_video_layer *layer, const struct window_video_frame *frame);

/**
 * @brief Sets the stacking order of the layer among the video layers (all of them stay below flutter):
 * higher is on top, equal z keeps creation order. Default 0.
 */
void window_video_layer_set_z(struct window *window, struct window_video_layer *layer, int z);

/**
 * @brief True if the video layer has failed (see @ref window_video_layer_failed_cb_t).
 */
bool window_video_layer_has_failed(struct window *window, struct window_video_layer *layer);

/**
 * @brief A video layer as it is on screen, for a screenshot (see @ref window_snapshot_video_layers).
 */
struct window_video_snapshot {
    /// The area the video covers, in physical pixels of the flutter view (as given to the layer).
    struct aa_rect rect;

    /// The picture shown in @ref rect, @ref width x @ref height opaque RGBA8888 pixels. NULL if the frame
    /// can't be read: the area is then unknown (e.g. black).
    uint8_t *rgba;
    int width, height;
};

/**
 * @brief Reads the video layers as they are on screen, bottom-most first: where each one is, and its current
 * picture scaled by @p scale (1 = one pixel per physical pixel of the flutter view).
 *
 * Done on the calling thread, outside the window lock (the frames are held meanwhile). Returns 0 and sets
 * @p snapshots_out (free it with @ref window_video_snapshots_free) and @p n_snapshots_out, which is 0 if no
 * video is on screen or the window has no video layers.
 */
int window_snapshot_video_layers(
    struct window *window,
    double scale,
    struct window_video_snapshot **snapshots_out,
    size_t *n_snapshots_out
);

void window_video_snapshots_free(struct window_video_snapshot *snapshots, size_t n_snapshots);

#endif  // _FLUTTERPI_SRC_WINDOW_H
