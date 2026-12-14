// SPDX-License-Identifier: MIT
/*
 * WPE WebKit web views.
 *
 * Each view is a WebKitWebView rendering into linear GBM buffers that we hand out through the WPEBackend-fdo
 * dmabuf pool. Linear XRGB8888 buffers can be scanned out by the display controller directly, so a page is
 * shown on a KMS plane below flutter (a window video layer, like the gstreamer video player's plane mode)
 * without any copy. If the plane isn't available (rotated display, no free plane), the same buffers are
 * shown as a flutter texture instead.
 *
 * WebKit runs on its own thread, iterating the default GMainContext (flutter-pi doesn't use glib).
 * All WebKit/WPE calls and all buffer bookkeeping happen on that thread.
 *
 * Method channel "flutter-pi/wpeWebView" (standard method codec):
 *   create {url, width, height, scale} -> {viewId, textureId}
 *       width/height: CSS viewport size; scale: device pixels per CSS pixel. The buffer is capped to
 *       MAX_PIXELS and zoomed by an integer factor above 1, so the page keeps its CSS layout.
 *   loadUrl {viewId, url}, reload {viewId}, dispose {viewId}
 *   setPlaneMode {viewId, enabled} -> bool (false: plane not available, use the texture)
 *   setGeometry {viewId, visible, rect: [x, y, w, h], crop: [x, y, w, h]}
 *       rect in physical pixels of the flutter view, crop as fractions of the page.
 * Events, as method calls on "flutter-pi/wpeWebView/events": planeFallback {viewId}, loadFailed {viewId, error},
 * loaded {viewId} (a load finished without errors).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <drm_fourcc.h>
#include <gbm.h>
#include <xf86drmMode.h>

#include <wpe/fdo.h>
#include <wpe/wpebackend-fdo-version.h>
#include <wpe/unstable/fdo-dmabuf.h>
#include <wpe/webkit.h>

#include "flutter-pi.h"
#include "gl_renderer.h"
#include "gles.h"
#include "platformchannel.h"
#include "pluginregistry.h"
#include "texture_registry.h"
#include "util/asserts.h"
#include "util/cloexec.h"
#include "util/geometry.h"
#include "util/logging.h"
#include "util/refcounting.h"
#include "window.h"

#define CHANNEL "flutter-pi/wpeWebView"
#define EVENTS_CHANNEL "flutter-pi/wpeWebView/events"

/// Pages are rendered with at most this many pixels (Full HD) and scaled up by the display: rendering
/// bigger pages saturates the Raspberry Pi 4 GPU.
#define MAX_PIXELS (1920 * 1080)


struct view;

/// A buffer of the dmabuf pool. Lives until the pool destroyed it and it isn't shown anymore.
struct entry {
    struct view *view;
    struct wpe_dmabuf_pool_entry *pool_entry;  // NULL once the pool destroyed it
    struct gbm_bo *bo;
    int fd;
    uint32_t fb_id;

    // Only for texture mode, created on first use.
    EGLImageKHR image;
    GLuint texture;

    bool in_use;  // shown on the plane or in the texture
};

struct view {
    refcount_t n_refs;
    int64_t id;
    struct flutterpi *flutterpi;

    // Only touched on the WebKit thread.
    struct wpe_view_backend_dmabuf_pool_fdo *pool;
    struct wpe_view_backend_dmabuf_pool_fdo *pool_to_destroy;
    GPtrArray *entries;  // every live entry of this view
    WebKitWebView *web_view;
    int width, height;  // buffer size in pixels
    double zoom;
    bool awaiting_frame_complete;
    int64_t last_frame_complete_us;
    bool load_failed;
    guint frame_complete_timeout;
    bool destroyed;

    // Shared between threads, under lock.
    pthread_mutex_t lock;
    char *url;
    struct window *window;
    struct window_video_layer *layer;
    struct texture *texture;
    atomic_bool plane_failed;
};

static struct {
    struct flutterpi *flutterpi;
    pthread_mutex_t lock;
    bool started;
    bool start_failed;
    pthread_t thread;
    GMainContext *context;
    pthread_cond_t ready_cond;
    bool ready;

    struct gbm_device *gbm;
    int drm_fd;
    EGLDisplay egl_display;
    EGLContext egl_context;
    PFNEGLCREATEIMAGEKHRPROC egl_create_image;
    PFNEGLDESTROYIMAGEKHRPROC egl_destroy_image;
    PFNGLEGLIMAGETARGETTEXTURE2DOESPROC gl_egl_image_target_texture_2d;

    // Views by id, only touched on the platform thread.
    struct view **views;
    size_t n_views;
    int64_t next_id;
} plugin;

static void view_destroy(struct view *view) {
    pthread_mutex_destroy(&view->lock);
    free(view->url);
    free(view);
}

DEFINE_STATIC_REF_OPS(view, n_refs)

// ---------------------------------------------------------------------------------------------------------
// WebKit thread
// ---------------------------------------------------------------------------------------------------------

static void *webkit_thread_main(void *arg) {
    GMainLoop *loop;
    (void) arg;

    // WebKit treats the thread that first uses it as its main thread, iterating the default main context.
    g_main_context_acquire(plugin.context);

    wpe_loader_init("libWPEBackend-fdo-1.0.so.1");
    bool ok = wpe_fdo_initialize_dmabuf();

    pthread_mutex_lock(&plugin.lock);
    plugin.ready = true;
    plugin.start_failed = !ok;
    pthread_cond_broadcast(&plugin.ready_cond);
    pthread_mutex_unlock(&plugin.lock);

    if (!ok) {
        LOG_ERROR("WPE: wpe_fdo_initialize_dmabuf failed. Web views are not available.\n");
        g_main_context_release(plugin.context);
        return NULL;
    }

    loop = g_main_loop_new(plugin.context, FALSE);
    g_main_loop_run(loop);
    g_main_loop_unref(loop);
    g_main_context_release(plugin.context);
    return NULL;
}

/// Starts the WebKit thread on first use. Returns false if web views can't be used.
static bool ensure_started(void) {
    bool ok;

    pthread_mutex_lock(&plugin.lock);
    if (!plugin.started) {
        plugin.started = true;
        plugin.context = g_main_context_default();
        if (pthread_create(&plugin.thread, NULL, webkit_thread_main, NULL) != 0) {
            plugin.ready = true;
            plugin.start_failed = true;
        } else {
            pthread_setname_np(plugin.thread, "wpe-webview");
        }
    }
    while (!plugin.ready) {
        pthread_cond_wait(&plugin.ready_cond, &plugin.lock);
    }
    ok = !plugin.start_failed;
    pthread_mutex_unlock(&plugin.lock);
    return ok;
}

/// Runs [fn] on the WebKit thread, taking a reference on [view] for it.
static void run_on_webkit_thread(struct view *view, GSourceFunc fn) {
    g_main_context_invoke_full(plugin.context, G_PRIORITY_DEFAULT, fn, view_ref(view), view_unref_void);
}

static bool make_gl_current(void) {
    return eglMakeCurrent(plugin.egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE, plugin.egl_context) == EGL_TRUE;
}

static void send_event_on_platform_thread(const char *method, int64_t view_id, const char *error);

static void entry_free(struct entry *entry) {
    if (entry->texture != 0 || entry->image != EGL_NO_IMAGE_KHR) {
        if (make_gl_current()) {
            if (entry->texture != 0) {
                glDeleteTextures(1, &entry->texture);
            }
            if (entry->image != EGL_NO_IMAGE_KHR) {
                plugin.egl_destroy_image(plugin.egl_display, entry->image);
            }
        }
    }
    if (entry->fb_id != 0) {
        drmModeRmFB(plugin.drm_fd, entry->fb_id);
    }
    if (entry->fd >= 0) {
        close(entry->fd);
    }
    if (entry->bo != NULL) {
        gbm_bo_destroy(entry->bo);
    }
    if (entry->view->entries != NULL) {
        g_ptr_array_remove_fast(entry->view->entries, entry);
    }
    view_unref(entry->view);
    free(entry);
}

static gboolean on_frame_complete_timeout(gpointer userdata) {
    struct view *view = userdata;

    view->frame_complete_timeout = 0;
    if (view->awaiting_frame_complete && !view->destroyed) {
        view->awaiting_frame_complete = false;
        view->last_frame_complete_us = g_get_monotonic_time();
        wpe_view_backend_dmabuf_pool_fdo_dispatch_frame_complete(view->pool);
    }
    return G_SOURCE_REMOVE;
}

/// WebKit renders the next frame once told the last one is complete. That's done at the display refresh
/// rate: waiting for the shown buffer to be released (one refresh later) would halve the page frame rate
/// whenever other planes (a video) keep the display busy, and not waiting at all would render frames that
/// never reach the screen.
static void schedule_frame_complete(struct view *view) {
    double refresh_rate = view->window != NULL ? window_get_refresh_rate(view->window) : 0;
    int64_t period_us = (int64_t) (1e6 / (refresh_rate >= 10 ? refresh_rate : 60.0));
    int64_t delay_us = view->last_frame_complete_us + period_us - g_get_monotonic_time();

    view->awaiting_frame_complete = true;
    if (view->frame_complete_timeout == 0) {
        view->frame_complete_timeout = g_timeout_add(MAX(0, delay_us) / 1000, on_frame_complete_timeout, view);
    }
}

/// On the WebKit thread: a shown buffer was replaced on screen. WebKit may reuse it and render the next frame.
static gboolean on_entry_released_idle(gpointer userdata) {
    struct entry *entry = userdata;
    struct view *view = entry->view;

    entry->in_use = false;
    if (entry->pool_entry == NULL) {
        entry_free(entry);
        return G_SOURCE_REMOVE;
    }

    if (!view->destroyed) {
        wpe_view_backend_dmabuf_pool_fdo_dispatch_release_entry(view->pool, entry->pool_entry);
    }
    return G_SOURCE_REMOVE;
}

/// Called on any thread (possibly with the drmdev or the window locked): only hands over to the WebKit thread.
static void on_plane_frame_release(void *userdata) {
    g_main_context_invoke(plugin.context, on_entry_released_idle, userdata);
}

static void on_texture_frame_destroy(const struct texture_frame *frame, void *userdata) {
    (void) frame;
    g_main_context_invoke(plugin.context, on_entry_released_idle, userdata);
}

static struct wpe_dmabuf_pool_entry *on_create_entry(void *userdata) {
    struct view *view = userdata;
    struct entry *entry;
    uint64_t modifier = DRM_FORMAT_MOD_LINEAR;
    uint32_t handles[4] = { 0 }, pitches[4] = { 0 }, offsets[4] = { 0 };
    int ok;

    entry = calloc(1, sizeof *entry);
    if (entry == NULL) {
        return NULL;
    }
    entry->fd = -1;
    entry->image = EGL_NO_IMAGE_KHR;
    entry->view = view_ref(view);
    g_ptr_array_add(view->entries, entry);

    entry->bo = gbm_bo_create_with_modifiers2(
        plugin.gbm,
        view->width,
        view->height,
        DRM_FORMAT_XRGB8888,
        &modifier,
        1,
        GBM_BO_USE_RENDERING | GBM_BO_USE_SCANOUT
    );
    if (entry->bo == NULL) {
        LOG_ERROR("WPE: couldn't allocate a %dx%d page buffer.\n", view->width, view->height);
        goto fail;
    }

    entry->fd = gbm_bo_get_fd(entry->bo);
    if (entry->fd < 0) {
        goto fail;
    }

    handles[0] = gbm_bo_get_handle(entry->bo).u32;
    pitches[0] = gbm_bo_get_stride(entry->bo);
    ok = drmModeAddFB2(plugin.drm_fd, view->width, view->height, DRM_FORMAT_XRGB8888, handles, pitches, offsets, &entry->fb_id, 0);
    if (ok < 0) {
        // Not fatal: the buffer can still be shown as a texture.
        LOG_ERROR("WPE: couldn't add page buffer as DRM framebuffer. drmModeAddFB2: %s\n", strerror(errno));
        entry->fb_id = 0;
    }

    struct wpe_dmabuf_pool_entry_init init = {
        .width = view->width,
        .height = view->height,
        .format = DRM_FORMAT_XRGB8888,
        .num_planes = 1,
        .fds = { entry->fd },
        .strides = { pitches[0] },
        .offsets = { 0 },
        .modifiers = { DRM_FORMAT_MOD_LINEAR },
    };
    entry->pool_entry = wpe_dmabuf_pool_entry_create(&init);
    if (entry->pool_entry == NULL) {
        goto fail;
    }
    wpe_dmabuf_pool_entry_set_user_data(entry->pool_entry, entry);
    return entry->pool_entry;

fail:
    entry_free(entry);
    return NULL;
}

static void on_destroy_entry(void *userdata, struct wpe_dmabuf_pool_entry *pool_entry) {
    struct entry *entry = wpe_dmabuf_pool_entry_get_user_data(pool_entry);
    (void) userdata;

    wpe_dmabuf_pool_entry_destroy(pool_entry);
    if (entry == NULL) {
        return;
    }
    entry->pool_entry = NULL;
    // A buffer still on screen is freed once it's released.
    if (!entry->in_use) {
        entry_free(entry);
    }
}

/// Wraps the entry's buffer into a GL texture for flutter (texture mode only).
static bool entry_ensure_texture(struct entry *entry) {
    if (entry->texture != 0) {
        return true;
    }
    if (!make_gl_current()) {
        return false;
    }

    EGLint attribs[] = {
        EGL_WIDTH,
        entry->view->width,
        EGL_HEIGHT,
        entry->view->height,
        EGL_LINUX_DRM_FOURCC_EXT,
        DRM_FORMAT_XRGB8888,
        EGL_DMA_BUF_PLANE0_FD_EXT,
        entry->fd,
        EGL_DMA_BUF_PLANE0_OFFSET_EXT,
        0,
        EGL_DMA_BUF_PLANE0_PITCH_EXT,
        (EGLint) gbm_bo_get_stride(entry->bo),
        EGL_NONE,
    };
    entry->image = plugin.egl_create_image(plugin.egl_display, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, NULL, attribs);
    if (entry->image == EGL_NO_IMAGE_KHR) {
        LOG_ERROR("WPE: couldn't import page buffer as EGLImage.\n");
        return false;
    }

    glGenTextures(1, &entry->texture);
    glBindTexture(GL_TEXTURE_2D, entry->texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    plugin.gl_egl_image_target_texture_2d(GL_TEXTURE_2D, entry->image);
    glBindTexture(GL_TEXTURE_2D, 0);
    glFlush();
    return true;
}

/// WebKit finished rendering a frame into [pool_entry]: show it on the plane, or in the texture.
static void on_commit_entry(void *userdata, struct wpe_dmabuf_pool_entry *pool_entry) {
    struct view *view = userdata;
    struct entry *entry = wpe_dmabuf_pool_entry_get_user_data(pool_entry);
    bool shown = false;
    schedule_frame_complete(view);

    entry->in_use = true;

    pthread_mutex_lock(&view->lock);
    if (view->layer != NULL && !atomic_load(&view->plane_failed) && entry->fb_id != 0) {
        struct window_video_frame frame = {
            .drm_fb_id = entry->fb_id,
            .format = PIXFMT_XRGB8888,
            .has_modifier = false,
            .modifier = DRM_FORMAT_MOD_LINEAR,
            .src_x = 0,
            .src_y = 0,
            .src_w = view->width,
            .src_h = view->height,
            .release = on_plane_frame_release,
            .userdata = entry,
        };
        window_video_layer_push_frame(view->window, view->layer, &frame);
        shown = true;
    } else if (view->layer == NULL && view->texture != NULL && entry_ensure_texture(entry)) {
        struct texture_frame frame = {
            .gl = {
                .target = GL_TEXTURE_2D,
                .name = entry->texture,
                .format = GL_RGBA8_OES,
                .width = view->width,
                .height = view->height,
            },
            .destroy = on_texture_frame_destroy,
            .userdata = entry,
        };
        shown = texture_push_frame(view->texture, &frame) == 0;
    }
    pthread_mutex_unlock(&view->lock);

    if (!shown) {
        // Nowhere to show it: hand it right back.
        on_entry_released_idle(entry);
    }
}

static const struct wpe_view_backend_dmabuf_pool_fdo_client pool_client = {
    .create_entry = on_create_entry,
    .destroy_entry = on_destroy_entry,
    .commit_entry = on_commit_entry,
};

static gboolean on_load_failed(WebKitWebView *web_view, WebKitLoadEvent event, gchar *uri, GError *error, gpointer userdata) {
    struct view *view = userdata;
    (void) web_view;
    (void) event;

    LOG_ERROR("WPE: couldn't load %s: %s\n", uri, error->message);
    view->load_failed = true;
    send_event_on_platform_thread("loadFailed", view->id, error->message);
    return FALSE;
}

static void on_load_changed(WebKitWebView *web_view, WebKitLoadEvent event, gpointer userdata) {
    struct view *view = userdata;
    (void) web_view;

    if (event == WEBKIT_LOAD_STARTED) {
        view->load_failed = false;
    } else if (event == WEBKIT_LOAD_FINISHED && !view->load_failed) {
        send_event_on_platform_thread("loaded", view->id, NULL);
    }
}

static gboolean reload_after_crash(gpointer userdata) {
    struct view *view = userdata;
    if (!view->destroyed) {
        webkit_web_view_reload(view->web_view);
    }
    return G_SOURCE_REMOVE;
}

static void on_web_process_terminated(WebKitWebView *web_view, WebKitWebProcessTerminationReason reason, gpointer userdata) {
    struct view *view = userdata;
    (void) web_view;

    LOG_ERROR("WPE: web process of view %" PRId64 " terminated (reason %d). Reloading.\n", view->id, (int) reason);
    g_timeout_add_full(G_PRIORITY_DEFAULT, 2000, reload_after_crash, view_ref(view), view_unref_void);
}

static char *view_dup_url(struct view *view);

/// wpe_view_backend_dmabuf_pool_fdo_destroy of WPEBackend-fdo 1.16 destroys the view backend twice (the
/// second time after it was freed) and crashes. Does what it means to do: destroy the view backend once, then
/// delete the client bundle (C++, through its virtual deleting destructor) and the pool, laid out as
/// { ClientBundle *clientBundle; struct wpe_view_backend *backend; }.
static void destroy_dmabuf_pool(struct wpe_view_backend_dmabuf_pool_fdo *pool) {
#if WPE_FDO_MAJOR_VERSION == 1 && WPE_FDO_MINOR_VERSION == 16
    struct pool_layout {
        void *client_bundle;
        struct wpe_view_backend *backend;
    } *layout = (struct pool_layout *) pool;

    wpe_view_backend_destroy(layout->backend);
    if (layout->client_bundle != NULL) {
        void (**vtable)(void *) = *(void (***)(void *)) layout->client_bundle;
        vtable[1](layout->client_bundle);
    }
    free(pool);
#else
    wpe_view_backend_dmabuf_pool_fdo_destroy(pool);
#endif
}

/// The pool belongs to the WebKit backend, which destroys it (and its entries) when the web view goes away.
static void destroy_pool(gpointer userdata) {
    struct view *view = userdata;
    destroy_dmabuf_pool(view->pool_to_destroy);
    view->pool_to_destroy = NULL;
    view_unref(view);
}

static gboolean create_on_webkit_thread(gpointer userdata) {
    struct view *view = userdata;
    struct wpe_view_backend *backend;

    view->entries = g_ptr_array_new();

    view->pool = wpe_view_backend_dmabuf_pool_fdo_create(&pool_client, view, view->width, view->height);
    if (view->pool == NULL) {
        LOG_ERROR("WPE: couldn't create the view backend.\n");
        send_event_on_platform_thread("loadFailed", view->id, "backend");
        view->destroyed = true;
        return G_SOURCE_REMOVE;
    }
    backend = wpe_view_backend_dmabuf_pool_fdo_get_view_backend(view->pool);
    wpe_view_backend_add_activity_state(
        backend,
        wpe_view_activity_state_visible | wpe_view_activity_state_focused | wpe_view_activity_state_in_window
    );

    view->pool_to_destroy = view->pool;
    WebKitWebViewBackend *wk_backend = webkit_web_view_backend_new(backend, destroy_pool, view_ref(view));
    WebKitSettings *settings = webkit_settings_new_with_settings(
        "enable-developer-extras",
        FALSE,
        "enable-page-cache",
        FALSE,
        "media-playback-requires-user-gesture",
        FALSE,
        NULL
    );
    // Creating the view starts the WebKit processes: they must not inherit a video decoder we have open.
    fds_set_cloexec();
    view->web_view = WEBKIT_WEB_VIEW(g_object_new(WEBKIT_TYPE_WEB_VIEW, "backend", wk_backend, "settings", settings, NULL));
    g_object_unref(settings);

    // Black instead of transparent while the page loads.
    WebKitColor black = { .red = 0, .green = 0, .blue = 0, .alpha = 1 };
    webkit_web_view_set_background_color(view->web_view, &black);
    webkit_web_view_set_zoom_level(view->web_view, view->zoom);

    g_signal_connect(view->web_view, "load-failed", G_CALLBACK(on_load_failed), view);
    g_signal_connect(view->web_view, "load-changed", G_CALLBACK(on_load_changed), view);
    g_signal_connect(view->web_view, "web-process-terminated", G_CALLBACK(on_web_process_terminated), view);

    char *url = view_dup_url(view);
    if (url != NULL) {
        webkit_web_view_load_uri(view->web_view, url);
        free(url);
    }
    return G_SOURCE_REMOVE;
}

static char *view_dup_url(struct view *view) {
    pthread_mutex_lock(&view->lock);
    char *url = strdup(view->url);
    pthread_mutex_unlock(&view->lock);
    return url;
}

static gboolean load_url_on_webkit_thread(gpointer userdata) {
    struct view *view = userdata;
    if (!view->destroyed && view->web_view != NULL) {
        char *url = view_dup_url(view);
        if (url != NULL) {
            webkit_web_view_load_uri(view->web_view, url);
            free(url);
        }
    }
    return G_SOURCE_REMOVE;
}

static gboolean reload_on_webkit_thread(gpointer userdata) {
    struct view *view = userdata;
    if (!view->destroyed && view->web_view != NULL) {
        webkit_web_view_reload(view->web_view);
    }
    return G_SOURCE_REMOVE;
}

static gboolean destroy_on_webkit_thread(gpointer userdata) {
    struct view *view = userdata;

    view->destroyed = true;
    if (view->frame_complete_timeout != 0) {
        g_source_remove(view->frame_complete_timeout);
        view->frame_complete_timeout = 0;
    }
    if (view->web_view != NULL) {
        // Dropping the last reference isn't enough: WebKit keeps the web view (and so the web process, ~200 MB,
        // and the pool buffers in CMA) alive. Terminate the web process first, without the crash handler
        // reloading it, then release the view, which destroys the backend, the pool and its entries.
        g_signal_handlers_disconnect_by_data(view->web_view, view);
        webkit_web_view_terminate_web_process(view->web_view);
        g_object_unref(view->web_view);
        view->web_view = NULL;
    }

    // WebKit doesn't reliably destroy the pool (and its entries) even then: free the buffers ourselves. The
    // pool entry objects are detached from them; if the pool destroys them later, on_destroy_entry finds no
    // entry. Buffers still on screen are freed when they're released.
    if (view->entries != NULL) {
        GPtrArray *entries = view->entries;
        view->entries = NULL;
        for (guint i = 0; i < entries->len; i++) {
            struct entry *entry = g_ptr_array_index(entries, i);
            if (entry->pool_entry != NULL) {
                wpe_dmabuf_pool_entry_set_user_data(entry->pool_entry, NULL);
                entry->pool_entry = NULL;
            }
            if (!entry->in_use) {
                entry_free(entry);
            }
        }
        g_ptr_array_unref(entries);
    }
    view->pool = NULL;
    return G_SOURCE_REMOVE;
}

// ---------------------------------------------------------------------------------------------------------
// Platform thread
// ---------------------------------------------------------------------------------------------------------

struct event {
    char method[32];
    int64_t view_id;
    char *error;
};

static int send_event(void *userdata) {
    struct event *event = userdata;

    if (event->error != NULL) {
        platch_call_std(
            EVENTS_CHANNEL,
            event->method,
            &STDMAP2(STDSTRING("viewId"), STDINT64(event->view_id), STDSTRING("error"), STDSTRING(event->error)),
            NULL,
            NULL
        );
    } else {
        platch_call_std(EVENTS_CHANNEL, event->method, &STDMAP1(STDSTRING("viewId"), STDINT64(event->view_id)), NULL, NULL);
    }
    free(event->error);
    free(event);
    return 0;
}

static void send_event_on_platform_thread(const char *method, int64_t view_id, const char *error) {
    struct event *event = calloc(1, sizeof *event);
    if (event == NULL) {
        return;
    }
    strncpy(event->method, method, sizeof event->method - 1);
    event->view_id = view_id;
    event->error = error != NULL ? strdup(error) : NULL;
    if (flutterpi_post_platform_task(send_event, event) != 0) {
        free(event->error);
        free(event);
    }
}

/// Called with the window locked: must not call into the window.
static void on_plane_failed(void *userdata) {
    struct view *view = userdata;
    atomic_store(&view->plane_failed, true);
    send_event_on_platform_thread("planeFallback", view->id, NULL);
}

static struct view *find_view(int64_t id) {
    for (size_t i = 0; i < plugin.n_views; i++) {
        if (plugin.views[i]->id == id) {
            return plugin.views[i];
        }
    }
    return NULL;
}

static struct view *get_view_arg(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    const struct raw_std_value *id;
    struct view *view = NULL;

    if (raw_std_value_is_map(arg)) {
        id = raw_std_map_find_str(arg, "viewId");
        if (id != NULL && raw_std_value_is_int(id)) {
            view = find_view(raw_std_value_as_int(id));
        }
    }
    if (view == NULL) {
        platch_respond_illegal_arg_std(responsehandle, "Expected `arg['viewId']` to be a valid view id.");
    }
    return view;
}

static bool get_number(const struct raw_std_value *map, const char *key, double *out) {
    const struct raw_std_value *value = raw_std_map_find_str(map, key);
    if (value == NULL) {
        return false;
    } else if (raw_std_value_is_float64(value)) {
        *out = raw_std_value_as_float64(value);
    } else if (raw_std_value_is_int(value)) {
        *out = (double) raw_std_value_as_int(value);
    } else {
        return false;
    }
    return true;
}

static bool get_rect(const struct raw_std_value *map, const char *key, struct aa_rect *rect_out) {
    const struct raw_std_value *list = raw_std_map_find_str(map, key);
    double values[4];

    if (list == NULL || !raw_std_value_is_list(list) || raw_std_list_get_size(list) != 4) {
        return false;
    }
    for (size_t i = 0; i < 4; i++) {
        const struct raw_std_value *value = raw_std_list_get_nth_element(list, i);
        if (raw_std_value_is_float64(value)) {
            values[i] = raw_std_value_as_float64(value);
        } else if (raw_std_value_is_int(value)) {
            values[i] = (double) raw_std_value_as_int(value);
        } else {
            return false;
        }
    }
    *rect_out = (struct aa_rect){ .offset = VEC2F(values[0], values[1]), .size = VEC2F(values[2], values[3]) };
    return true;
}

static char *get_url_arg(const struct raw_std_value *arg) {
    const struct raw_std_value *url = raw_std_map_find_str(arg, "url");
    if (url == NULL || !raw_std_value_is_string(url)) {
        return NULL;
    }
    return raw_std_string_dup(url);
}

static bool ensure_gl_setup(void) {
    struct gl_renderer *renderer;

    if (plugin.egl_context != EGL_NO_CONTEXT) {
        return true;
    }
    if (!flutterpi_has_gl_renderer(plugin.flutterpi)) {
        return false;
    }
    renderer = flutterpi_get_gl_renderer(plugin.flutterpi);
    plugin.egl_display = gl_renderer_get_egl_display(renderer);
    plugin.egl_create_image = (PFNEGLCREATEIMAGEKHRPROC) gl_renderer_get_proc_address(renderer, "eglCreateImageKHR");
    plugin.egl_destroy_image = (PFNEGLDESTROYIMAGEKHRPROC) gl_renderer_get_proc_address(renderer, "eglDestroyImageKHR");
    plugin.gl_egl_image_target_texture_2d =
        (PFNGLEGLIMAGETARGETTEXTURE2DOESPROC) gl_renderer_get_proc_address(renderer, "glEGLImageTargetTexture2DOES");
    if (plugin.egl_create_image == NULL || plugin.egl_destroy_image == NULL || plugin.gl_egl_image_target_texture_2d == NULL) {
        return false;
    }
    plugin.egl_context = gl_renderer_create_context(renderer);
    return plugin.egl_context != EGL_NO_CONTEXT;
}

static int on_create(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view, **views;
    double width, height, scale;
    char *url;

    if (!raw_std_value_is_map(arg) || !get_number(arg, "width", &width) || !get_number(arg, "height", &height) || width < 1 ||
        height < 1) {
        return platch_respond_illegal_arg_std(responsehandle, "Expected `arg['width']` and `arg['height']` to be positive numbers.");
    }
    if (!get_number(arg, "scale", &scale) || scale <= 0) {
        scale = 1.0;
    }
    url = get_url_arg(arg);
    if (url == NULL) {
        return platch_respond_illegal_arg_std(responsehandle, "Expected `arg['url']` to be a string.");
    }

    if (plugin.gbm == NULL || !ensure_gl_setup() || !ensure_started()) {
        free(url);
        return platch_respond_error_std(responsehandle, "unavailable", "WPE web views are not available on this device.", &STDNULL);
    }

    // Render with at most MAX_PIXELS pixels; the page keeps its CSS layout through the zoom.
    double pixels = width * height * scale * scale;
    if (pixels > MAX_PIXELS) {
        scale *= sqrt(MAX_PIXELS / pixels);
    }
    // A fractional zoom above 1 makes WebKit repaint everything on the CPU (about a third slower on a
    // Raspberry Pi 4): use the integer zoom below and let the plane scale the rest.
    if (scale > 1.0) {
        scale = floor(scale);
    }

    view = calloc(1, sizeof *view);
    views = realloc(plugin.views, (plugin.n_views + 1) * sizeof *views);
    if (view == NULL || views == NULL) {
        free(view);
        free(url);
        return platch_respond_native_error_std(responsehandle, ENOMEM);
    }
    plugin.views = views;

    view->n_refs = REFCOUNT_INIT_1;
    view->id = plugin.next_id++;
    view->flutterpi = plugin.flutterpi;
    view->width = MAX(1, (int) lround(width * scale));
    view->height = MAX(1, (int) lround(height * scale));
    view->zoom = (double) view->width / width;
    view->url = url;
    view->window = flutterpi_get_main_window(plugin.flutterpi);
    pthread_mutex_init(&view->lock, NULL);

    view->texture = flutterpi_create_texture(plugin.flutterpi);
    if (view->texture == NULL) {
        view_unref(view);
        return platch_respond_native_error_std(responsehandle, ENOMEM);
    }

    plugin.views[plugin.n_views++] = view;
    LOG_DEBUG("WPE: view %" PRId64 " %dx%d (zoom %.2f): %s\n", view->id, view->width, view->height, view->zoom, view->url);

    run_on_webkit_thread(view, create_on_webkit_thread);

    return platch_respond_success_std(
        responsehandle,
        &STDMAP2(STDSTRING("viewId"), STDINT64(view->id), STDSTRING("textureId"), STDINT64(texture_get_id(view->texture)))
    );
}

static int on_load_url(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view = get_view_arg(arg, responsehandle);
    char *url;

    if (view == NULL) {
        return 0;
    }
    url = get_url_arg(arg);
    if (url == NULL) {
        return platch_respond_illegal_arg_std(responsehandle, "Expected `arg['url']` to be a string.");
    }

    pthread_mutex_lock(&view->lock);
    char *old = view->url;
    view->url = url;
    pthread_mutex_unlock(&view->lock);
    free(old);
    run_on_webkit_thread(view, load_url_on_webkit_thread);
    return platch_respond_success_std(responsehandle, &STDNULL);
}

static int on_reload(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view = get_view_arg(arg, responsehandle);
    if (view == NULL) {
        return 0;
    }
    run_on_webkit_thread(view, reload_on_webkit_thread);
    return platch_respond_success_std(responsehandle, &STDNULL);
}

static void set_plane_mode(struct view *view, bool enabled) {
    struct window_video_layer *old_layer = NULL, *new_layer = NULL;

    if (enabled && view->window != NULL) {
        new_layer = window_add_video_layer(view->window, on_plane_failed, view);
        if (new_layer != NULL) {
            // Web pages are usually placed over a video (e.g. a page in a corner of a video zone).
            window_video_layer_set_z(view->window, new_layer, 1);
        }
    }

    pthread_mutex_lock(&view->lock);
    old_layer = view->layer;
    view->layer = new_layer;
    atomic_store(&view->plane_failed, false);
    pthread_mutex_unlock(&view->lock);

    if (old_layer != NULL) {
        window_remove_video_layer(view->window, old_layer);
    }
}

static int on_set_plane_mode(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    const struct raw_std_value *enabled;
    struct view *view = get_view_arg(arg, responsehandle);

    if (view == NULL) {
        return 0;
    }
    enabled = raw_std_map_find_str(arg, "enabled");
    if (enabled == NULL || !raw_std_value_is_bool(enabled)) {
        return platch_respond_illegal_arg_std(responsehandle, "Expected `arg['enabled']` to be a bool.");
    }

    set_plane_mode(view, raw_std_value_as_bool(enabled));
    bool ok = !raw_std_value_as_bool(enabled) || view->layer != NULL;
    return platch_respond_success_std(responsehandle, &STDBOOL(ok));
}

static int on_set_geometry(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    const struct raw_std_value *visible;
    struct aa_rect rect, crop;
    struct view *view = get_view_arg(arg, responsehandle);

    if (view == NULL) {
        return 0;
    }
    visible = raw_std_map_find_str(arg, "visible");
    if (visible == NULL || !raw_std_value_is_bool(visible) || !get_rect(arg, "rect", &rect) || !get_rect(arg, "crop", &crop)) {
        return platch_respond_illegal_arg_std(responsehandle, "Expected `visible` (bool), `rect` and `crop` (4 numbers each).");
    }

    if (view->layer != NULL) {
        window_video_layer_set_geometry(view->window, view->layer, raw_std_value_as_bool(visible), rect, crop);
    }
    return platch_respond_success_std(responsehandle, &STDNULL);
}

static int on_dispose(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view = get_view_arg(arg, responsehandle);
    struct texture *texture;

    if (view == NULL) {
        return 0;
    }

    for (size_t i = 0; i < plugin.n_views; i++) {
        if (plugin.views[i] == view) {
            plugin.views[i] = plugin.views[--plugin.n_views];
            break;
        }
    }

    set_plane_mode(view, false);

    pthread_mutex_lock(&view->lock);
    texture = view->texture;
    view->texture = NULL;
    pthread_mutex_unlock(&view->lock);
    if (texture != NULL) {
        texture_destroy(texture);
    }

    run_on_webkit_thread(view, destroy_on_webkit_thread);
    view_unref(view);
    return platch_respond_success_std(responsehandle, &STDNULL);
}

static int on_receive(char *channel, struct platch_obj *object, FlutterPlatformMessageResponseHandle *responsehandle) {
    const struct raw_std_value *envelope, *method, *arg;
    (void) channel;

    envelope = (const struct raw_std_value *) object->binarydata;
    if (object->binarydata_size == 0 || !raw_std_method_call_check(envelope, object->binarydata_size)) {
        return platch_respond_error_std(responsehandle, "malformed-message", "", &STDNULL);
    }

    method = raw_std_method_call_get_method(envelope);
    arg = raw_std_method_call_get_arg(envelope);

    if (raw_std_string_equals(method, "create")) {
        return on_create(arg, responsehandle);
    } else if (raw_std_string_equals(method, "loadUrl")) {
        return on_load_url(arg, responsehandle);
    } else if (raw_std_string_equals(method, "reload")) {
        return on_reload(arg, responsehandle);
    } else if (raw_std_string_equals(method, "setPlaneMode")) {
        return on_set_plane_mode(arg, responsehandle);
    } else if (raw_std_string_equals(method, "setGeometry")) {
        return on_set_geometry(arg, responsehandle);
    } else if (raw_std_string_equals(method, "dispose")) {
        return on_dispose(arg, responsehandle);
    }
    return platch_respond_not_implemented(responsehandle);
}

static enum plugin_init_result wpe_webview_init(struct flutterpi *flutterpi, void **userdata_out) {
    (void) userdata_out;

    memset(&plugin, 0, sizeof plugin);
    plugin.flutterpi = flutterpi;
    plugin.egl_context = EGL_NO_CONTEXT;
    plugin.gbm = flutterpi_get_gbm_device(flutterpi);
    plugin.drm_fd = plugin.gbm != NULL ? gbm_device_get_fd(plugin.gbm) : -1;
    pthread_mutex_init(&plugin.lock, NULL);
    pthread_cond_init(&plugin.ready_cond, NULL);

    if (plugin_registry_set_receiver_locked(CHANNEL, kBinaryCodec, on_receive) != 0) {
        return PLUGIN_INIT_RESULT_ERROR;
    }
    return PLUGIN_INIT_RESULT_INITIALIZED;
}

static void wpe_webview_deinit(struct flutterpi *flutterpi, void *userdata) {
    (void) flutterpi;
    (void) userdata;
    // The WebKit thread lives until the process exits: WebKit can't be shut down and started again.
    plugin_registry_remove_receiver_locked(CHANNEL);
}

FLUTTERPI_PLUGIN("wpe webview", wpe_webview, wpe_webview_init, wpe_webview_deinit)
