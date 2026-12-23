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
 *   create {url, width, height, scale, interactive?, ephemeral?, allowedDomains?} -> {viewId, textureId}
 *       width/height: CSS viewport size; scale: device pixels per CSS pixel. The buffer is capped to
 *       MAX_PIXELS and zoomed by an integer factor above 1, so the page keeps its CSS layout.
 *   loadUrl {viewId, url}, reload {viewId}, dispose {viewId}
 *   goBack {viewId}, goForward {viewId}, stopLoading {viewId}
 *   setAllowedDomains {viewId, domains}, clearSession {viewId}
 *   dispatchTouch {viewId, type, pointer, x, y}, dispatchPointer {viewId, type, button, x, y}
 *   dispatchScroll {viewId, x, y, dx, dy}, commitText {viewId, text}, sendKey {viewId, key}
 *   setPlaneMode {viewId, enabled} -> bool (false: plane not available, use the texture)
 *   setGeometry {viewId, visible, rect: [x, y, w, h], crop: [x, y, w, h]}
 *       rect in physical pixels of the flutter view, crop as fractions of the page.
 * Events, as method calls on "flutter-pi/wpeWebView/events": planeFallback {viewId}, loadFailed {viewId, error},
 * loaded {viewId}, navigationState {viewId, url, title, canGoBack, canGoForward, isLoading},
 * loadProgress {viewId, progress}, urlBlocked {viewId, url}, downloadIntercepted {viewId, url},
 * imeShow {viewId, purpose}, imeHide {viewId}.
 */
#define _GNU_SOURCE
#include <ctype.h>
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
#include <linux/input-event-codes.h>
#include <xf86drmMode.h>
#include <xkbcommon/xkbcommon-keysyms.h>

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
#define MAX_TOUCH_POINTS 10

struct view;
struct _DsmindImContext;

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
    struct wpe_view_backend *backend;
    GPtrArray *entries;  // every live entry of this view
    WebKitWebView *web_view;
    struct _DsmindImContext *im_context;
    int width, height;  // buffer size in pixels
    double zoom;
    bool interactive;
    bool ephemeral;
    bool awaiting_frame_complete;
    int64_t last_frame_complete_us;
    bool load_failed;
    guint frame_complete_timeout;
    bool destroyed;
    uint32_t pointer_modifiers;
    struct {
        bool active;
        int32_t id;
        int32_t x;
        int32_t y;
    } touches[MAX_TOUCH_POINTS];

    // Shared between threads, under lock.
    pthread_mutex_t lock;
    char *url;
    char **allowed_domains;
    size_t n_allowed_domains;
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

static void free_allowed_domains(char **domains, size_t n_domains) {
    if (domains == NULL) {
        return;
    }
    for (size_t i = 0; i < n_domains; i++) {
        free(domains[i]);
    }
    free(domains);
}

static void view_destroy(struct view *view) {
    pthread_mutex_destroy(&view->lock);
    free(view->url);
    free_allowed_domains(view->allowed_domains, view->n_allowed_domains);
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
static void send_str_event_on_platform_thread(const char *method, int64_t view_id, const char *key, const char *value);
static void send_double_event_on_platform_thread(const char *method, int64_t view_id, const char *key, double value);
static void send_nav_state_on_platform_thread(struct view *view);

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

// ---------------------------------------------------------------------------------------------------------
// Custom Input Method Context (virtual keyboard integration)
// ---------------------------------------------------------------------------------------------------------

G_DECLARE_FINAL_TYPE(DsmindImContext, dsmind_im_context, DSMIND, IM_CONTEXT, WebKitInputMethodContext)

struct _DsmindImContext {
    WebKitInputMethodContext parent_instance;
    struct view *view;
};

G_DEFINE_TYPE(DsmindImContext, dsmind_im_context, WEBKIT_TYPE_INPUT_METHOD_CONTEXT)

static const char *input_purpose_to_string(WebKitInputPurpose purpose) {
    switch (purpose) {
        case WEBKIT_INPUT_PURPOSE_DIGITS:
        case WEBKIT_INPUT_PURPOSE_NUMBER:
            return "number";
        case WEBKIT_INPUT_PURPOSE_PHONE:
            return "phone";
        case WEBKIT_INPUT_PURPOSE_URL:
            return "url";
        case WEBKIT_INPUT_PURPOSE_EMAIL:
            return "email";
        case WEBKIT_INPUT_PURPOSE_PASSWORD:
            return "password";
        default:
            return "text";
    }
}

static void dsmind_im_context_notify_focus_in(WebKitInputMethodContext *context) {
    DsmindImContext *self = DSMIND_IM_CONTEXT(context);
    struct view *view = self->view;
    if (view == NULL || view->destroyed || view->web_view == NULL) {
        return;
    }

    WebKitInputPurpose purpose = webkit_input_method_context_get_input_purpose(context);
    send_str_event_on_platform_thread("imeShow", view->id, "purpose", input_purpose_to_string(purpose));

    // Scroll focused input into center so the bottom overlay virtual keyboard does not cover it.
    webkit_web_view_evaluate_javascript(
        view->web_view,
        "if(document.activeElement&&document.activeElement.scrollIntoView){"
        "setTimeout(function(){if(document.activeElement)document.activeElement.scrollIntoView({behavior:'smooth',block:'center'});},80);"
        "}",
        -1,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL
    );
}

static void dsmind_im_context_notify_focus_out(WebKitInputMethodContext *context) {
    DsmindImContext *self = DSMIND_IM_CONTEXT(context);
    struct view *view = self->view;
    if (view == NULL || view->destroyed) {
        return;
    }
    send_event_on_platform_thread("imeHide", view->id, NULL);
}

static void dsmind_im_context_init(DsmindImContext *self) {
    self->view = NULL;
}

static void dsmind_im_context_class_init(DsmindImContextClass *klass) {
    WebKitInputMethodContextClass *im_class = WEBKIT_INPUT_METHOD_CONTEXT_CLASS(klass);
    im_class->notify_focus_in = dsmind_im_context_notify_focus_in;
    im_class->notify_focus_out = dsmind_im_context_notify_focus_out;
}

// ---------------------------------------------------------------------------------------------------------
// Domain Whitelist & Kiosk Policy Helpers
// ---------------------------------------------------------------------------------------------------------

static bool is_private_or_local_host(const char *host) {
    if (host == NULL || host[0] == '\0') {
        return true;
    }
    if (strcasecmp(host, "localhost") == 0 || strcasecmp(host, "ip6-localhost") == 0) {
        return true;
    }
    size_t len = strlen(host);
    if (len >= 6 && strcasecmp(host + len - 6, ".local") == 0) {
        return true;
    }
    if (strcmp(host, "::1") == 0 || strncasecmp(host, "fe80:", 5) == 0 || strncasecmp(host, "fc", 2) == 0 || strncasecmp(host, "fd", 2) == 0) {
        return true;
    }
    unsigned int a, b, c, d;
    if (sscanf(host, "%u.%u.%u.%u", &a, &b, &c, &d) == 4) {
        if (a == 127 || a == 10 || a == 0) {
            return true;
        }
        if (a == 192 && b == 168) {
            return true;
        }
        if (a == 172 && b >= 16 && b <= 31) {
            return true;
        }
        if (a == 169 && b == 254) {
            return true;
        }
    }
    return false;
}

static bool host_matches_pattern(const char *host, const char *pattern) {
    if (host == NULL || pattern == NULL || pattern[0] == '\0') {
        return false;
    }
    const char *domain = pattern;
    if (strncmp(domain, "*.", 2) == 0) {
        domain += 2;
    }
    if (strcasecmp(host, domain) == 0) {
        return true;
    }
    size_t hlen = strlen(host);
    size_t dlen = strlen(domain);
    if (hlen > dlen + 1 && host[hlen - dlen - 1] == '.' && strcasecmp(host + hlen - dlen, domain) == 0) {
        return true;
    }
    return false;
}

static bool is_uri_allowed(struct view *view, const char *uri, bool strict_domain) {
    if (uri == NULL || uri[0] == '\0') {
        return false;
    }
    if (strcmp(uri, "about:blank") == 0) {
        return true;
    }

    GUri *parsed = g_uri_parse(uri, G_URI_FLAGS_NONE, NULL);
    if (parsed == NULL) {
        return false;
    }

    const char *scheme = g_uri_get_scheme(parsed);
    const char *host = g_uri_get_host(parsed);
    bool valid_scheme = scheme != NULL && (strcasecmp(scheme, "http") == 0 || strcasecmp(scheme, "https") == 0);
    if (!valid_scheme || host == NULL || host[0] == '\0') {
        g_uri_unref(parsed);
        return false;
    }

    bool explicit_match = false;
    bool has_whitelist = false;
    pthread_mutex_lock(&view->lock);
    has_whitelist = view->n_allowed_domains > 0;
    for (size_t i = 0; i < view->n_allowed_domains; i++) {
        if (host_matches_pattern(host, view->allowed_domains[i])) {
            explicit_match = true;
            break;
        }
    }
    pthread_mutex_unlock(&view->lock);

    bool allowed = false;
    if (explicit_match) {
        allowed = true;
    } else if (is_private_or_local_host(host)) {
        allowed = false;
    } else if (!strict_domain || !has_whitelist) {
        allowed = true;
    }

    g_uri_unref(parsed);
    return allowed;
}

static gboolean on_load_failed(WebKitWebView *web_view, WebKitLoadEvent event, gchar *uri, GError *error, gpointer userdata) {
    struct view *view = userdata;
    (void) web_view;
    (void) event;

    if (error != NULL &&
        (g_error_matches(error, WEBKIT_NETWORK_ERROR, WEBKIT_NETWORK_ERROR_CANCELLED) ||
         g_error_matches(error, WEBKIT_POLICY_ERROR, WEBKIT_POLICY_ERROR_FRAME_LOAD_INTERRUPTED_BY_POLICY_CHANGE))) {
        return FALSE;
    }

    LOG_ERROR("WPE: couldn't load %s: %s\n", uri, error->message);
    view->load_failed = true;
    send_event_on_platform_thread("loadFailed", view->id, error->message);
    if (view->interactive) {
        send_nav_state_on_platform_thread(view);
    }
    // Impedisce a WebKit di caricare la propria pagina di errore interna (che emetterebbe
    // WEBKIT_LOAD_STARTED -> WEBKIT_LOAD_FINISHED e annullerebbe il retry lato Dart).
    return TRUE;
}

static void on_load_changed(WebKitWebView *web_view, WebKitLoadEvent event, gpointer userdata) {
    struct view *view = userdata;
    (void) web_view;

    if (event == WEBKIT_LOAD_STARTED) {
        view->load_failed = false;
    } else if (event == WEBKIT_LOAD_FINISHED && !view->load_failed) {
        send_event_on_platform_thread("loaded", view->id, NULL);
    }
    if (view->interactive) {
        send_nav_state_on_platform_thread(view);
    }
}

static void on_uri_or_title_changed(GObject *object, GParamSpec *pspec, gpointer userdata) {
    struct view *view = userdata;
    (void) object;
    (void) pspec;
    if (view->destroyed || view->web_view == NULL) {
        return;
    }

    const char *uri = webkit_web_view_get_uri(view->web_view);
    if (view->interactive && uri != NULL && !is_uri_allowed(view, uri, true)) {
        webkit_web_view_stop_loading(view->web_view);
        send_str_event_on_platform_thread("urlBlocked", view->id, "url", uri);
        if (webkit_web_view_can_go_back(view->web_view)) {
            webkit_web_view_go_back(view->web_view);
        }
        return;
    }
    send_nav_state_on_platform_thread(view);
}

static void on_load_progress_changed(GObject *object, GParamSpec *pspec, gpointer userdata) {
    struct view *view = userdata;
    (void) object;
    (void) pspec;
    if (view->destroyed || view->web_view == NULL) {
        return;
    }
    double progress = webkit_web_view_get_estimated_load_progress(view->web_view);
    send_double_event_on_platform_thread("loadProgress", view->id, "progress", progress);
}

static gboolean on_decide_policy(WebKitWebView *web_view, WebKitPolicyDecision *decision, WebKitPolicyDecisionType type, gpointer userdata) {
    struct view *view = userdata;

    if (type == WEBKIT_POLICY_DECISION_TYPE_NEW_WINDOW_ACTION) {
        WebKitNavigationPolicyDecision *nav_decision = WEBKIT_NAVIGATION_POLICY_DECISION(decision);
        WebKitNavigationAction *action = webkit_navigation_policy_decision_get_navigation_action(nav_decision);
        WebKitURIRequest *request = action != NULL ? webkit_navigation_action_get_request(action) : NULL;
        const char *uri = request != NULL ? webkit_uri_request_get_uri(request) : NULL;
        webkit_policy_decision_ignore(decision);
        if (uri != NULL && is_uri_allowed(view, uri, true)) {
            webkit_web_view_load_uri(web_view, uri);
        } else if (uri != NULL) {
            send_str_event_on_platform_thread("urlBlocked", view->id, "url", uri);
        }
        return TRUE;
    }

    if (type == WEBKIT_POLICY_DECISION_TYPE_NAVIGATION_ACTION) {
        WebKitNavigationPolicyDecision *nav_decision = WEBKIT_NAVIGATION_POLICY_DECISION(decision);
        WebKitNavigationAction *action = webkit_navigation_policy_decision_get_navigation_action(nav_decision);
        WebKitURIRequest *request = action != NULL ? webkit_navigation_action_get_request(action) : NULL;
        const char *uri = request != NULL ? webkit_uri_request_get_uri(request) : NULL;
        WebKitNavigationType nav_type = action != NULL ? webkit_navigation_action_get_navigation_type(action) : WEBKIT_NAVIGATION_TYPE_OTHER;
        bool strict = (nav_type == WEBKIT_NAVIGATION_TYPE_LINK_CLICKED) ||
                      (nav_type == WEBKIT_NAVIGATION_TYPE_FORM_SUBMITTED) ||
                      (action != NULL && webkit_navigation_action_is_user_gesture(action));

        if (!is_uri_allowed(view, uri, strict)) {
            webkit_policy_decision_ignore(decision);
            if (strict && uri != NULL) {
                send_str_event_on_platform_thread("urlBlocked", view->id, "url", uri);
            }
            return TRUE;
        }
        return FALSE;
    }

    if (type == WEBKIT_POLICY_DECISION_TYPE_RESPONSE) {
        WebKitResponsePolicyDecision *resp = WEBKIT_RESPONSE_POLICY_DECISION(decision);
        if (!webkit_response_policy_decision_is_mime_type_supported(resp)) {
            WebKitURIRequest *request = webkit_response_policy_decision_get_request(resp);
            const char *uri = request != NULL ? webkit_uri_request_get_uri(request) : NULL;
            webkit_policy_decision_ignore(decision);
            if (uri != NULL) {
                send_str_event_on_platform_thread("downloadIntercepted", view->id, "url", uri);
            }
            return TRUE;
        }
    }

    return FALSE;
}

static WebKitWebView *on_create_popup(WebKitWebView *web_view, WebKitNavigationAction *action, gpointer userdata) {
    struct view *view = userdata;
    (void) web_view;
    WebKitURIRequest *request = action != NULL ? webkit_navigation_action_get_request(action) : NULL;
    const char *uri = request != NULL ? webkit_uri_request_get_uri(request) : NULL;
    if (uri != NULL && is_uri_allowed(view, uri, true)) {
        webkit_web_view_load_uri(view->web_view, uri);
    } else if (uri != NULL) {
        send_str_event_on_platform_thread("urlBlocked", view->id, "url", uri);
    }
    return NULL;
}

static gboolean on_run_file_chooser(WebKitWebView *web_view, WebKitFileChooserRequest *request, gpointer userdata) {
    (void) web_view;
    (void) request;
    (void) userdata;
    return TRUE;
}

static gboolean on_script_dialog(WebKitWebView *web_view, WebKitScriptDialog *dialog, gpointer userdata) {
    (void) web_view;
    (void) dialog;
    (void) userdata;
    return TRUE;
}

static gboolean on_permission_request(WebKitWebView *web_view, WebKitPermissionRequest *request, gpointer userdata) {
    (void) web_view;
    (void) userdata;
    webkit_permission_request_deny(request);
    return TRUE;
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
    view->backend = backend;

    view->pool_to_destroy = view->pool;
    WebKitWebViewBackend *wk_backend = webkit_web_view_backend_new(backend, destroy_pool, view_ref(view));
    WebKitSettings *settings = webkit_settings_new_with_settings(
        "enable-developer-extras",
        FALSE,
        "enable-page-cache",
        view->interactive ? TRUE : FALSE,
        "media-playback-requires-user-gesture",
        FALSE,
        "enable-smooth-scrolling",
        TRUE,
        NULL
    );
    // Creating the view starts the WebKit processes: they must not inherit a video decoder we have open.
    fds_set_cloexec();
    //view->web_view = WEBKIT_WEB_VIEW(g_object_new(WEBKIT_TYPE_WEB_VIEW, "backend", wk_backend, "settings", settings, NULL));

    WebKitUserContentManager *ucm = NULL;
        if (view->interactive) {
            static const char KIOSK_COOKIE_DISMISS_JS[] =
                "(function(){"
                "if(window.__dsmindCookieInit)return;window.__dsmindCookieInit=true;"
                "var SELECTORS=["
                "'#onetrust-reject-all-handler','.onetrust-close-btn-handler',"
                "'#CybotCookiebotDialogBodyButtonDecline','#CybotCookiebotDialogBodyLevelButtonLevelOptinDeclineAll',"
                "'.iubenda-cs-reject-btn','.iubenda-cs-close-btn',"
                "'#didomi-notice-disagree-button','.didomi-continue-without-agreeing',"
                "'.cmplz-deny','.cky-btn-reject',"
                "'.qc-cmp2-summary-buttons button[mode=\"secondary\"]',"
                "'button#W0wltc'"
                "];"
                "var REJECT_RE=/^(rifiuta(\\s+tutt[oi])?|solo\\s+(i\\s+)?necessari|continua\\s+senza\\s+accettare|nega(\\s+tutto)?|reject(\\s+all)?|decline(\\s+all)?|necessary\\s+only|only\\s+necessary|continue\\s+without\\s+accepting)$/i;"
                "var BANNER_SEL='[id*=\"cookie\" i],[class*=\"cookie\" i],[id*=\"consent\" i],[class*=\"consent\" i],[id*=\"cmp\" i],[class*=\"cmp\" i],[role=\"dialog\"],[aria-modal=\"true\"]';"
                "function visible(el){if(!el)return false;var s=getComputedStyle(el);if(s.display==='none'||s.visibility==='hidden'||s.opacity==='0')return false;var r=el.getBoundingClientRect();return r.width>0&&r.height>0;}"
                "function tryClick(el){if(!visible(el))return false;try{el.click();return true;}catch(e){return false;}}"
                "function sweep(){"
                "for(var i=0;i<SELECTORS.length;i++){var el=document.querySelector(SELECTORS[i]);if(tryClick(el))return true;}"
                "var containers=document.querySelectorAll(BANNER_SEL);"
                "for(var c=0;c<containers.length;c++){"
                "var btns=containers[c].querySelectorAll('button,a,[role=\"button\"],input[type=\"button\"],input[type=\"submit\"]');"
                "for(var b=0;b<btns.length;b++){"
                "var txt=(btns[b].innerText||btns[b].textContent||btns[b].value||btns[b].getAttribute('aria-label')||'').trim().replace(/\\s+/g,' ');"
                "if(REJECT_RE.test(txt)&&tryClick(btns[b]))return true;"
                "}"
                "}"
                "return false;"
                "}"
                "if(sweep())return;"
                "var tries=0,timer=null;"
                "var obs=new MutationObserver(function(){"
                "if(timer)return;"
                "timer=setTimeout(function(){timer=null;tries++;if(sweep()||tries>20)obs.disconnect();},250);"
                "});"
                "if(document.documentElement)obs.observe(document.documentElement,{childList:true,subtree:true});"
                "setTimeout(function(){obs.disconnect();},8000);"
                "})();";
            ucm = webkit_user_content_manager_new();
            WebKitUserScript *script = webkit_user_script_new(
                KIOSK_COOKIE_DISMISS_JS,
                WEBKIT_USER_CONTENT_INJECT_ALL_FRAMES,
                WEBKIT_USER_SCRIPT_INJECT_AT_DOCUMENT_END,
                NULL,
                NULL
            );
            webkit_user_content_manager_add_script(ucm, script);
            webkit_user_script_unref(script);
        }

        if (view->ephemeral) {
            WebKitNetworkSession *session = webkit_network_session_new_ephemeral();
            if (ucm != NULL) {
                view->web_view = WEBKIT_WEB_VIEW(g_object_new(
                    WEBKIT_TYPE_WEB_VIEW,
                    "backend", wk_backend,
                    "settings", settings,
                    "network-session", session,
                    "user-content-manager", ucm,
                    NULL
                ));
            } else {
                view->web_view = WEBKIT_WEB_VIEW(g_object_new(
                    WEBKIT_TYPE_WEB_VIEW,
                    "backend", wk_backend,
                    "settings", settings,
                    "network-session", session,
                    NULL
                ));
            }
            g_object_unref(session);
        } else if (ucm != NULL) {
            view->web_view = WEBKIT_WEB_VIEW(g_object_new(
                WEBKIT_TYPE_WEB_VIEW,
                "backend", wk_backend,
                "settings", settings,
                "user-content-manager", ucm,
                NULL
            ));
        } else {
            view->web_view = WEBKIT_WEB_VIEW(g_object_new(WEBKIT_TYPE_WEB_VIEW, "backend", wk_backend, "settings", settings, NULL));
        }
        if (ucm != NULL) {
            g_object_unref(ucm);
        }
    g_object_unref(settings);

    // Black instead of transparent while the page loads.
    WebKitColor black = { .red = 0, .green = 0, .blue = 0, .alpha = 1 };
    webkit_web_view_set_background_color(view->web_view, &black);
    webkit_web_view_set_zoom_level(view->web_view, view->zoom);

    wpe_view_backend_add_activity_state(
        backend,
        wpe_view_activity_state_visible | wpe_view_activity_state_focused | wpe_view_activity_state_in_window
    );

    g_signal_connect(view->web_view, "load-failed", G_CALLBACK(on_load_failed), view);
    g_signal_connect(view->web_view, "load-changed", G_CALLBACK(on_load_changed), view);
    g_signal_connect(view->web_view, "web-process-terminated", G_CALLBACK(on_web_process_terminated), view);

    if (view->interactive) {
        view->im_context = g_object_new(dsmind_im_context_get_type(), NULL);
        view->im_context->view = view;
        webkit_web_view_set_input_method_context(view->web_view, WEBKIT_INPUT_METHOD_CONTEXT(view->im_context));

        g_signal_connect(view->web_view, "decide-policy", G_CALLBACK(on_decide_policy), view);
        g_signal_connect(view->web_view, "create", G_CALLBACK(on_create_popup), view);
        g_signal_connect(view->web_view, "notify::uri", G_CALLBACK(on_uri_or_title_changed), view);
        g_signal_connect(view->web_view, "notify::title", G_CALLBACK(on_uri_or_title_changed), view);
        g_signal_connect(view->web_view, "notify::estimated-load-progress", G_CALLBACK(on_load_progress_changed), view);
        g_signal_connect(view->web_view, "run-file-chooser", G_CALLBACK(on_run_file_chooser), view);
        g_signal_connect(view->web_view, "script-dialog", G_CALLBACK(on_script_dialog), view);
        g_signal_connect(view->web_view, "permission-request", G_CALLBACK(on_permission_request), view);
    }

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

static gboolean go_back_on_webkit_thread(gpointer userdata) {
    struct view *view = userdata;
    if (!view->destroyed && view->web_view != NULL && webkit_web_view_can_go_back(view->web_view)) {
        webkit_web_view_go_back(view->web_view);
    }
    return G_SOURCE_REMOVE;
}

static gboolean go_forward_on_webkit_thread(gpointer userdata) {
    struct view *view = userdata;
    if (!view->destroyed && view->web_view != NULL && webkit_web_view_can_go_forward(view->web_view)) {
        webkit_web_view_go_forward(view->web_view);
    }
    return G_SOURCE_REMOVE;
}

static gboolean stop_loading_on_webkit_thread(gpointer userdata) {
    struct view *view = userdata;
    if (!view->destroyed && view->web_view != NULL) {
        webkit_web_view_stop_loading(view->web_view);
    }
    return G_SOURCE_REMOVE;
}

static gboolean clear_session_on_webkit_thread(gpointer userdata) {
    struct view *view = userdata;
    if (!view->destroyed && view->web_view != NULL) {
        WebKitNetworkSession *ns = webkit_web_view_get_network_session(view->web_view);
        if (ns != NULL) {
            WebKitWebsiteDataManager *mgr = webkit_network_session_get_website_data_manager(ns);
            if (mgr != NULL) {
                webkit_website_data_manager_clear(mgr, WEBKIT_WEBSITE_DATA_ALL, 0, NULL, NULL, NULL);
            }
        }
    }
    return G_SOURCE_REMOVE;
}

struct touch_task {
    struct view *view;
    enum wpe_input_touch_event_type type;
    int32_t id;
    double fx;
    double fy;
    uint32_t time_ms;
};

static void touch_task_free(gpointer userdata) {
    struct touch_task *task = userdata;
    view_unref(task->view);
    free(task);
}

static gboolean dispatch_touch_on_webkit_thread(gpointer userdata) {
    struct touch_task *task = userdata;
    struct view *view = task->view;
    if (view->destroyed || view->backend == NULL) {
        return G_SOURCE_REMOVE;
    }

    int32_t bx = (int32_t) lround(task->fx * (double) view->width);
    int32_t by = (int32_t) lround(task->fy * (double) view->height);
    bx = CLAMP(bx, 0, MAX(0, view->width - 1));
    by = CLAMP(by, 0, MAX(0, view->height - 1));

    int slot_idx = -1;
    for (int i = 0; i < MAX_TOUCH_POINTS; i++) {
        if (view->touches[i].active && view->touches[i].id == task->id) {
            slot_idx = i;
            break;
        }
    }
    if (slot_idx < 0) {
        if (task->type != wpe_input_touch_event_type_down) {
            return G_SOURCE_REMOVE;
        }
        for (int i = 0; i < MAX_TOUCH_POINTS; i++) {
            if (!view->touches[i].active) {
                slot_idx = i;
                break;
            }
        }
        if (slot_idx < 0) {
            return G_SOURCE_REMOVE;
        }
    }

    view->touches[slot_idx].active = true;
    view->touches[slot_idx].id = task->id;
    view->touches[slot_idx].x = bx;
    view->touches[slot_idx].y = by;

    struct wpe_input_touch_event_raw points[MAX_TOUCH_POINTS];
    uint64_t n_points = 0;
    for (int i = 0; i < MAX_TOUCH_POINTS; i++) {
        if (!view->touches[i].active) {
            continue;
        }
        points[n_points++] = (struct wpe_input_touch_event_raw){
            .type = (i == slot_idx) ? task->type : wpe_input_touch_event_type_null,
            .time = task->time_ms,
            .id = view->touches[i].id,
            .x = view->touches[i].x,
            .y = view->touches[i].y,
        };
    }

    struct wpe_input_touch_event ev = {
        .touchpoints = points,
        .touchpoints_length = n_points,
        .type = task->type,
        .id = task->id,
        .time = task->time_ms,
        .modifiers = 0,
    };
    wpe_view_backend_dispatch_touch_event(view->backend, &ev);

    if (task->type == wpe_input_touch_event_type_up) {
        view->touches[slot_idx].active = false;
    }
    return G_SOURCE_REMOVE;
}

struct pointer_task {
    struct view *view;
    enum wpe_input_pointer_event_type type;
    uint32_t button;
    uint32_t state;
    double fx;
    double fy;
    uint32_t time_ms;
};

static void pointer_task_free(gpointer userdata) {
    struct pointer_task *task = userdata;
    view_unref(task->view);
    free(task);
}

static gboolean dispatch_pointer_on_webkit_thread(gpointer userdata) {
    struct pointer_task *task = userdata;
    struct view *view = task->view;
    if (view->destroyed || view->backend == NULL) {
        return G_SOURCE_REMOVE;
    }

    int bx = CLAMP((int) lround(task->fx * (double) view->width), 0, MAX(0, view->width - 1));
    int by = CLAMP((int) lround(task->fy * (double) view->height), 0, MAX(0, view->height - 1));

    uint32_t btn_mask = 0;
    if (task->button == 1) {
        btn_mask = wpe_input_pointer_modifier_button1;
    } else if (task->button == 2) {
        btn_mask = wpe_input_pointer_modifier_button2;
    } else if (task->button == 3) {
        btn_mask = wpe_input_pointer_modifier_button3;
    }

    if (task->type == wpe_input_pointer_event_type_button) {
        if (task->state != 0) {
            view->pointer_modifiers |= btn_mask;
        } else {
            view->pointer_modifiers &= ~btn_mask;
        }
    }

    struct wpe_input_pointer_event ev = {
        .type = task->type,
        .time = task->time_ms,
        .x = bx,
        .y = by,
        .button = (task->type == wpe_input_pointer_event_type_motion) ? 0 : task->button,
        .state = task->state,
        .modifiers = view->pointer_modifiers,
    };
    wpe_view_backend_dispatch_pointer_event(view->backend, &ev);
    return G_SOURCE_REMOVE;
}

struct scroll_task {
    struct view *view;
    double fx;
    double fy;
    double dx;
    double dy;
    uint32_t time_ms;
};

static void scroll_task_free(gpointer userdata) {
    struct scroll_task *task = userdata;
    view_unref(task->view);
    free(task);
}

static gboolean dispatch_scroll_on_webkit_thread(gpointer userdata) {
    struct scroll_task *task = userdata;
    struct view *view = task->view;
    if (view->destroyed || view->backend == NULL) {
        return G_SOURCE_REMOVE;
    }

    int bx = CLAMP((int) lround(task->fx * (double) view->width), 0, MAX(0, view->width - 1));
    int by = CLAMP((int) lround(task->fy * (double) view->height), 0, MAX(0, view->height - 1));

    struct wpe_input_axis_2d_event ev = {
        .base = {
            .type = wpe_input_axis_event_type_motion_smooth | wpe_input_axis_event_type_mask_2d,
            .time = task->time_ms,
            .x = bx,
            .y = by,
            .axis = 0,
            .value = 0,
            .modifiers = view->pointer_modifiers,
        },
        .x_axis = -task->dx * view->zoom,
        .y_axis = -task->dy * view->zoom,
    };
    wpe_view_backend_dispatch_axis_event(view->backend, &ev.base);
    return G_SOURCE_REMOVE;
}

struct text_task {
    struct view *view;
    char *text;
};

static void text_task_free(gpointer userdata) {
    struct text_task *task = userdata;
    view_unref(task->view);
    free(task->text);
    free(task);
}

static gboolean commit_text_on_webkit_thread(gpointer userdata) {
    struct text_task *task = userdata;
    struct view *view = task->view;
    if (!view->destroyed && view->im_context != NULL && task->text != NULL) {
        g_signal_emit_by_name(view->im_context, "committed", task->text);
    }
    return G_SOURCE_REMOVE;
}

struct key_task {
    struct view *view;
    uint32_t key_code;
    uint32_t hardware_key_code;
    uint32_t time_ms;
};

static void key_task_free(gpointer userdata) {
    struct key_task *task = userdata;
    view_unref(task->view);
    free(task);
}

static gboolean send_key_on_webkit_thread(gpointer userdata) {
    struct key_task *task = userdata;
    struct view *view = task->view;
    if (view->destroyed || view->backend == NULL) {
        return G_SOURCE_REMOVE;
    }

    struct wpe_input_keyboard_event press = {
        .time = task->time_ms,
        .key_code = task->key_code,
        .hardware_key_code = task->hardware_key_code,
        .pressed = true,
        .modifiers = 0,
    };
    struct wpe_input_keyboard_event release = press;
    release.pressed = false;
    wpe_view_backend_dispatch_keyboard_event(view->backend, &press);
    wpe_view_backend_dispatch_keyboard_event(view->backend, &release);
    return G_SOURCE_REMOVE;
}

static gboolean destroy_on_webkit_thread(gpointer userdata) {
    struct view *view = userdata;

    view->destroyed = true;
    if (view->frame_complete_timeout != 0) {
        g_source_remove(view->frame_complete_timeout);
        view->frame_complete_timeout = 0;
    }
    if (view->im_context != NULL) {
        view->im_context->view = NULL;
    }
    if (view->web_view != NULL) {
        // Dropping the last reference isn't enough: WebKit keeps the web view (and so the web process, ~200 MB,
        // and the pool buffers in CMA) alive. Terminate the web process first, without the crash handler
        // reloading it, then release the view, which destroys the backend, the pool and its entries.
        g_signal_handlers_disconnect_by_data(view->web_view, view);
        if (view->im_context != NULL) {
            webkit_web_view_set_input_method_context(view->web_view, NULL);
        }
        webkit_web_view_terminate_web_process(view->web_view);
        g_object_unref(view->web_view);
        view->web_view = NULL;
    }
    g_clear_object(&view->im_context);
    view->backend = NULL;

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

enum event_kind {
    EVENT_BASIC,
    EVENT_STR,
    EVENT_DOUBLE,
    EVENT_NAV_STATE,
};

struct event {
    enum event_kind kind;
    char method[32];
    int64_t view_id;
    char *str_key;
    char *str_val;
    double dbl_val;
    char *nav_url;
    char *nav_title;
    bool can_go_back;
    bool can_go_forward;
    bool is_loading;
};

static int send_event(void *userdata) {
    struct event *event = userdata;

    if (event->kind == EVENT_STR && event->str_key != NULL && event->str_val != NULL) {
        platch_call_std(
            EVENTS_CHANNEL,
            event->method,
            &STDMAP2(STDSTRING("viewId"), STDINT64(event->view_id), STDSTRING(event->str_key), STDSTRING(event->str_val)),
            NULL,
            NULL
        );
    } else if (event->kind == EVENT_DOUBLE && event->str_key != NULL) {
        platch_call_std(
            EVENTS_CHANNEL,
            event->method,
            &STDMAP2(STDSTRING("viewId"), STDINT64(event->view_id), STDSTRING(event->str_key), STDFLOAT64(event->dbl_val)),
            NULL,
            NULL
        );
    } else if (event->kind == EVENT_NAV_STATE) {
        platch_call_std(
            EVENTS_CHANNEL,
            event->method,
            &STDMAP6(
                STDSTRING("viewId"),
                STDINT64(event->view_id),
                STDSTRING("url"),
                STDSTRING(event->nav_url != NULL ? event->nav_url : ""),
                STDSTRING("title"),
                STDSTRING(event->nav_title != NULL ? event->nav_title : ""),
                STDSTRING("canGoBack"),
                STDBOOL(event->can_go_back),
                STDSTRING("canGoForward"),
                STDBOOL(event->can_go_forward),
                STDSTRING("isLoading"),
                STDBOOL(event->is_loading)
            ),
            NULL,
            NULL
        );
    } else {
        platch_call_std(EVENTS_CHANNEL, event->method, &STDMAP1(STDSTRING("viewId"), STDINT64(event->view_id)), NULL, NULL);
    }
    free(event->str_key);
    free(event->str_val);
    free(event->nav_url);
    free(event->nav_title);
    free(event);
    return 0;
}

static void post_event(struct event *event) {
    if (flutterpi_post_platform_task(send_event, event) != 0) {
        free(event->str_key);
        free(event->str_val);
        free(event->nav_url);
        free(event->nav_title);
        free(event);
    }
}

static void send_event_on_platform_thread(const char *method, int64_t view_id, const char *error) {
    struct event *event = calloc(1, sizeof *event);
    if (event == NULL) {
        return;
    }
    strncpy(event->method, method, sizeof event->method - 1);
    event->view_id = view_id;
    if (error != NULL) {
        event->kind = EVENT_STR;
        event->str_key = strdup("error");
        event->str_val = strdup(error);
    } else {
        event->kind = EVENT_BASIC;
    }
    post_event(event);
}

static void send_str_event_on_platform_thread(const char *method, int64_t view_id, const char *key, const char *value) {
    struct event *event = calloc(1, sizeof *event);
    if (event == NULL) {
        return;
    }
    event->kind = EVENT_STR;
    strncpy(event->method, method, sizeof event->method - 1);
    event->view_id = view_id;
    event->str_key = strdup(key);
    event->str_val = strdup(value != NULL ? value : "");
    post_event(event);
}

static void send_double_event_on_platform_thread(const char *method, int64_t view_id, const char *key, double value) {
    struct event *event = calloc(1, sizeof *event);
    if (event == NULL) {
        return;
    }
    event->kind = EVENT_DOUBLE;
    strncpy(event->method, method, sizeof event->method - 1);
    event->view_id = view_id;
    event->str_key = strdup(key);
    event->dbl_val = value;
    post_event(event);
}

static void send_nav_state_on_platform_thread(struct view *view) {
    if (view->destroyed || view->web_view == NULL) {
        return;
    }
    struct event *event = calloc(1, sizeof *event);
    if (event == NULL) {
        return;
    }
    const char *uri = webkit_web_view_get_uri(view->web_view);
    const char *title = webkit_web_view_get_title(view->web_view);
    event->kind = EVENT_NAV_STATE;
    strncpy(event->method, "navigationState", sizeof event->method - 1);
    event->view_id = view->id;
    event->nav_url = strdup(uri != NULL ? uri : "");
    event->nav_title = strdup(title != NULL ? title : "");
    event->can_go_back = webkit_web_view_can_go_back(view->web_view);
    event->can_go_forward = webkit_web_view_can_go_forward(view->web_view);
    event->is_loading = webkit_web_view_is_loading(view->web_view);
    post_event(event);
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

static bool get_bool_arg(const struct raw_std_value *map, const char *key, bool fallback) {
    const struct raw_std_value *value = raw_std_map_find_str(map, key);
    if (value != NULL && raw_std_value_is_bool(value)) {
        return raw_std_value_as_bool(value);
    }
    return fallback;
}

static void parse_allowed_domains_arg(const struct raw_std_value *arg, const char *key, char ***out_domains, size_t *out_count) {
    const struct raw_std_value *list = raw_std_map_find_str(arg, key);
    if (list == NULL || !raw_std_value_is_list(list)) {
        *out_domains = NULL;
        *out_count = 0;
        return;
    }
    size_t size = raw_std_list_get_size(list);
    if (size == 0) {
        *out_domains = NULL;
        *out_count = 0;
        return;
    }
    char **domains = calloc(size, sizeof *domains);
    if (domains == NULL) {
        *out_domains = NULL;
        *out_count = 0;
        return;
    }
    size_t count = 0;
    for (size_t i = 0; i < size; i++) {
        const struct raw_std_value *item = raw_std_list_get_nth_element(list, i);
        if (item != NULL && raw_std_value_is_string(item)) {
            char *s = raw_std_string_dup(item);
            if (s != NULL && s[0] != '\0') {
                domains[count++] = s;
            } else {
                free(s);
            }
        }
    }
    *out_domains = domains;
    *out_count = count;
}

static int on_create(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view, **views;
    double width, height, scale;
    char *url;

    if (!raw_std_value_is_map(arg) || !get_number(arg, "width", &width) || !get_number(arg, "height", &height) || width < 1 ||
        height < 1) {
        return platch_respond_illegal_arg_std(responsehandle, "Expected `arg['width']` and `arg['height']` to be positive numbers.");
    }
    bool interactive = get_bool_arg(arg, "interactive", false);
    bool ephemeral = get_bool_arg(arg, "ephemeral", false);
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
    view->interactive = interactive;
    view->ephemeral = ephemeral;
    view->url = url;
    view->window = flutterpi_get_main_window(plugin.flutterpi);
    pthread_mutex_init(&view->lock, NULL);
    parse_allowed_domains_arg(arg, "allowedDomains", &view->allowed_domains, &view->n_allowed_domains);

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

static int on_go_back(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view = get_view_arg(arg, responsehandle);
    if (view == NULL) {
        return 0;
    }
    run_on_webkit_thread(view, go_back_on_webkit_thread);
    return platch_respond_success_std(responsehandle, &STDNULL);
}

static int on_go_forward(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view = get_view_arg(arg, responsehandle);
    if (view == NULL) {
        return 0;
    }
    run_on_webkit_thread(view, go_forward_on_webkit_thread);
    return platch_respond_success_std(responsehandle, &STDNULL);
}

static int on_stop_loading(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view = get_view_arg(arg, responsehandle);
    if (view == NULL) {
        return 0;
    }
    run_on_webkit_thread(view, stop_loading_on_webkit_thread);
    return platch_respond_success_std(responsehandle, &STDNULL);
}

static int on_set_allowed_domains(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view = get_view_arg(arg, responsehandle);
    if (view == NULL) {
        return 0;
    }
    char **new_domains = NULL;
    size_t new_count = 0;
    parse_allowed_domains_arg(arg, "domains", &new_domains, &new_count);

    pthread_mutex_lock(&view->lock);
    char **old_domains = view->allowed_domains;
    size_t old_count = view->n_allowed_domains;
    view->allowed_domains = new_domains;
    view->n_allowed_domains = new_count;
    pthread_mutex_unlock(&view->lock);
    free_allowed_domains(old_domains, old_count);
    return platch_respond_success_std(responsehandle, &STDNULL);
}

static int on_clear_session(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view = get_view_arg(arg, responsehandle);
    if (view == NULL) {
        return 0;
    }
    run_on_webkit_thread(view, clear_session_on_webkit_thread);
    return platch_respond_success_std(responsehandle, &STDNULL);
}

static int on_dispatch_touch(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view = get_view_arg(arg, responsehandle);
    if (view == NULL) {
        return 0;
    }
    const struct raw_std_value *type_val = raw_std_map_find_str(arg, "type");
    double pointer_d = 0, x = 0, y = 0;
    if (type_val == NULL || !raw_std_value_is_string(type_val) || !get_number(arg, "pointer", &pointer_d) ||
        !get_number(arg, "x", &x) || !get_number(arg, "y", &y)) {
        return platch_respond_illegal_arg_std(responsehandle, "Expected `type`, `pointer`, `x`, `y`.");
    }

    enum wpe_input_touch_event_type touch_type;
    if (raw_std_string_equals(type_val, "down")) {
        touch_type = wpe_input_touch_event_type_down;
    } else if (raw_std_string_equals(type_val, "move")) {
        touch_type = wpe_input_touch_event_type_motion;
    } else if (raw_std_string_equals(type_val, "up")) {
        touch_type = wpe_input_touch_event_type_up;
    } else {
        return platch_respond_illegal_arg_std(responsehandle, "Invalid touch `type`.");
    }

    struct touch_task *task = calloc(1, sizeof *task);
    if (task == NULL) {
        return platch_respond_native_error_std(responsehandle, ENOMEM);
    }
    task->view = view_ref(view);
    task->type = touch_type;
    task->id = (int32_t) lround(pointer_d);
    task->fx = x;
    task->fy = y;
    task->time_ms = (uint32_t) (g_get_monotonic_time() / 1000);
    g_main_context_invoke_full(plugin.context, G_PRIORITY_DEFAULT, dispatch_touch_on_webkit_thread, task, touch_task_free);
    return platch_respond_success_std(responsehandle, &STDNULL);
}

static int on_dispatch_pointer(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view = get_view_arg(arg, responsehandle);
    if (view == NULL) {
        return 0;
    }
    const struct raw_std_value *type_val = raw_std_map_find_str(arg, "type");
    double button_d = 1, x = 0, y = 0;
    if (type_val == NULL || !raw_std_value_is_string(type_val) || !get_number(arg, "x", &x) || !get_number(arg, "y", &y)) {
        return platch_respond_illegal_arg_std(responsehandle, "Expected `type`, `x`, `y`.");
    }
    get_number(arg, "button", &button_d);

    enum wpe_input_pointer_event_type ptr_type;
    uint32_t state = 0;
    if (raw_std_string_equals(type_val, "move")) {
        ptr_type = wpe_input_pointer_event_type_motion;
    } else if (raw_std_string_equals(type_val, "down")) {
        ptr_type = wpe_input_pointer_event_type_button;
        state = 1;
    } else if (raw_std_string_equals(type_val, "up")) {
        ptr_type = wpe_input_pointer_event_type_button;
        state = 0;
    } else {
        return platch_respond_illegal_arg_std(responsehandle, "Invalid pointer `type`.");
    }

    struct pointer_task *task = calloc(1, sizeof *task);
    if (task == NULL) {
        return platch_respond_native_error_std(responsehandle, ENOMEM);
    }
    task->view = view_ref(view);
    task->type = ptr_type;
    task->button = (uint32_t) lround(button_d);
    task->state = state;
    task->fx = x;
    task->fy = y;
    task->time_ms = (uint32_t) (g_get_monotonic_time() / 1000);
    g_main_context_invoke_full(plugin.context, G_PRIORITY_DEFAULT, dispatch_pointer_on_webkit_thread, task, pointer_task_free);
    return platch_respond_success_std(responsehandle, &STDNULL);
}

static int on_dispatch_scroll(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view = get_view_arg(arg, responsehandle);
    if (view == NULL) {
        return 0;
    }
    double x = 0, y = 0, dx = 0, dy = 0;
    if (!get_number(arg, "x", &x) || !get_number(arg, "y", &y) || !get_number(arg, "dx", &dx) || !get_number(arg, "dy", &dy)) {
        return platch_respond_illegal_arg_std(responsehandle, "Expected `x`, `y`, `dx`, `dy`.");
    }

    struct scroll_task *task = calloc(1, sizeof *task);
    if (task == NULL) {
        return platch_respond_native_error_std(responsehandle, ENOMEM);
    }
    task->view = view_ref(view);
    task->fx = x;
    task->fy = y;
    task->dx = dx;
    task->dy = dy;
    task->time_ms = (uint32_t) (g_get_monotonic_time() / 1000);
    g_main_context_invoke_full(plugin.context, G_PRIORITY_DEFAULT, dispatch_scroll_on_webkit_thread, task, scroll_task_free);
    return platch_respond_success_std(responsehandle, &STDNULL);
}

static int on_commit_text(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view = get_view_arg(arg, responsehandle);
    if (view == NULL) {
        return 0;
    }
    const struct raw_std_value *text_val = raw_std_map_find_str(arg, "text");
    if (text_val == NULL || !raw_std_value_is_string(text_val)) {
        return platch_respond_illegal_arg_std(responsehandle, "Expected `arg['text']` to be a string.");
    }
    struct text_task *task = calloc(1, sizeof *task);
    if (task == NULL) {
        return platch_respond_native_error_std(responsehandle, ENOMEM);
    }
    task->view = view_ref(view);
    task->text = raw_std_string_dup(text_val);
    g_main_context_invoke_full(plugin.context, G_PRIORITY_DEFAULT, commit_text_on_webkit_thread, task, text_task_free);
    return platch_respond_success_std(responsehandle, &STDNULL);
}

static int on_send_key(const struct raw_std_value *arg, FlutterPlatformMessageResponseHandle *responsehandle) {
    struct view *view = get_view_arg(arg, responsehandle);
    if (view == NULL) {
        return 0;
    }
    const struct raw_std_value *key_val = raw_std_map_find_str(arg, "key");
    if (key_val == NULL || !raw_std_value_is_string(key_val)) {
        return platch_respond_illegal_arg_std(responsehandle, "Expected `arg['key']` to be a string.");
    }

    uint32_t key_code = 0;
    uint32_t hw_code = 0;
    if (raw_std_string_equals(key_val, "Backspace")) {
        key_code = XKB_KEY_BackSpace;
        hw_code = KEY_BACKSPACE + 8;
    } else if (raw_std_string_equals(key_val, "Enter")) {
        key_code = XKB_KEY_Return;
        hw_code = KEY_ENTER + 8;
    } else if (raw_std_string_equals(key_val, "Tab")) {
        key_code = XKB_KEY_Tab;
        hw_code = KEY_TAB + 8;
    } else if (raw_std_string_equals(key_val, "Escape")) {
        key_code = XKB_KEY_Escape;
        hw_code = KEY_ESC + 8;
    } else if (raw_std_string_equals(key_val, "ArrowLeft")) {
        key_code = XKB_KEY_Left;
        hw_code = KEY_LEFT + 8;
    } else if (raw_std_string_equals(key_val, "ArrowRight")) {
        key_code = XKB_KEY_Right;
        hw_code = KEY_RIGHT + 8;
    } else if (raw_std_string_equals(key_val, "ArrowUp")) {
        key_code = XKB_KEY_Up;
        hw_code = KEY_UP + 8;
    } else if (raw_std_string_equals(key_val, "ArrowDown")) {
        key_code = XKB_KEY_Down;
        hw_code = KEY_DOWN + 8;
    } else {
        return platch_respond_illegal_arg_std(responsehandle, "Unsupported `key`.");
    }

    struct key_task *task = calloc(1, sizeof *task);
    if (task == NULL) {
        return platch_respond_native_error_std(responsehandle, ENOMEM);
    }
    task->view = view_ref(view);
    task->key_code = key_code;
    task->hardware_key_code = hw_code;
    task->time_ms = (uint32_t) (g_get_monotonic_time() / 1000);
    g_main_context_invoke_full(plugin.context, G_PRIORITY_DEFAULT, send_key_on_webkit_thread, task, key_task_free);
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
    } else if (raw_std_string_equals(method, "goBack")) {
        return on_go_back(arg, responsehandle);
    } else if (raw_std_string_equals(method, "goForward")) {
        return on_go_forward(arg, responsehandle);
    } else if (raw_std_string_equals(method, "stopLoading")) {
        return on_stop_loading(arg, responsehandle);
    } else if (raw_std_string_equals(method, "setAllowedDomains")) {
        return on_set_allowed_domains(arg, responsehandle);
    } else if (raw_std_string_equals(method, "clearSession")) {
        return on_clear_session(arg, responsehandle);
    } else if (raw_std_string_equals(method, "dispatchTouch")) {
        return on_dispatch_touch(arg, responsehandle);
    } else if (raw_std_string_equals(method, "dispatchPointer")) {
        return on_dispatch_pointer(arg, responsehandle);
    } else if (raw_std_string_equals(method, "dispatchScroll")) {
        return on_dispatch_scroll(arg, responsehandle);
    } else if (raw_std_string_equals(method, "commitText")) {
        return on_commit_text(arg, responsehandle);
    } else if (raw_std_string_equals(method, "sendKey")) {
        return on_send_key(arg, responsehandle);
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
