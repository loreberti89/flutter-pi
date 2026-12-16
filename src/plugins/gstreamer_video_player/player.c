#define _GNU_SOURCE

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#include <time.h>

#include <drm_fourcc.h>
#include <gst/allocators/gstdmabuf.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <gst/gstmemory.h>
#include <gst/gstpad.h>
#include <gst/video/gstvideometa.h>
#include <sys/eventfd.h>

#include "flutter-pi.h"
#include "notifier_listener.h"
#include "platformchannel.h"
#include "pluginregistry.h"
#include "plugins/gstreamer_video_player.h"
#include "texture_registry.h"
#include "util/cloexec.h"
#include "util/collection.h"
#include "util/logging.h"
#include "window.h"
#include "timeline_feeder.h"

#ifdef DEBUG
    #define DEBUG_TRACE_BEGIN(player, name) trace_begin(player, name)
    #define DEBUG_TRACE_END(player, name) trace_end(player, name)
    #define DEBUG_TRACE_INSTANT(player, name) trace_instant(player, name)
#else
    #define DEBUG_TRACE_BEGIN(player, name) \
        do {                                \
        } while (0)
    #define DEBUG_TRACE_END(player, name) \
        do {                              \
        } while (0)
    #define DEBUG_TRACE_INSTANT(player, name) \
        do {                                  \
        } while (0)
#endif

#define LOG_GST_SET_STATE_ERROR(_element)                                                                               \
    LOG_ERROR(                                                                                                          \
        "setting gstreamer playback state failed. gst_element_set_state(element name: %s): GST_STATE_CHANGE_FAILURE\n", \
        GST_ELEMENT_NAME(_element)                                                                                      \
    )
#define LOG_GST_GET_STATE_ERROR(_element)                                                                          \
    LOG_ERROR(                                                                                                     \
        "last gstreamer state change failed. gst_element_get_state(element name: %s): GST_STATE_CHANGE_FAILURE\n", \
        GST_ELEMENT_NAME(_element)                                                                                 \
    )

#ifdef DEBUG
    #define GST_PLOG(player, tag, fmt, ...) \
        fprintf(stderr, "[GST-PLAYER #%" PRId64 "] [" tag "] " fmt "\n", \
            (player) ? (player)->texture_id : (int64_t)-1, ##__VA_ARGS__)
#else
    #define GST_PLOG(player, tag, fmt, ...) \
        do {                                \
        } while (0)
#endif

#define GST_PLOG_ERR(player, tag, fmt, ...) \
    fprintf(stderr, "[GST-PLAYER #%" PRId64 "] [ERROR] [" tag "] " fmt "\n", \
        (player) ? (player)->texture_id : (int64_t)-1, ##__VA_ARGS__)

#define GST_PLOG_WARN(player, tag, fmt, ...) \
    fprintf(stderr, "[GST-PLAYER #%" PRId64 "] [WARN] [" tag "] " fmt "\n", \
        (player) ? (player)->texture_id : (int64_t)-1, ##__VA_ARGS__)

UNUSED static const char *gst_state_change_return_name(GstStateChangeReturn ret) {
    switch (ret) {
        case GST_STATE_CHANGE_FAILURE: return "FAILURE";
        case GST_STATE_CHANGE_SUCCESS: return "SUCCESS";
        case GST_STATE_CHANGE_ASYNC: return "ASYNC";
        case GST_STATE_CHANGE_NO_PREROLL: return "NO_PREROLL";
        default: return "UNKNOWN";
    }
}


struct incomplete_video_info {
    bool has_resolution;
    bool has_fps;
    bool has_duration;
    bool has_seeking_info;
    struct video_info info;
};

enum playpause_state { kPaused, kPlaying, kStepping };

enum playback_direction { kForward, kBackward };

#define PLAYPAUSE_STATE_AS_STRING(playpause_state) \
    ((playpause_state) == kPaused   ? "paused" :   \
     (playpause_state) == kPlaying  ? "playing" :  \
     (playpause_state) == kStepping ? "stepping" : \
                                      "?")

struct gstplayer {
    pthread_mutex_t lock;

    struct flutterpi *flutterpi;
    void *userdata;

    char *video_uri;
    char *pipeline_description;

    GstStructure *headers;

    /**
     * @brief The desired playback rate that should be used when @ref playpause_state is kPlayingForward. (should be > 0)
     *
     */
    double playback_rate_forward;

    /**
     * @brief The desired playback rate that should be used when @ref playpause_state is kPlayingBackward. (should be < 0)
     *
     */
    double playback_rate_backward;

    /**
     * @brief True if the video should seemlessly start from the beginning once the end is reached.
     *
     */
    atomic_bool looping;

    /**
     * @brief The desired playback state. Either paused, playing, or single-frame stepping.
     *
     */
    enum playpause_state playpause_state;

    /**
     * @brief The desired playback direction.
     *
     */
    enum playback_direction direction;

    /**
     * @brief The actual, currently used playback rate.
     *
     */
    double current_playback_rate;

    /**
     * @brief The position reported if gstreamer position queries fail (for example, because gstreamer is currently
     * seeking to a new position. In that case, fallback_position_ms will be the seeking target position, so we report the
     * new position while we're seeking to it)
     */
    int64_t fallback_position_ms;

    /**
     * @brief True if there's a position that apply_playback_state should seek to.
     *
     */
    bool has_desired_position;

    /**
     * @brief True if gstplayer should seek to the nearest keyframe instead, which is a bit faster.
     *
     */
    bool do_fast_seeking;

    /**
     * @brief The position, if any, that apply_playback_state should seek to.
     *
     */
    int64_t desired_position_ms;

    struct notifier video_info_notifier, buffering_state_notifier, error_notifier, eos_notifier;
    bool is_eos;

    bool is_initialized;
    bool has_sent_info;
    struct incomplete_video_info info;

    bool has_gst_info;
    GstVideoInfo gst_info;

    struct texture *texture;
    int64_t texture_id;

    struct frame_interface *frame_interface;

    /**
     * @brief Plane mode: the video is shown on a KMS plane below flutter instead of in the texture.
     * (see gstplayer_set_plane_mode)
     *
     * plane_lock protects plane_window, plane_layer and plane_importer. It's taken on the streaming thread,
     * so it's only held briefly and never while changing the pipeline state.
     */
    pthread_mutex_t plane_lock;
    struct window *plane_window;
    struct window_video_layer *plane_layer;
    struct plane_importer *plane_importer;
    atomic_bool plane_failed;
    atomic_bool plane_fallback_notified;
    struct notifier plane_fallback_notifier;

    GstElement *pipeline, *sink;

    /// Set while the player is being destroyed: new samples are dropped, so no buffer of the decoder stays
    /// held (see gstplayer_destroy).
    atomic_bool stopping;
    GstBus *bus;
    sd_event_source *busfd_events;

    bool is_live;

    uint64_t sample_count;
    int async_position_query_count;

    /**
     * @brief Clock the pipeline should use (e.g. a shared GstNetClientClock), or NULL for automatic clock selection.
     * Owned reference. Only accessed on the platform thread.
     */
    GstClock *sync_clock;

    /**
     * @brief Fixed pipeline latency to use, or GST_CLOCK_TIME_NONE for the automatically computed one.
     */
    GstClockTime sync_latency;

    /**
     * @brief True if playback was started with @ref gstplayer_play_at, i.e. base_time is shared with other nodes
     * and the pipeline start_time is GST_CLOCK_TIME_NONE (base_time is never recomputed by the pipeline).
     */
    bool sync_mode;

    /**
     * @brief The base time currently applied in sync mode (pipeline clock domain).
     */
    GstClockTime sync_base_time;

    /**
     * @brief True if apply_playback_state should (re)start the pipeline with @ref desired_base_time.
     */
    bool has_desired_base_time;
    GstClockTime desired_base_time;

    /**
     * @brief Feeds the clips of a timeline into the pipeline's appsrc named "timeline", if it has one
     * (see @ref gstplayer_timeline_add_clip). NULL otherwise.
     */
    struct timeline_feeder *timeline;
};

bool gstplayer_is_live(struct gstplayer *player) {
    return player->is_live;
}

#define MAX_N_PLANES 4
#define MAX_N_EGL_DMABUF_IMAGE_ATTRIBUTES 6 + 6 * MAX_N_PLANES + 1

UNUSED static inline void lock(struct gstplayer *player) {
    pthread_mutex_lock(&player->lock);
}

UNUSED static inline void unlock(struct gstplayer *player) {
    pthread_mutex_unlock(&player->lock);
}

UNUSED static inline void trace_instant(struct gstplayer *player, const char *name) {
    return flutterpi_trace_event_instant(player->flutterpi, name);
}

UNUSED static inline void trace_begin(struct gstplayer *player, const char *name) {
    return flutterpi_trace_event_begin(player->flutterpi, name);
}

UNUSED static inline void trace_end(struct gstplayer *player, const char *name) {
    return flutterpi_trace_event_end(player->flutterpi, name);
}

static int maybe_send_info(struct gstplayer *player) {
    struct video_info *duped;

/* LOG_ERROR(
    "VIDEO INFO FLAGS: res=%d fps=%d duration=%d seeking=%d\n",
    player->info.has_resolution,
    player->info.has_fps,
    player->info.has_duration,
    player->info.has_seeking_info
);	 */

    if (player->info.has_resolution && player->info.has_fps && player->info.has_duration && player->info.has_seeking_info) {
        // we didn't send the info yet but we have complete video info now.
        // send it!
 LOG_ERROR("VIDEO INFO: sending initialized event\n"); 
       duped = memdup(&(player->info.info), sizeof(player->info.info));
        if (duped == NULL) {
            return ENOMEM;
        }

        notifier_notify(&player->video_info_notifier, duped);
    }
    return 0;
}

static void fetch_duration(struct gstplayer *player) {
    gboolean ok;
    int64_t duration;

    ok = gst_element_query_duration(player->pipeline, GST_FORMAT_TIME, &duration);
    if (ok == FALSE) {
        if (player->is_live) {
            player->info.info.duration_ms = INT64_MAX;
            player->info.has_duration = true;
            return;
        } else {
            LOG_ERROR("Could not fetch duration. (gst_element_query_duration)\n");
            return;
        }
    }

    player->info.info.duration_ms = GST_TIME_AS_MSECONDS(duration);
    player->info.has_duration = true;
}

static void fetch_seeking(struct gstplayer *player) {
    GstQuery *seeking_query;
    gboolean ok, seekable;
    int64_t seek_begin, seek_end;

    seeking_query = gst_query_new_seeking(GST_FORMAT_TIME);
    ok = gst_element_query(player->pipeline, seeking_query);
    if (ok == FALSE) {
        if (player->is_live) {
            player->info.info.can_seek = false;
            player->info.info.seek_begin_ms = 0;
            player->info.info.seek_end_ms = 0;
            player->info.has_seeking_info = true;
            return;
        } else {
            LOG_DEBUG("Could not query seeking info. (gst_element_query)\n");
            return;
        }
    }

    gst_query_parse_seeking(seeking_query, NULL, &seekable, &seek_begin, &seek_end);

    gst_query_unref(seeking_query);

    player->info.info.can_seek = seekable;
    player->info.info.seek_begin_ms = GST_TIME_AS_MSECONDS(seek_begin);
    player->info.info.seek_end_ms = GST_TIME_AS_MSECONDS(seek_end);
    player->info.has_seeking_info = true;
}

static void update_buffering_state(struct gstplayer *player) {
    struct buffering_state *state;
    GstBufferingMode mode;
    GstQuery *query;
    gboolean ok, busy;
    int64_t start, stop, buffering_left;
    int n_ranges, percent, avg_in, avg_out;

    query = gst_query_new_buffering(GST_FORMAT_TIME);
    ok = gst_element_query(player->pipeline, query);
    if (ok == FALSE) {
        LOG_ERROR("Could not query buffering state. (gst_element_query)\n");
        goto fail_unref_query;
    }

    gst_query_parse_buffering_percent(query, &busy, &percent);
    gst_query_parse_buffering_stats(query, &mode, &avg_in, &avg_out, &buffering_left);

    n_ranges = (int) gst_query_get_n_buffering_ranges(query);

    state = malloc(sizeof(*state) + n_ranges * sizeof(struct buffering_range));
    if (state == NULL) {
        goto fail_unref_query;
    }

    for (int i = 0; i < n_ranges; i++) {
        ok = gst_query_parse_nth_buffering_range(query, (unsigned int) i, &start, &stop);
        if (ok == FALSE) {
            LOG_ERROR("Could not parse %dth buffering range from buffering state. (gst_query_parse_nth_buffering_range)\n", i);
            goto fail_free_state;
        }

        state->ranges[i].start_ms = GST_TIME_AS_MSECONDS(start);
        state->ranges[i].stop_ms = GST_TIME_AS_MSECONDS(stop);
    }

    gst_query_unref(query);

    state->percent = percent;
    state->mode =
        (mode == GST_BUFFERING_STREAM    ? BUFFERING_MODE_STREAM :
         mode == GST_BUFFERING_DOWNLOAD  ? BUFFERING_MODE_DOWNLOAD :
         mode == GST_BUFFERING_TIMESHIFT ? BUFFERING_MODE_TIMESHIFT :
         mode == GST_BUFFERING_LIVE      ? BUFFERING_MODE_LIVE :
                                           (assert(0), BUFFERING_MODE_STREAM));
    state->avg_in = avg_in;
    state->avg_out = avg_out;
    state->time_left_ms = buffering_left;
    state->n_ranges = n_ranges;

    notifier_notify(&player->buffering_state_notifier, state);
    return;

fail_free_state:
    free(state);

fail_unref_query:
    gst_query_unref(query);
}

static int init(struct gstplayer *player, bool force_sw_decoders);

static void maybe_deinit(struct gstplayer *player);

/**
 * @brief (Re)start the pipeline in PLAYING with the shared base time in @ref gstplayer::desired_base_time.
 *
 * The pipeline only distributes base_time (and selects its clock) on the PAUSED -> PLAYING transition, so if the
 * pipeline is (going to) PLAYING we first request PAUSED. start_time is set to GST_CLOCK_TIME_NONE so GstPipeline
 * never recomputes base_time (neither on PAUSED -> PLAYING nor after flushing seeks).
 * Never blocks: all state changes may complete asynchronously.
 */
static int apply_shared_base_time(struct gstplayer *player, GstState current_state, GstState pending_state) {
    GstStateChangeReturn ret;
    GstClock *clock;

    if (current_state == GST_STATE_PLAYING || pending_state == GST_STATE_PLAYING) {
        ret = gst_element_set_state(player->pipeline, GST_STATE_PAUSED);
        GST_PLOG(player, "SYNC", "Re-arming base time: gst_element_set_state(PAUSED) returned %s", gst_state_change_return_name(ret));
        if (ret == GST_STATE_CHANGE_FAILURE) {
            GST_PLOG_ERR(player, "SYNC", "Setting pipeline to PAUSED before applying base time failed!");
            return EIO;
        }
    }

    gst_element_set_start_time(player->pipeline, GST_CLOCK_TIME_NONE);
    gst_element_set_base_time(player->pipeline, player->desired_base_time);

    clock = gst_pipeline_get_pipeline_clock(GST_PIPELINE(player->pipeline));
    if (clock != NULL) {
        GstClockTime now = gst_clock_get_time(clock);
        GstClockTimeDiff until_start = GST_CLOCK_DIFF(now, player->desired_base_time);

        if (until_start < 0) {
            GST_PLOG_WARN(player, "SYNC", "Base time %" GST_TIME_FORMAT " is %" PRId64 " ms in the past (clock %s, synced=%d): "
                "first frames will be late/dropped",
                GST_TIME_ARGS(player->desired_base_time), (int64_t) GST_TIME_AS_MSECONDS(-until_start), GST_OBJECT_NAME(clock),
                gst_clock_is_synced(clock));
        } else {
            GST_PLOG(player, "SYNC", "Base time %" GST_TIME_FORMAT " -> playback starts in %" PRId64 " ms (clock %s, synced=%d)",
                GST_TIME_ARGS(player->desired_base_time), (int64_t) GST_TIME_AS_MSECONDS(until_start), GST_OBJECT_NAME(clock),
                gst_clock_is_synced(clock));
        }
        gst_object_unref(clock);
    }

    ret = gst_element_set_state(player->pipeline, GST_STATE_PLAYING);
    GST_PLOG(player, "SYNC", "gst_element_set_state(PLAYING) with shared base time returned %s", gst_state_change_return_name(ret));
    if (ret == GST_STATE_CHANGE_FAILURE) {
        GST_PLOG_ERR(player, "SYNC", "Setting pipeline to PLAYING with shared base time failed!");
        return EIO;
    }

    player->sync_mode = true;
    player->sync_base_time = player->desired_base_time;
    player->has_desired_base_time = false;
    return 0;
}

/**
 * @brief GST_SEEK_FLAG_SEGMENT while looping forward, else 0.
 *
 * A segment seek makes the pipeline post SEGMENT_DONE (instead of EOS) at the end of the file, and the loop is then
 * a non-flushing seek back to 0 (see GST_MESSAGE_SEGMENT_DONE): the decoder and the sinks keep running and
 * running-time continues, so the loop has no gap and a shared base time (playAt) stays valid without re-arming.
 * Every seek while looping must carry it (an instant rate change is refused if its flags differ from the segment's).
 *
 * Only for the default pipeline (uridecodebin, one file). Custom pipelines keep the flushing loop on EOS:
 * splitmuxsrc (gapless playlists) stalls after its first part on a segment seek, with neither SEGMENT_DONE nor EOS
 * (GStreamer 1.26, tested on Pi 4).
 */
static GstSeekFlags loop_segment_flag(struct gstplayer *player) {
    return player->looping && player->direction == kForward && player->pipeline_description == NULL ? GST_SEEK_FLAG_SEGMENT :
                                                                                                     GST_SEEK_FLAG_NONE;
}

static int apply_playback_state(struct gstplayer *player) {
    GstStateChangeReturn ok;
    GstState desired_state, current_state = GST_STATE_VOID_PENDING, pending_state = GST_STATE_VOID_PENDING;
    double desired_rate;
    int64_t position;

    desired_state = player->playpause_state == kPlaying ? GST_STATE_PLAYING : GST_STATE_PAUSED; /* use GST_STATE_PAUSED if we're stepping */
    /// Use 1.0 if we're stepping, otherwise use the stored playback rate for the current direction.
    if (player->playpause_state == kStepping) {
        desired_rate = player->direction == kForward ? 1.0 : -1.0;
    } else {
        desired_rate = player->direction == kForward ? player->playback_rate_forward : player->playback_rate_backward;
    }

    gst_element_get_state(player->pipeline, &current_state, &pending_state, 0);

    GST_PLOG(player, "STATE", "apply_playback_state: desired_playpause=%s, desired_rate=%.4f (curr=%.4f), has_des_pos=%d (pos=%" PRId64 " ms), looping=%d, pipe: curr=%s, pend=%s",
        PLAYPAUSE_STATE_AS_STRING(player->playpause_state),
        desired_rate,
        player->current_playback_rate,
        player->has_desired_position,
        player->desired_position_ms,
        player->looping,
        gst_element_state_get_name(current_state),
        gst_element_state_get_name(pending_state)
    );

    // A shared-base-time (re)start (playAt, sync loop) of a pipeline that is PLAYING goes to PAUSED *before* its
    // flushing seek, like a freshly prerolled pipeline. A flushing seek while PLAYING makes the sinks lose their
    // state, and the PAUSED -> PLAYING requested on top of that by apply_shared_base_time left the pipeline stuck
    // in ASYNC (never back to PLAYING, position frozen at the seek target).
    if (player->has_desired_base_time && desired_state == GST_STATE_PLAYING &&
        (current_state == GST_STATE_PLAYING || pending_state == GST_STATE_PLAYING)) {
        GstStateChangeReturn pause_ret = gst_element_set_state(player->pipeline, GST_STATE_PAUSED);
        GST_PLOG(player, "SYNC", "Re-arming base time: pausing before the seek, gst_element_set_state(PAUSED) returned %s",
            gst_state_change_return_name(pause_ret));
        if (pause_ret == GST_STATE_CHANGE_FAILURE) {
            GST_PLOG_ERR(player, "SYNC", "Setting pipeline to PAUSED before applying base time failed!");
            player->has_desired_base_time = false;
            return EIO;
        }
        gst_element_get_state(player->pipeline, &current_state, &pending_state, 0);
    }

    if (player->current_playback_rate != desired_rate || player->has_desired_position) {
        gboolean instant_rate_ok = FALSE;

        // Try GST_SEEK_FLAG_INSTANT_RATE_CHANGE first if only playback speed is being changed (no seek position specified)
        if (!player->has_desired_position && player->direction == kForward) {
#ifndef GST_SEEK_FLAG_INSTANT_RATE_CHANGE
#define GST_SEEK_FLAG_INSTANT_RATE_CHANGE (1 << 10)
#endif
            GST_PLOG(player, "SPEED", "Requesting INSTANT_RATE_CHANGE: %.4fx -> %.4fx (no flush, seamless)",
                player->current_playback_rate, desired_rate);

            gboolean seek_res = gst_element_seek(
                GST_ELEMENT(player->pipeline),
                desired_rate,
                GST_FORMAT_TIME,
                GST_SEEK_FLAG_INSTANT_RATE_CHANGE | loop_segment_flag(player),
                GST_SEEK_TYPE_NONE,
                0,
                GST_SEEK_TYPE_NONE,
                0
            );
            if (seek_res) {
                GST_PLOG(player, "SPEED", "✅ INSTANT_RATE_CHANGE to %.4fx SUCCEEDED seamlessly!", desired_rate);
                player->current_playback_rate = desired_rate;
                instant_rate_ok = TRUE;
            } else {
                GST_PLOG_WARN(player, "SPEED", "⚠️ INSTANT_RATE_CHANGE to %.4fx REFUSED (curr_state=%s, pend_state=%s) -> falling back to FLUSHING seek...",
                    desired_rate, gst_element_state_get_name(current_state), gst_element_state_get_name(pending_state));
            }
        }

        if (!instant_rate_ok) {
            if (player->has_desired_position) {
                position = player->desired_position_ms * GST_MSECOND;
                GST_PLOG(player, "SEEK", "Flushing seek to target position: %" PRId64 " ms (fast=%d, rate=%.4f)",
                    player->desired_position_ms, player->do_fast_seeking, desired_rate);
            } else {
                gboolean qok = gst_element_query_position(GST_ELEMENT(player->pipeline), GST_FORMAT_TIME, &position);
                if (qok == FALSE) {
                    GST_PLOG_ERR(player, "SPEED", "❌ Could not query position for speed change flushing seek! (pipe: curr=%s, pend=%s)",
                        gst_element_state_get_name(current_state), gst_element_state_get_name(pending_state));
                    return EIO;
                }
                GST_PLOG(player, "SPEED", "Speed change flushing seek fallback: current position=%" PRId64 " ms (%" GST_TIME_FORMAT "), rate=%.4fx",
                    GST_TIME_AS_MSECONDS(position), GST_TIME_ARGS(position), desired_rate);
            }

            if (player->direction == kForward) {
                GST_PLOG(player, "SEEK", "gst_element_seek(rate=%.4f, start=%" GST_TIME_FORMAT ", end=NONE, flags=FLUSH|%s)",
                    desired_rate,
                    GST_TIME_ARGS(position),
                    player->do_fast_seeking ? "KEY_UNIT|SNAP" : "ACCURATE");

                ok = gst_element_seek(
                    GST_ELEMENT(player->pipeline),
                    desired_rate,
                    GST_FORMAT_TIME,
                    GST_SEEK_FLAG_FLUSH | loop_segment_flag(player) |
                        (player->do_fast_seeking ? GST_SEEK_FLAG_KEY_UNIT | GST_SEEK_FLAG_SNAP_NEAREST : GST_SEEK_FLAG_ACCURATE),
                    GST_SEEK_TYPE_SET,
                    position,
                    GST_SEEK_TYPE_SET,
                    GST_CLOCK_TIME_NONE
                );
                if (ok == FALSE) {
                    GST_PLOG_ERR(player, "SEEK", "❌ Flushing seek FAILED! speed=%.4f, pos=%" PRId64 " ms (%" GST_TIME_FORMAT ")",
                        desired_rate, GST_TIME_AS_MSECONDS(position), GST_TIME_ARGS(position));
                    return EIO;
                } else {
                    GST_PLOG(player, "SEEK", "✅ Flushing seek initiated successfully! (pos=%" PRId64 " ms, rate=%.4f)",
                        GST_TIME_AS_MSECONDS(position), desired_rate);
                }
            } else {
                GST_PLOG(player, "SEEK", "gst_element_seek BACKWARD(rate=%.4f, start=0, stop=%" GST_TIME_FORMAT ")",
                    desired_rate, GST_TIME_ARGS(position));

                ok = gst_element_seek(
                    GST_ELEMENT(player->pipeline),
                    desired_rate,
                    GST_FORMAT_TIME,
                    GST_SEEK_FLAG_FLUSH |
                        (player->do_fast_seeking ? GST_SEEK_FLAG_KEY_UNIT | GST_SEEK_FLAG_SNAP_NEAREST : GST_SEEK_FLAG_ACCURATE),
                    GST_SEEK_TYPE_SET,
                    0,
                    GST_SEEK_TYPE_SET,
                    position
                );

                if (ok == FALSE) {
                    GST_PLOG_ERR(player, "SEEK", "❌ Backward seek FAILED! speed=%.4f, pos=%" PRId64 " ms",
                        desired_rate, GST_TIME_AS_MSECONDS(position));
                    return EIO;
                }
            }

            player->current_playback_rate = desired_rate;
            player->fallback_position_ms = GST_TIME_AS_MSECONDS(position);
            player->has_desired_position = false;
        }
    }

    DEBUG_TRACE_BEGIN(player, "gst_element_get_state");
    ok = gst_element_get_state(player->pipeline, &current_state, &pending_state, 0);
    DEBUG_TRACE_END(player, "gst_element_get_state");

    if (ok == GST_STATE_CHANGE_FAILURE) {
        GST_PLOG_ERR(player, "STATE", "❌ gst_element_get_state returned FAILURE on %s", GST_ELEMENT_NAME(player->pipeline));
        DEBUG_TRACE_END(player, "apply_playback_state");
        return EIO;
    }

    if (player->has_desired_base_time && desired_state == GST_STATE_PLAYING) {
        int sync_ok = apply_shared_base_time(player, current_state, pending_state);
        DEBUG_TRACE_END(player, "apply_playback_state");
        return sync_ok;
    }

    if (pending_state == GST_STATE_VOID_PENDING) {
        if (current_state == desired_state) {
            // we're already in the desired state, and we're also not changing it
            // no need to do anything.
            DEBUG_TRACE_END(player, "apply_playback_state");
            return 0;
        }

        GST_PLOG(player, "STATE", "Setting state: %s -> %s...",
            gst_element_state_get_name(current_state), gst_element_state_get_name(desired_state));

        DEBUG_TRACE_BEGIN(player, "gst_element_set_state");
        ok = gst_element_set_state(player->pipeline, desired_state);
        DEBUG_TRACE_END(player, "gst_element_set_state");

        GST_PLOG(player, "STATE", "gst_element_set_state(%s) returned %s (%d)",
            gst_element_state_get_name(desired_state), gst_state_change_return_name(ok), ok);

        if (ok == GST_STATE_CHANGE_FAILURE) {
            GST_PLOG_ERR(player, "STATE", "❌ Setting pipeline playback state to %s failed!", gst_element_state_get_name(desired_state));
            DEBUG_TRACE_END(player, "apply_playback_state");
            return EIO;
        }
    } else if (pending_state != desired_state) {
        GST_PLOG_WARN(player, "STATE", "⚠️ State change in progress (current=%s, pending=%s)! Setting state to desired=%s...",
            gst_element_state_get_name(current_state), gst_element_state_get_name(pending_state), gst_element_state_get_name(desired_state));

        DEBUG_TRACE_BEGIN(player, "gst_element_set_state");
        ok = gst_element_set_state(player->pipeline, desired_state);
        DEBUG_TRACE_END(player, "gst_element_set_state");

        GST_PLOG(player, "STATE", "gst_element_set_state(%s) returned %s (%d)",
            gst_element_state_get_name(desired_state), gst_state_change_return_name(ok), ok);

        if (ok == GST_STATE_CHANGE_FAILURE) {
            GST_PLOG_ERR(player, "STATE", "❌ Setting pipeline playback state to %s failed!", gst_element_state_get_name(desired_state));
            DEBUG_TRACE_END(player, "apply_playback_state");
            return EIO;
        }
    }

    DEBUG_TRACE_END(player, "apply_playback_state");
    return 0;
}

/**
 * @brief Get the running-time of the end of the stream (i.e. the running-time of EOS) for the sync loop.
 *
 * The end is the stream duration (falls back to the end of the last rendered buffer if the duration is unknown),
 * converted with the segment of the appsink "last-sample" (enabled by default on basesink), so it is independent of
 * the position the current segment started at. Must be called before the next flushing seek (which clears the last
 * sample).
 */
static bool get_last_buffer_end_running_time(struct gstplayer *player, GstClockTime *running_time_out) {
    const GstSegment *segment;
    GstClockTime end, running_time;
    GstSample *sample;
    GstBuffer *buffer;
    bool ok = false;

    sample = gst_base_sink_get_last_sample(GST_BASE_SINK(player->sink));
    if (sample == NULL) {
        return false;
    }

    buffer = gst_sample_get_buffer(sample);
    segment = gst_sample_get_segment(sample);
    if (buffer == NULL || segment == NULL || segment->format != GST_FORMAT_TIME || !GST_BUFFER_PTS_IS_VALID(buffer)) {
        goto out_unref_sample;
    }

    // The loop ends at the stream duration, the same value the app gets as the video duration and uses to compute
    // the shared timeline. The end of the last buffer can differ from it by a frame depending on the decoder and
    // the output path (e.g. Pi 4 hardware decoder + KMS plane vs Pi 5 software decoder): using it shifted every
    // loop by that frame, so nodes drifted apart by one frame per loop.
    gint64 duration = -1;
    if (gst_element_query_duration(player->pipeline, GST_FORMAT_TIME, &duration) && duration > 0) {
        end = (GstClockTime) duration;
    } else {
        end = GST_BUFFER_PTS(buffer);
        if (GST_BUFFER_DURATION_IS_VALID(buffer)) {
            end += GST_BUFFER_DURATION(buffer);
        } else if (player->has_gst_info && GST_VIDEO_INFO_FPS_N(&player->gst_info) > 0) {
            end += gst_util_uint64_scale_int(GST_SECOND, GST_VIDEO_INFO_FPS_D(&player->gst_info), GST_VIDEO_INFO_FPS_N(&player->gst_info));
        }
    }

    if (GST_CLOCK_TIME_IS_VALID(segment->stop) && end > segment->stop) {
        end = segment->stop;
    }

    running_time = gst_segment_to_running_time(segment, GST_FORMAT_TIME, end);
    if (GST_CLOCK_TIME_IS_VALID(running_time)) {
        *running_time_out = running_time;
        ok = true;
    }

out_unref_sample:
    gst_sample_unref(sample);
    return ok;
}

static void on_bus_message(struct gstplayer *player, GstMessage *msg) {
    GstState old, current, pending, requested;
    GError *error;
    gchar *debug_info;

    DEBUG_TRACE_BEGIN(player, "on_bus_message");
    switch (GST_MESSAGE_TYPE(msg)) {
        case GST_MESSAGE_ERROR:
            gst_message_parse_error(msg, &error, &debug_info);

            GST_PLOG_ERR(
                player,
                "BUS",
                "❌ GStreamer ERROR from %s: code=%d, domain=%s, msg=\"%s\", debug=\"%s\"",
                GST_MESSAGE_SRC_NAME(msg),
                error->code,
                g_quark_to_string(error->domain),
                error->message,
                debug_info ? debug_info : "none"
            );
            g_clear_error(&error);
            g_free(debug_info);
            break;

        case GST_MESSAGE_WARNING:
            gst_message_parse_warning(msg, &error, &debug_info);
            GST_PLOG_WARN(
                player,
                "BUS",
                "⚠️ GStreamer WARNING from %s: code=%d, domain=%s, msg=\"%s\", debug=\"%s\"",
                GST_MESSAGE_SRC_NAME(msg),
                error->code,
                g_quark_to_string(error->domain),
                error->message,
                debug_info ? debug_info : "none"
            );
            g_clear_error(&error);
            g_free(debug_info);
            break;

        case GST_MESSAGE_INFO:
            gst_message_parse_info(msg, &error, &debug_info);
            GST_PLOG(
                player,
                "BUS",
                "ℹ️ GStreamer INFO from %s: \"%s\", debug=\"%s\"",
                GST_MESSAGE_SRC_NAME(msg),
                error->message,
                debug_info ? debug_info : "none"
            );
            g_clear_error(&error);
            g_free(debug_info);
            break;

        case GST_MESSAGE_BUFFERING: {
            GstBufferingMode mode;
            int64_t buffering_left;
            int percent, avg_in, avg_out;

            gst_message_parse_buffering(msg, &percent);
            gst_message_parse_buffering_stats(msg, &mode, &avg_in, &avg_out, &buffering_left);

            GST_PLOG(
                player,
                "BUS",
                "⏳ BUFFERING from %s: %d%% (mode=%s, in=%d B/s, out=%d B/s, left=%" PRId64 " ms)",
                GST_MESSAGE_SRC_NAME(msg),
                percent,
                mode == GST_BUFFERING_STREAM    ? "stream" :
                mode == GST_BUFFERING_DOWNLOAD  ? "download" :
                mode == GST_BUFFERING_TIMESHIFT ? "timeshift" :
                mode == GST_BUFFERING_LIVE      ? "live" :
                                                  "?",
                avg_in,
                avg_out,
                buffering_left
            );

            DEBUG_TRACE_BEGIN(player, "update_buffering_state");
            update_buffering_state(player);
            DEBUG_TRACE_END(player, "update_buffering_state");

            break;
        };

        case GST_MESSAGE_STATE_CHANGED:
            gst_message_parse_state_changed(msg, &old, &current, &pending);

            if (GST_MESSAGE_SRC(msg) == GST_OBJECT(player->pipeline) ||
                GST_MESSAGE_SRC(msg) == GST_OBJECT(player->sink)) {
                GST_PLOG(
                    player,
                    "BUS",
                    "🔄 STATE_CHANGED [%s]: %s -> %s (pending: %s)",
                    GST_MESSAGE_SRC_NAME(msg),
                    gst_element_state_get_name(old),
                    gst_element_state_get_name(current),
                    gst_element_state_get_name(pending)
                );
            }

            if (GST_MESSAGE_SRC(msg) == GST_OBJECT(player->pipeline)) {
                if (!player->info.has_duration && (current == GST_STATE_PAUSED || current == GST_STATE_PLAYING)) {
                    DEBUG_TRACE_BEGIN(player, "fetch video info");
                    fetch_duration(player);
                    fetch_seeking(player);
                    maybe_send_info(player);
                    DEBUG_TRACE_END(player, "fetch video info");
                }
            }
            break;

        case GST_MESSAGE_ASYNC_DONE:
            GST_PLOG(player, "BUS", "✅ ASYNC_DONE from %s: preroll completed, pipeline ready", GST_MESSAGE_SRC_NAME(msg));
            break;

        case GST_MESSAGE_LATENCY:
            GST_PLOG(player, "BUS", "Redistributing latency (from %s)...", GST_MESSAGE_SRC_NAME(msg));
            DEBUG_TRACE_BEGIN(player, "gst_bin_recalculate_latency");
            gst_bin_recalculate_latency(GST_BIN(player->pipeline));
            DEBUG_TRACE_END(player, "gst_bin_recalculate_latency");
            break;

        case GST_MESSAGE_EOS:
            GST_PLOG(
                player,
                "BUS",
                "🏁 GST_MESSAGE_EOS from src=%s (looping=%d, playpause=%s)",
                GST_MESSAGE_SRC_NAME(msg),
                player->looping,
                PLAYPAUSE_STATE_AS_STRING(player->playpause_state)
            );
            if (!player->looping && !player->is_eos) {
                player->is_eos = true;
                GST_PLOG(player, "LOOP", "📢 Notifying EOS from GST_MESSAGE_EOS to Flutter");
                notifier_notify(&player->eos_notifier, NULL);
            }
            break;

        case GST_MESSAGE_SEGMENT_DONE:
            // End of a segment-seek loop (see loop_segment_flag): the data already queued is still playing.
            if (loop_segment_flag(player) != GST_SEEK_FLAG_NONE) {
                gboolean seek_ok = gst_element_seek(
                    GST_ELEMENT(player->pipeline),
                    player->current_playback_rate,
                    GST_FORMAT_TIME,
                    GST_SEEK_FLAG_SEGMENT | GST_SEEK_FLAG_ACCURATE,
                    GST_SEEK_TYPE_SET,
                    0,
                    GST_SEEK_TYPE_SET,
                    GST_CLOCK_TIME_NONE
                );
                if (seek_ok) {
                    GST_PLOG(player, "LOOP", "🔄 SEGMENT_DONE: gapless loop, non-flushing segment seek to 0");
                } else {
                    GST_PLOG_ERR(player, "LOOP", "❌ SEGMENT_DONE: non-flushing segment seek to 0 FAILED!");
                }
            } else if (!player->is_eos) {
                // Looping was turned off during a looping segment: the segment end is the end of the video.
                GST_PLOG(player, "LOOP", "📢 SEGMENT_DONE with looping off: notifying EOS to Flutter");
                player->is_eos = true;
                notifier_notify(&player->eos_notifier, NULL);
            }
            break;

        case GST_MESSAGE_CLOCK_LOST:
            GST_PLOG_WARN(
                player,
                "BUS",
                "⚠️ GST_MESSAGE_CLOCK_LOST from %s! Pipeline clock invalid, restarting...",
                GST_MESSAGE_SRC_NAME(msg)
            );
            gst_element_set_state(player->pipeline, GST_STATE_PAUSED);
            gst_element_set_state(player->pipeline, GST_STATE_PLAYING);
            break;

        case GST_MESSAGE_REQUEST_STATE:
            gst_message_parse_request_state(msg, &requested);
            GST_PLOG(
                player,
                "BUS",
                "State change to %s requested by %s",
                gst_element_state_get_name(requested),
                GST_MESSAGE_SRC_NAME(msg)
            );
            DEBUG_TRACE_BEGIN(player, "gst_element_set_state");
            gst_element_set_state(GST_ELEMENT(player->pipeline), requested);
            DEBUG_TRACE_END(player, "gst_element_set_state");
            break;

        case GST_MESSAGE_APPLICATION:
            if (gst_message_has_name(msg, "appsink-eos")) {
                GST_PLOG(
                    player,
                    "BUS",
                    "🛑 GST_MESSAGE_APPLICATION: 'appsink-eos' received (looping=%d, current_rate=%.4f)",
                    player->looping,
                    player->current_playback_rate
                );

                if (player->looping) {
                    GST_PLOG(
                        player,
                        "LOOP",
                        "🔄 Looping active: seeking back to 0 (FLUSH | ACCURATE, rate=%.4f)...",
                        player->current_playback_rate
                    );

                    if (player->sync_mode && player->playpause_state == kPlaying && player->direction == kForward) {
                        // The flushing seek below restarts running-time at 0 while start_time is NONE (base_time is
                        // kept), so without a shift the new loop would be "late" by the whole duration. Shift base_time
                        // by the running-time of EOS: every node with the same content computes the same value, so all
                        // loops restart at the same clock time without any network round trip.
                        GstClockTime eos_running_time;
                        if (get_last_buffer_end_running_time(player, &eos_running_time)) {
                            player->desired_base_time = player->sync_base_time + eos_running_time;
                            player->has_desired_base_time = true;
                            GST_PLOG(player, "SYNC", "Sync loop: EOS running-time=%" GST_TIME_FORMAT ", base time %" GST_TIME_FORMAT
                                " -> %" GST_TIME_FORMAT,
                                GST_TIME_ARGS(eos_running_time), GST_TIME_ARGS(player->sync_base_time),
                                GST_TIME_ARGS(player->desired_base_time));
                        } else {
                            GST_PLOG_WARN(player, "SYNC", "Sync loop: could not determine EOS running-time, base time not shifted "
                                "(frames will be late until resynced with playAt)");
                        }
                    }

                    DEBUG_TRACE_BEGIN(player, "gst_element_seek");
                    gboolean loop_seek_ok = gst_element_seek(
                        GST_ELEMENT(player->pipeline),
                        player->current_playback_rate,
                        GST_FORMAT_TIME,
                        GST_SEEK_FLAG_FLUSH | GST_SEEK_FLAG_ACCURATE | loop_segment_flag(player),
                        GST_SEEK_TYPE_SET,
                        0,
                        GST_SEEK_TYPE_SET,
                        GST_CLOCK_TIME_NONE
                    );
                    DEBUG_TRACE_END(player, "gst_element_seek");

                    if (loop_seek_ok) {
                        GST_PLOG(player, "LOOP", "✅ Loop seek to 0 succeeded, re-applying playback state...");
                    } else {
                        GST_PLOG_ERR(player, "LOOP", "❌ Loop seek to 0 FAILED (gst_element_seek returned FALSE)!");
                    }

                    apply_playback_state(player);
                } else {
                    GST_PLOG(player, "LOOP", "ℹ️ 'appsink-eos' received but looping is FALSE -> end of video, notifying EOS");
                    if (!player->is_eos) {
                        player->is_eos = true;
                        GST_PLOG(player, "LOOP", "📢 Notifying EOS from appsink-eos to Flutter");
                        notifier_notify(&player->eos_notifier, NULL);
                    }
                }
            } else {
                const GstStructure *s = gst_message_get_structure(msg);
                GST_PLOG(player, "BUS", "ℹ️ GST_MESSAGE_APPLICATION: %s", s ? gst_structure_get_name(s) : "unknown");
            }
            break;

        default:
            break;
    }
    DEBUG_TRACE_END(player, "on_bus_message");
    return;
}

/// Runs in the thread that posts the message, right after an element opened its device (NULL -> READY): the v4l2
/// decoders open it without O_CLOEXEC, see fds_set_cloexec.
static GstBusSyncReply on_bus_sync_message(GstBus *bus, GstMessage *msg, gpointer userdata) {
    GstState old, current, pending;

    (void) bus;
    (void) userdata;

    if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_STATE_CHANGED) {
        gst_message_parse_state_changed(msg, &old, &current, &pending);
        if (old == GST_STATE_NULL && current == GST_STATE_READY) {
            fds_set_cloexec();
        }
    }
    return GST_BUS_PASS;
}

static int on_bus_fd_ready(sd_event_source *s, int fd, uint32_t revents, void *userdata) {
    struct gstplayer *player;
    GstMessage *msg;

    (void) s;
    (void) fd;
    (void) revents;

    player = userdata;

    DEBUG_TRACE_BEGIN(player, "on_bus_fd_ready");

    msg = gst_bus_pop(player->bus);
    if (msg != NULL) {
        on_bus_message(player, msg);
        gst_message_unref(msg);
    }

    DEBUG_TRACE_END(player, "on_bus_fd_ready");

    return 0;
}

static GstPadProbeReturn on_query_appsink(GstPad *pad, GstPadProbeInfo *info, void *userdata) {
    GstQuery *query;

    (void) pad;
    (void) userdata;

    query = gst_pad_probe_info_get_query(info);
    if (query == NULL) {
        LOG_DEBUG("Couldn't get query from pad probe info.\n");
        return GST_PAD_PROBE_OK;
    }

    if (GST_QUERY_TYPE(query) != GST_QUERY_ALLOCATION) {
        return GST_PAD_PROBE_OK;
    }

    gst_query_add_allocation_meta(query, GST_VIDEO_META_API_TYPE, NULL);

    // Tell the decoder how many of its output buffers we hold at the same time, so it allocates enough
    // (V4L2 decoders allocate their DPB + this minimum, and default to 2). Otherwise decoding stalls
    // waiting for a free buffer. Held at once, at worst: the texture's frames (2), the appsink last-sample (1),
    // and in plane mode the frame on screen, the one waiting for its page flip and the next one queued (3).
    if (gst_query_get_n_allocation_pools(query) == 0) {
        gst_query_add_allocation_pool(query, NULL, 0, 6, 0);
    }

    return GST_PAD_PROBE_HANDLED;
}

static void on_element_added(GstBin *bin, GstElement *element, void *userdata) {
    GstElementFactory *factory;
    const char *factory_name;

    (void) userdata;
    (void) bin;

    factory = gst_element_get_factory(element);
    factory_name = gst_plugin_feature_get_name(factory);

    if (g_str_has_prefix(factory_name, "v4l2video") && g_str_has_suffix(factory_name, "dec")) {
        gst_util_set_object_arg(G_OBJECT(element), "capture-io-mode", "dmabuf");
        fprintf(stderr, "[gstreamer video player] found gstreamer V4L2 video decoder element with name \"%s\"\n", GST_OBJECT_NAME(element));
    }
}

static GstPadProbeReturn on_probe_pad(GstPad *pad, GstPadProbeInfo *info, void *userdata) {
    struct gstplayer *player;
    GstEvent *event;
    GstCaps *caps;
    gboolean ok;

    (void) pad;

    player = userdata;
    event = GST_PAD_PROBE_INFO_EVENT(info);

    /* LOG_ERROR(
        "CAPS PROBE: event=%s\n",
        GST_EVENT_TYPE_NAME(event)
    ); */

    if (GST_EVENT_TYPE(event) != GST_EVENT_CAPS) {
        return GST_PAD_PROBE_OK;
    }

    gst_event_parse_caps(event, &caps);
   /* LOG_ERROR(
    "CAPS PROBE: caps=%" GST_PTR_FORMAT "\n",
    caps
);  */
   if (caps == NULL) {
        LOG_ERROR("gstreamer: caps event without caps\n");
        return GST_PAD_PROBE_OK;
    }

    ok = gst_video_info_from_caps(&player->gst_info, caps);
    if (!ok) {
        LOG_ERROR("gstreamer: caps event with invalid video caps\n");
        return GST_PAD_PROBE_OK;
    }

    player->has_gst_info = true;

    /*LOG_DEBUG(
        "on_probe_pad, fps: %f, res: % 4d x % 4d, format: %s\n",
        (double) GST_VIDEO_INFO_FPS_N(&player->gst_info) / GST_VIDEO_INFO_FPS_D(&player->gst_info),
        GST_VIDEO_INFO_WIDTH(&player->gst_info),
        GST_VIDEO_INFO_HEIGHT(&player->gst_info),
        gst_video_format_to_string(player->gst_info.finfo->format)
    );*/
    /* LOG_ERROR(
    "CAPS PARSED: fps=%f width=%d height=%d format=%s\n",
    (double) GST_VIDEO_INFO_FPS_N(&player->gst_info) /
        GST_VIDEO_INFO_FPS_D(&player->gst_info),
    GST_VIDEO_INFO_WIDTH(&player->gst_info),
    GST_VIDEO_INFO_HEIGHT(&player->gst_info),
    gst_video_format_to_string(player->gst_info.finfo->format)
); */

    player->info.info.width = GST_VIDEO_INFO_WIDTH(&player->gst_info);
    player->info.info.height = GST_VIDEO_INFO_HEIGHT(&player->gst_info);
    player->info.info.fps = (double) GST_VIDEO_INFO_FPS_N(&player->gst_info) / GST_VIDEO_INFO_FPS_D(&player->gst_info);
    player->info.has_resolution = true;
    player->info.has_fps = true;
    maybe_send_info(player);

    return GST_PAD_PROBE_OK;
}

static void on_destroy_texture_frame(const struct texture_frame *texture_frame, void *userdata) {
    struct video_frame *frame;

    (void) texture_frame;

    ASSERT_NOT_NULL(texture_frame);
    ASSERT_NOT_NULL(userdata);

    frame = userdata;

    frame_destroy(frame);
}

static void on_appsink_eos(GstAppSink *appsink, void *userdata) {
    gboolean ok;
    struct gstplayer *player = userdata;

    ASSERT_NOT_NULL(appsink);
    ASSERT_NOT_NULL(userdata);

    GST_PLOG(player, "APPSINK", "🛑 on_appsink_eos() called on streaming thread (total samples received: %" PRIu64 "). Posting appsink-eos to bus...",
        player->sample_count);

    // this method is called from the streaming thread.
    // we shouldn't access the player directly here, it could change while we use it.
    // post a message to the gstreamer bus instead, will be handled by
    // @ref on_bus_message.
    ok = gst_element_post_message(
        GST_ELEMENT(appsink),
        gst_message_new_application(GST_OBJECT(appsink), gst_structure_new_empty("appsink-eos"))
    );
    if (ok == FALSE) {
        GST_PLOG_ERR(player, "APPSINK", "❌ Could not post appsink end-of-stream event to the message bus!");
    }
}

/**
 * Plane mode
 */

static void notify_plane_fallback(struct gstplayer *player) {
    if (!atomic_exchange(&player->plane_fallback_notified, true)) {
        GST_PLOG_ERR(player, "PLANE", "Video plane not usable, falling back to the texture.");
        // Non-NULL, so listeners can tell it from the initial call on notifier_listen (with NULL).
        notifier_notify(&player->plane_fallback_notifier, player);
    }
}

static void on_plane_layer_failed(void *userdata) {
    struct gstplayer *player = userdata;

    // Called with the window locked: only flag it and notify.
    atomic_store(&player->plane_failed, true);
    notify_plane_fallback(player);
}

/// Shows the sample on the video plane, if plane mode is on. Returns true if the sample was consumed.
static bool maybe_push_sample_to_plane(struct gstplayer *player, GstSample *sample) {
    struct window_video_frame frame;
    bool consumed = false;
    int ok;

    pthread_mutex_lock(&player->plane_lock);

    if (player->plane_layer != NULL && !atomic_load(&player->plane_failed)) {
        ok = plane_importer_import(player->plane_importer, sample, &frame);
        if (ok == 0) {
            window_video_layer_push_frame(player->plane_window, player->plane_layer, &frame);
            consumed = true;
        } else if (ok == EAGAIN) {
            // skip this frame
            consumed = true;
        } else {
            atomic_store(&player->plane_failed, true);
        }
    }

    pthread_mutex_unlock(&player->plane_lock);

    if (!consumed && atomic_load(&player->plane_failed)) {
        notify_plane_fallback(player);
    }

    return consumed;
}

int gstplayer_set_plane_mode(struct gstplayer *player, bool enabled) {
    struct window_video_layer *old_layer, *layer;
    struct plane_importer *old_importer, *importer;
    struct window *window;
    GstSample *last_sample;
    int drm_fd;

    ASSERT_NOT_NULL(player);

    layer = NULL;
    importer = NULL;
    window = flutterpi_get_main_window(player->flutterpi);
    drm_fd = flutterpi_get_drm_fd(player->flutterpi);

    if (enabled) {
        if (window == NULL || drm_fd < 0) {
            LOG_ERROR_UNPREFIXED("[GST-PLAYER #%" PRId64 "] [PLANE] Plane mode not available (no KMS display)\n", player->texture_id);
            return ENOTSUP;
        }

        importer = plane_importer_new(drm_fd);
        if (importer == NULL) {
            return ENOMEM;
        }

        layer = window_add_video_layer(window, on_plane_layer_failed, player);
        if (layer == NULL) {
            plane_importer_unref(importer);
            return ENOTSUP;
        }
    }

    pthread_mutex_lock(&player->plane_lock);
    old_layer = player->plane_layer;
    old_importer = player->plane_importer;
    player->plane_window = window;
    player->plane_layer = layer;
    player->plane_importer = importer;
    atomic_store(&player->plane_failed, false);
    atomic_store(&player->plane_fallback_notified, false);
    pthread_mutex_unlock(&player->plane_lock);

    // The streaming thread doesn't use the old layer anymore.
    if (old_layer != NULL) {
        window_remove_video_layer(window, old_layer);
    }
    if (old_importer != NULL) {
        plane_importer_unref(old_importer);
    }

    // Show the current frame right away, the video might be paused.
    if (enabled && player->sink != NULL) {
        last_sample = NULL;
        g_object_get(player->sink, "last-sample", &last_sample, NULL);
        if (last_sample != NULL) {
            maybe_push_sample_to_plane(player, last_sample);
            gst_sample_unref(last_sample);
        }
    }

    LOG_ERROR_UNPREFIXED("[GST-PLAYER #%" PRId64 "] [PLANE] Plane mode %s\n", player->texture_id, enabled ? "enabled" : "disabled");
    return 0;
}

void gstplayer_set_plane_geometry(struct gstplayer *player, bool visible, struct aa_rect rect, struct aa_rect crop) {
    ASSERT_NOT_NULL(player);

    pthread_mutex_lock(&player->plane_lock);
    if (player->plane_layer != NULL) {
        window_video_layer_set_geometry(player->plane_window, player->plane_layer, visible, rect, crop);
    }
    pthread_mutex_unlock(&player->plane_lock);
}

void gstplayer_animate_plane_geometry(
    struct gstplayer *player,
    struct aa_rect from_rect,
    struct aa_rect from_crop,
    struct aa_rect to_rect,
    struct aa_rect to_crop,
    uint64_t start_ns,
    uint64_t duration_ns,
    int curve,
    bool wait_new_frame
) {
    ASSERT_NOT_NULL(player);

    pthread_mutex_lock(&player->plane_lock);
    if (player->plane_layer != NULL) {
        window_video_layer_animate_geometry(
            player->plane_window,
            player->plane_layer,
            from_rect,
            from_crop,
            to_rect,
            to_crop,
            start_ns,
            duration_ns,
            (enum window_video_layer_curve) curve,
            wait_new_frame
        );
    }
    pthread_mutex_unlock(&player->plane_lock);
}

struct notifier *gstplayer_get_plane_fallback_notifier(struct gstplayer *player) {
    return &player->plane_fallback_notifier;
}

static GstFlowReturn on_appsink_new_preroll(GstAppSink *appsink, void *userdata) {
    struct video_frame *frame;
    struct gstplayer *player;
    GstSample *sample;

    ASSERT_NOT_NULL(appsink);
    ASSERT_NOT_NULL(userdata);

    player = userdata;

    GST_PLOG(player, "APPSINK", "🎬 on_appsink_new_preroll() called");

    sample = gst_app_sink_try_pull_preroll(appsink, 0);
    if (sample == NULL) {
        GST_PLOG_ERR(player, "APPSINK", "❌ try_pull_preroll returned NULL sample!");
        return GST_FLOW_ERROR;
    }
    if (atomic_load(&player->stopping)) {
        gst_sample_unref(sample);
        return GST_FLOW_OK;
    }

    if (maybe_push_sample_to_plane(player, sample)) {
        gst_sample_unref(sample);
        return GST_FLOW_OK;
    }

    /// TODO: Attempt to upload using gst_gl_upload here
    frame = frame_new(player->frame_interface, sample, player->has_gst_info ? &player->gst_info : NULL);

    gst_sample_unref(sample);

    if (frame != NULL) {
        texture_push_frame(
            player->texture,
            &(struct texture_frame){
                .gl = *frame_get_gl_frame(frame),
                .destroy = on_destroy_texture_frame,
                .userdata = frame,
            }
        );
        GST_PLOG(player, "APPSINK", "🎬 Preroll frame pushed to texture successfully!");
    } else {
        GST_PLOG_ERR(player, "APPSINK", "❌ Preroll frame_new returned NULL!");
    }

    return GST_FLOW_OK;
}

static GstFlowReturn on_appsink_new_sample(GstAppSink *appsink, void *userdata) {
    struct video_frame *frame;
    struct gstplayer *player;
    GstSample *sample;

    ASSERT_NOT_NULL(appsink);
    ASSERT_NOT_NULL(userdata);

    player = userdata;

    sample = gst_app_sink_try_pull_sample(appsink, 0);
    if (sample == NULL) {
        GST_PLOG_ERR(player, "APPSINK", "❌ on_appsink_new_sample: gst_app_sink_try_pull_sample returned NULL!");
        return GST_FLOW_ERROR;
    }
    if (atomic_load(&player->stopping)) {
        gst_sample_unref(sample);
        return GST_FLOW_OK;
    }

    player->sample_count++;

    if (maybe_push_sample_to_plane(player, sample)) {
        gst_sample_unref(sample);
        return GST_FLOW_OK;
    }

    frame = frame_new(player->frame_interface, sample, player->has_gst_info ? &player->gst_info : NULL);

    gst_sample_unref(sample);
    if (frame == NULL) {
        GST_PLOG_ERR(player, "APPSINK", "❌ Sample #%" PRIu64 ": frame_new returned NULL!", player->sample_count);
        return GST_FLOW_ERROR;
    }

    if (frame != NULL) {
        texture_push_frame(
            player->texture,
            &(struct texture_frame){
                .gl = *frame_get_gl_frame(frame),
                .destroy = on_destroy_texture_frame,
                .userdata = frame,
            }
        );
    }
    return GST_FLOW_OK;
}

static void on_appsink_cbs_destroy(void *userdata) {
    struct gstplayer *player;

    LOG_DEBUG("on_appsink_cbs_destroy()\n");
    ASSERT_NOT_NULL(userdata);

    player = userdata;

    (void) player;
}

void on_source_setup(GstElement *bin, GstElement *source, gpointer userdata) {
    (void) bin;

    if (g_object_class_find_property(G_OBJECT_GET_CLASS(source), "extra-headers") != NULL) {
        g_object_set(source, "extra-headers", (GstStructure *) userdata, NULL);
    } else {
        LOG_ERROR("Failed to set custom HTTP headers because gstreamer source element has no 'extra-headers' property.\n");
    }
}

/* AGGIUNTO PER TEST */
static void on_deep_element_added(GstBin *bin, GstBin *sub_bin, GstElement *element, gpointer user_data) {
    (void) bin;
    (void) sub_bin;
    (void) user_data;
    GstElementFactory *factory = gst_element_get_factory(element);
    if (!factory) return;
    const gchar *factory_name = gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory));
    if (factory_name && strcmp(factory_name, "rtpbin") == 0) {
        LOG_ERROR("Configuring rtpbin for synchronized NTP playback\n");
        if (g_object_class_find_property(G_OBJECT_GET_CLASS(element), "ntp-sync")) {
            LOG_ERROR("NTP sync setting\n");
            gst_util_set_object_arg(G_OBJECT(element), "ntp-sync", "true");

        }
        if (g_object_class_find_property(G_OBJECT_GET_CLASS(element), "ntp-time-source")) {
            LOG_ERROR("NTP time source setting\n");
            gst_util_set_object_arg(G_OBJECT(element), "ntp-time-source", "clock-time");

        }
        if (g_object_class_find_property(G_OBJECT_GET_CLASS(element), "buffer-mode")) {
            LOG_ERROR("NTP buffer mode\n");
            gst_util_set_object_arg(G_OBJECT(element), "buffer-mode", "synced");
        }
    }
}


static int init(struct gstplayer *player, bool force_sw_decoders) {
    GstStateChangeReturn state_change_return;
    sd_event_source *busfd_event_source;
    GstElement *pipeline, *sink, *src;
    GstBus *bus;
    GstPad *pad;
    GPollFD fd;
    GError *error = NULL;
    int ok;

    static const char *default_pipeline_descr = "uridecodebin name=\"src\" ! video/x-raw ! appsink sync=true name=\"sink\"";

    const char *pipeline_descr;
    if (player->pipeline_description != NULL) {
        pipeline_descr = player->pipeline_description;
    } else {
        pipeline_descr = default_pipeline_descr;
    }

    GST_PLOG(player, "INIT", "Initializing pipeline: descr=\"%s\", uri=\"%s\", force_sw=%d",
        pipeline_descr, player->video_uri ? player->video_uri : "(none)", force_sw_decoders);

    pipeline = gst_parse_launch(pipeline_descr, &error);
    if (pipeline == NULL) {
        GST_PLOG_ERR(player, "INIT", "Failed to parse GStreamer pipeline: %s (pipeline: `%s`)", error->message, pipeline_descr);
        return error->code;
    }
    GST_PLOG(player, "INIT", "Pipeline created: %p", (void *)pipeline);

    //AGGIUNTO PER TEST
    g_signal_connect(pipeline, "deep-element-added", G_CALLBACK(on_deep_element_added), player);

    if (!GST_IS_PIPELINE(pipeline)) {
        GST_PLOG_ERR(player, "INIT", "Parsed pipeline description is not a GstPipeline (pipeline: `%s`)", pipeline_descr);
        ok = EINVAL;
        goto fail_unref_pipeline;
    }

    // Must happen before the first PAUSED -> PLAYING transition, that's when the pipeline selects its clock.
    if (player->sync_clock != NULL) {
        gst_pipeline_use_clock(GST_PIPELINE(pipeline), player->sync_clock);
        GST_PLOG(player, "SYNC", "Pipeline will use clock %s (synced=%d)", GST_OBJECT_NAME(player->sync_clock),
            gst_clock_is_synced(player->sync_clock));
    }
    if (GST_CLOCK_TIME_IS_VALID(player->sync_latency)) {
        gst_pipeline_set_latency(GST_PIPELINE(pipeline), player->sync_latency);
        GST_PLOG(player, "SYNC", "Pipeline fixed latency: %" GST_TIME_FORMAT, GST_TIME_ARGS(player->sync_latency));
    }

    sink = gst_bin_get_by_name(GST_BIN(pipeline), "sink");
    if (sink == NULL) {
        GST_PLOG_ERR(player, "INIT", "Couldn't find appsink 'sink' in pipeline bin!");
        ok = EINVAL;
        goto fail_unref_pipeline;
    }
    GST_PLOG(player, "INIT", "Found appsink element: %p", (void *)sink);

    pad = gst_element_get_static_pad(sink, "sink");
    if (pad == NULL) {
        GST_PLOG_ERR(player, "INIT", "Couldn't get static pad 'sink' from video sink!");
        ok = EINVAL;
        goto fail_unref_sink;
    }

    gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_QUERY_DOWNSTREAM, on_query_appsink, player, NULL);

    src = gst_bin_get_by_name(GST_BIN(pipeline), "src");

    if (player->video_uri != NULL) {
        if (src != NULL) {
            g_object_set(G_OBJECT(src), "uri", player->video_uri, NULL);
        } else {
            GST_PLOG_ERR(player, "INIT", "Couldn't find 'src' element to configure Video URI!");
        }
    }

    if (force_sw_decoders) {
        if (src != NULL) {
            g_object_set(G_OBJECT(src), "force-sw-decoders", force_sw_decoders, NULL);
        } else {
            GST_PLOG_ERR(player, "INIT", "Couldn't find 'src' element to force sw decoding!");
        }
    }

    if (player->headers != NULL) {
        if (src != NULL) {
            g_signal_connect(G_OBJECT(src), "source-setup", G_CALLBACK(on_source_setup), player->headers);
        } else {
            GST_PLOG_ERR(player, "INIT", "Couldn't find 'src' element to configure additional HTTP headers!");
        }
    }

    gst_base_sink_set_max_lateness(GST_BASE_SINK(sink), 20 * GST_MSECOND);
    gst_base_sink_set_qos_enabled(GST_BASE_SINK(sink), FALSE);
    gst_base_sink_set_sync(GST_BASE_SINK(sink), TRUE);
    gst_app_sink_set_max_buffers(GST_APP_SINK(sink), 2);
    gst_app_sink_set_emit_signals(GST_APP_SINK(sink), TRUE);
    gst_app_sink_set_drop(GST_APP_SINK(sink), FALSE);

    gst_app_sink_set_callbacks(
        GST_APP_SINK(sink),
        &(GstAppSinkCallbacks
        ){ .eos = on_appsink_eos, .new_preroll = on_appsink_new_preroll, .new_sample = on_appsink_new_sample, ._gst_reserved = { 0 } },
        player,
        on_appsink_cbs_destroy
    );
    GST_PLOG(player, "INIT", "Appsink callbacks registered (eos, preroll, sample)");
    gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM, on_probe_pad, player, NULL);

    if (src != NULL) {
        g_signal_connect(src, "element-added", G_CALLBACK(on_element_added), player);
    } else {
        LOG_DEBUG("Couldn't find \"src\" element to setup v4l2 'capture-io-mode' to 'dmabuf'.\n");
    }

    if (src != NULL) {
        gst_object_unref(src);
        src = NULL;
    }

    // Timeline pipeline: an appsrc named "timeline" (byte-stream caps of its codec) fed clip by clip.
    GstElement *timeline_src = gst_bin_get_by_name(GST_BIN(pipeline), "timeline");
    if (timeline_src != NULL) {
        GstCaps *timeline_caps = NULL;
        const char *parser = NULL;

        if (GST_IS_APP_SRC(timeline_src)) {
            g_object_get(timeline_src, "caps", &timeline_caps, NULL);
        }
        if (timeline_caps != NULL && gst_caps_get_size(timeline_caps) > 0) {
            const char *media_type = gst_structure_get_name(gst_caps_get_structure(timeline_caps, 0));
            parser = strcmp(media_type, "video/x-h265") == 0 ? "h265parse" :
                     strcmp(media_type, "video/x-h264") == 0 ? "h264parse" :
                                                               NULL;
        }
        if (parser != NULL) {
            player->timeline = timeline_feeder_new(timeline_src, parser, player->texture_id);
            GST_PLOG(player, "INIT", "Timeline pipeline (%s)", parser);
        } else {
            GST_PLOG_ERR(player, "INIT", "The \"timeline\" element must be an appsrc with H.264 or H.265 caps");
        }
        if (timeline_caps != NULL) {
            gst_caps_unref(timeline_caps);
        }
        gst_object_unref(timeline_src);
        if (player->timeline == NULL) {
            ok = EINVAL;
            gst_object_unref(pad);
            goto fail_unref_sink;
        }
    }

    bus = gst_pipeline_get_bus(GST_PIPELINE(pipeline));
    gst_bus_set_sync_handler(bus, on_bus_sync_message, NULL, NULL);

    gst_bus_get_pollfd(bus, &fd);

    flutterpi_sd_event_add_io(&busfd_event_source, fd.fd, EPOLLIN, on_bus_fd_ready, player);

    GST_PLOG(player, "INIT", "Setting initial pipeline state to PAUSED...");
    state_change_return = gst_element_set_state(GST_ELEMENT(pipeline), GST_STATE_PAUSED);
    GST_PLOG(player, "INIT", "gst_element_set_state(PAUSED) returned %s (%d)",
        gst_state_change_return_name(state_change_return), state_change_return);

    if (state_change_return == GST_STATE_CHANGE_NO_PREROLL) {
        GST_PLOG(player, "INIT", "Pipeline is LIVE stream (NO_PREROLL)");
        player->is_live = true;
        player->playpause_state = kPlaying;
    } else {
        GST_PLOG(player, "INIT", "Pipeline is non-live (VoD)");
        player->is_live = false;
    }

    if (player->is_live) {
        GST_PLOG(player, "INIT", "Live pipeline -> auto-transitioning to PLAYING...");
        gst_element_set_state(GST_ELEMENT(pipeline), GST_STATE_PLAYING);
    }

    player->sink = sink;
    player->pipeline = pipeline;
    player->bus = bus;
    player->busfd_events = busfd_event_source;

    gst_object_unref(pad);
    return 0;

fail_unref_sink:
    gst_object_unref(sink);

fail_unref_pipeline:
    gst_object_unref(pipeline);

    return ok;
}

static void maybe_deinit(struct gstplayer *player) {
    GST_PLOG(player, "LIFECYCLE", "maybe_deinit: freeing pipeline and resources...");
    if (player->busfd_events != NULL) {
        sd_event_source_unrefp(&player->busfd_events);
    }
    if (player->sink != NULL) {
        gst_object_unref(GST_OBJECT(player->sink));
        player->sink = NULL;
    }
    if (player->bus != NULL) {
        gst_object_unref(GST_OBJECT(player->bus));
        player->bus = NULL;
    }
    if (player->timeline != NULL) {
        // Stopping the pipeline unblocks a push the feeder is waiting in.
        timeline_feeder_stop(player->timeline);
    }
    if (player->pipeline != NULL) {
        GST_PLOG(player, "LIFECYCLE", "Setting pipeline to READY and NULL...");
        gst_element_set_state(GST_ELEMENT(player->pipeline), GST_STATE_READY);
        gst_element_set_state(GST_ELEMENT(player->pipeline), GST_STATE_NULL);
        gst_object_unref(GST_OBJECT(player->pipeline));
        player->pipeline = NULL;
        GST_PLOG(player, "LIFECYCLE", "Pipeline unref completed.");
    }
    if (player->timeline != NULL) {
        timeline_feeder_destroy(player->timeline);
        player->timeline = NULL;
    }
}

DEFINE_LOCK_OPS(gstplayer, lock)

static struct gstplayer *gstplayer_new(struct flutterpi *flutterpi, const char *uri, const char *pipeline_descr, void *userdata) {
    struct frame_interface *frame_interface;
    struct gstplayer *player;
    struct texture *texture;
    GstStructure *gst_headers;
    int64_t texture_id;
    char *uri_owned, *pipeline_descr_owned;
    int ok;

    ASSERT_NOT_NULL(flutterpi);
    assert((uri != NULL) != (pipeline_descr != NULL));

    player = malloc(sizeof *player);
    if (player == NULL)
        return NULL;

    texture = flutterpi_create_texture(flutterpi);
    if (texture == NULL)
        goto fail_free_player;

    int display_width, display_height;
    flutterpi_get_display_size(flutterpi, &display_width, &display_height);
    frame_interface = frame_interface_new(flutterpi_get_gl_renderer(flutterpi), display_width, display_height);
    if (frame_interface == NULL)
        goto fail_destroy_texture;

    texture_id = texture_get_id(texture);

    if (uri != NULL) {
        uri_owned = strdup(uri);
        if (uri_owned == NULL)
            goto fail_destroy_frame_interface;
    } else {
        uri_owned = NULL;
    }

    if (pipeline_descr != NULL) {
        pipeline_descr_owned = strdup(pipeline_descr);
        if (pipeline_descr_owned == NULL)
            goto fail_destroy_frame_interface;
    } else {
        pipeline_descr_owned = NULL;
    }

    gst_headers = gst_structure_new_empty("http-headers");

    ok = pthread_mutex_init(&player->lock, NULL);
    if (ok != 0)
        goto fail_free_gst_headers;

    ok = value_notifier_init(&player->video_info_notifier, NULL, free /* free(NULL) is a no-op, I checked */);
    if (ok != 0)
        goto fail_destroy_mutex;

    ok = value_notifier_init(&player->buffering_state_notifier, NULL, free);
    if (ok != 0)
        goto fail_deinit_video_info_notifier;

    ok = change_notifier_init(&player->error_notifier);
    if (ok != 0)
        goto fail_deinit_buffering_state_notifier;

    ok = change_notifier_init(&player->eos_notifier);
    if (ok != 0)
        goto fail_deinit_error_notifier;

    ok = change_notifier_init(&player->plane_fallback_notifier);
    if (ok != 0)
        goto fail_deinit_eos_notifier;

    pthread_mutex_init(&player->plane_lock, NULL);
    player->plane_window = NULL;
    player->plane_layer = NULL;
    player->plane_importer = NULL;
    atomic_init(&player->plane_failed, false);
    atomic_init(&player->plane_fallback_notified, false);

    player->flutterpi = flutterpi;
    player->userdata = userdata;
    player->video_uri = uri_owned;
    player->pipeline_description = pipeline_descr_owned;
    player->headers = gst_headers;
    player->playback_rate_forward = 1.0;
    player->playback_rate_backward = 1.0;
    player->looping = false;
    player->is_eos = false;
    player->playpause_state = kPaused;
    player->direction = kForward;
    player->current_playback_rate = 1.0;
    player->fallback_position_ms = 0;
    player->has_desired_position = false;
    player->desired_position_ms = 0;
    player->has_sent_info = false;
    player->info.has_resolution = false;
    player->info.has_fps = false;
    player->info.has_duration = false;
    player->info.has_seeking_info = false;
    player->has_gst_info = false;
    memset(&player->gst_info, 0, sizeof(player->gst_info));
    player->texture = texture;
    player->texture_id = texture_id;
    player->frame_interface = frame_interface;
    player->pipeline = NULL;
    player->sink = NULL;
    player->bus = NULL;
    player->busfd_events = NULL;
    player->is_live = false;
    player->sample_count = 0;
    player->async_position_query_count = 0;
    player->sync_clock = NULL;
    player->sync_latency = GST_CLOCK_TIME_NONE;
    player->timeline = NULL;
    player->sync_mode = false;
    player->sync_base_time = GST_CLOCK_TIME_NONE;
    atomic_init(&player->stopping, false);
    player->has_desired_base_time = false;
    player->desired_base_time = GST_CLOCK_TIME_NONE;
    return player;

fail_deinit_eos_notifier:
    notifier_deinit(&player->eos_notifier);

fail_deinit_error_notifier:
    notifier_deinit(&player->error_notifier);

fail_deinit_buffering_state_notifier:
    notifier_deinit(&player->buffering_state_notifier);

fail_deinit_video_info_notifier:
    notifier_deinit(&player->video_info_notifier);

fail_destroy_mutex:
    pthread_mutex_destroy(&player->lock);

fail_free_gst_headers:
    gst_structure_free(gst_headers);
    free(uri_owned);

fail_destroy_frame_interface:
    frame_interface_unref(frame_interface);

fail_destroy_texture:
    texture_destroy(texture);

fail_free_player:
    free(player);

    return NULL;
}

struct gstplayer *gstplayer_new_from_asset(struct flutterpi *flutterpi, const char *asset_path, const char *package_name, void *userdata) {
    struct gstplayer *player;
    char *uri;
    int ok;

    (void) package_name;

    ok = asprintf(&uri, "file://%s/%s", flutterpi_get_asset_bundle_path(flutterpi), asset_path);
    if (ok < 0) {
        return NULL;
    }

    player = gstplayer_new(flutterpi, uri, NULL, userdata);

    free(uri);

    return player;
}

struct gstplayer *gstplayer_new_from_network(struct flutterpi *flutterpi, const char *uri, enum format_hint format_hint, void *userdata) {
    (void) format_hint;
    return gstplayer_new(flutterpi, uri, NULL, userdata);
}

struct gstplayer *gstplayer_new_from_file(struct flutterpi *flutterpi, const char *uri, void *userdata) {
    return gstplayer_new(flutterpi, uri, NULL, userdata);
}

struct gstplayer *gstplayer_new_from_content_uri(struct flutterpi *flutterpi, const char *uri, void *userdata) {
    return gstplayer_new(flutterpi, uri, NULL, userdata);
}

struct gstplayer *gstplayer_new_from_pipeline(struct flutterpi *flutterpi, const char *pipeline, void *userdata) {
    return gstplayer_new(flutterpi, NULL, pipeline, userdata);
}

void gstplayer_destroy(struct gstplayer *player) {
    GST_PLOG(player, "DESTROY", "gstplayer_destroy(%p) called", (void *)player);
    notifier_deinit(&player->video_info_notifier);
    notifier_deinit(&player->buffering_state_notifier);
    notifier_deinit(&player->error_notifier);
    notifier_deinit(&player->eos_notifier);

    // Give every buffer back to the decoder before stopping it: the Raspberry Pi firmware H.264 decoder
    // (bcm2835-codec) waits for its outstanding buffers when it stops, times out and then hangs until a
    // reboot ("Timeout waiting for buffers to be returned"). They're held by the video on screen (plane),
    // by the texture (frames shown before plane mode) and by the appsink's last sample.
    atomic_store(&player->stopping, true);
    gstplayer_set_plane_mode(player, false);
    if (player->sink != NULL) {
        g_object_set(G_OBJECT(player->sink), "enable-last-sample", FALSE, NULL);
    }
    // A sample callback may still be running with the texture: let it finish.
    usleep(30 * 1000);
    texture_destroy(player->texture);
    player->texture = NULL;
    // The plane's frames are released after the next flip.
    usleep(100 * 1000);

    maybe_deinit(player);
    // The pipeline is stopped, no more samples can arrive.
    gstplayer_set_plane_mode(player, false);
    notifier_deinit(&player->plane_fallback_notifier);
    pthread_mutex_destroy(&player->plane_lock);
    if (player->sync_clock != NULL) {
        gst_object_unref(player->sync_clock);
        player->sync_clock = NULL;
    }
    pthread_mutex_destroy(&player->lock);
    if (player->headers != NULL) {
        gst_structure_free(player->headers);
    }
    if (player->video_uri != NULL) {
        free(player->video_uri);
    }
    if (player->pipeline_description != NULL) {
        free(player->pipeline_description);
    }
    frame_interface_unref(player->frame_interface);
    free(player);
}

int64_t gstplayer_get_texture_id(struct gstplayer *player) {
    return player->texture_id;
}

void gstplayer_put_http_header(struct gstplayer *player, const char *key, const char *value) {
    GValue gvalue = G_VALUE_INIT;
    g_value_set_string(&gvalue, value);
    gst_structure_take_value(player->headers, key, &gvalue);
}

void gstplayer_set_userdata_locked(struct gstplayer *player, void *userdata) {
    player->userdata = userdata;
}

void *gstplayer_get_userdata_locked(struct gstplayer *player) {
    return player->userdata;
}

int gstplayer_initialize(struct gstplayer *player) {
    return init(player, false);
}

int gstplayer_play(struct gstplayer *player) {
    GST_PLOG(player, "API", "gstplayer_play() called (is_live=%d, curr_state=%s)",
        player->is_live, PLAYPAUSE_STATE_AS_STRING(player->playpause_state));

    if (player->sync_mode && player->pipeline != NULL) {
        GstState current = GST_STATE_VOID_PENDING, pending = GST_STATE_VOID_PENDING;

        gst_element_get_state(player->pipeline, &current, &pending, 0);
        bool is_playing = pending == GST_STATE_PLAYING || (current == GST_STATE_PLAYING && pending == GST_STATE_VOID_PENDING);
        if (player->playpause_state == kPlaying && is_playing) {
            // Already playing on the shared timeline (e.g. video_player calling play() again): keep the shared base time.
            GST_PLOG(player, "SYNC", "play() while playing in sync mode: keeping shared base time");
            return 0;
        }

        // Resuming with a plain play(): leave sync mode. Let the pipeline manage base_time again and restart
        // running-time from the current position, otherwise the old base time would make every frame late.
        int64_t position = gstplayer_get_position(player);
        GST_PLOG_WARN(player, "SYNC", "play() in sync mode while not playing: leaving sync mode (resume at %" PRId64 " ms, unsynced)",
            position);
        player->sync_mode = false;
        player->has_desired_base_time = false;
        gst_element_set_start_time(player->pipeline, 0);
        player->has_desired_position = true;
        player->desired_position_ms = position >= 0 ? position : 0;
        player->do_fast_seeking = false;
    }

    player->is_eos = false;
    player->playpause_state = kPlaying;
    player->direction = kForward;
    return apply_playback_state(player);
}

int gstplayer_pause(struct gstplayer *player) {
    GST_PLOG(player, "API", "gstplayer_pause() called (is_live=%d, curr_state=%s)",
        player->is_live, PLAYPAUSE_STATE_AS_STRING(player->playpause_state));
    player->has_desired_base_time = false;
    player->playpause_state = kPaused;
    player->direction = kForward;
    return apply_playback_state(player);
}

int gstplayer_set_looping(struct gstplayer *player, bool looping) {
    GST_PLOG(player, "API", "gstplayer_set_looping(%s) called (was %s)",
        looping ? "true" : "false", player->looping ? "true" : "false");
    player->looping = looping;
    return 0;
}

int gstplayer_set_volume(struct gstplayer *player, double volume) {
    (void) player;
    (void) volume;
    GST_PLOG(player, "API", "gstplayer_set_volume(%f)", volume);
    /// TODO: Implement
    return 0;
}

int64_t gstplayer_get_position(struct gstplayer *player) {
    if (player->is_eos && player->info.has_duration && player->info.info.duration_ms > 0) {
        return player->info.info.duration_ms;
    }

    GstState current, pending;
    gboolean ok;
    int64_t position;

    GstStateChangeReturn statechange = gst_element_get_state(GST_ELEMENT(player->pipeline), &current, &pending, 0);
    if (statechange == GST_STATE_CHANGE_FAILURE) {
        GST_PLOG_ERR(player, "POS", "❌ gst_element_get_state failed on pipeline in get_position!");
        return -1;
    }

    if (statechange == GST_STATE_CHANGE_ASYNC) {
        player->async_position_query_count++;
        if (player->async_position_query_count % 10 == 0) {
            GST_PLOG_WARN(player, "POS", "⚠️ Pipeline stuck in ASYNC state for %d queries! Returning fallback_pos=%" PRId64 " ms",
                player->async_position_query_count, player->fallback_position_ms);
        }
        return player->fallback_position_ms;
    }

    player->async_position_query_count = 0;

    DEBUG_TRACE_BEGIN(player, "gstplayer_get_position");
    DEBUG_TRACE_BEGIN(player, "gst_element_query_position");
    ok = gst_element_query_position(player->pipeline, GST_FORMAT_TIME, &position);
    DEBUG_TRACE_END(player, "gst_element_query_position");

    if (ok == FALSE) {
        GST_PLOG_ERR(player, "POS", "❌ gst_element_query_position FAILED! (pipe state: current=%s, pending=%s)",
            gst_element_state_get_name(current), gst_element_state_get_name(pending));
        return 0;
    }

    DEBUG_TRACE_END(player, "gstplayer_get_position");
    return GST_TIME_AS_MSECONDS(position);
}

int gstplayer_seek_to(struct gstplayer *player, int64_t position, bool nearest_keyframe) {
    GST_PLOG(player, "API", "gstplayer_seek_to(%" PRId64 " ms, nearest_keyframe=%d) called",
        position, nearest_keyframe);
    if (player->sync_mode) {
        GST_PLOG_WARN(player, "SYNC", "seekTo in sync mode: running-time restarts at 0 but the shared base time is kept, "
            "playback will be out of sync. Use playAt with a position to seek synchronously.");
    }
    player->is_eos = false;
    player->has_desired_position = true;
    player->desired_position_ms = position;
    player->do_fast_seeking = nearest_keyframe;
    return apply_playback_state(player);
}

int gstplayer_set_playback_speed(struct gstplayer *player, double playback_speed) {
    GST_PLOG(player, "API", "gstplayer_set_playback_speed(%.4f) called (curr=%.4f, looping=%d)",
        playback_speed, player->current_playback_rate, player->looping);
    ASSERT_MSG(playback_speed > 0, "playback speed must be > 0.");
    player->playback_rate_forward = playback_speed;
    return apply_playback_state(player);
}

int gstplayer_step_forward(struct gstplayer *player) {
    gboolean gst_ok;
    int ok;

    ASSERT_NOT_NULL(player);

    player->playpause_state = kStepping;
    player->direction = kForward;
    ok = apply_playback_state(player);
    if (ok != 0) {
        return ok;
    }

    gst_ok = gst_element_send_event(player->pipeline, gst_event_new_step(GST_FORMAT_BUFFERS, 1, 1, TRUE, FALSE));
    if (gst_ok == FALSE) {
        LOG_ERROR("Could not send frame-step event to pipeline. (gst_element_send_event)\n");
        return EIO;
    }
    return 0;
}

int gstplayer_step_backward(struct gstplayer *player) {
    gboolean gst_ok;
    int ok;

    ASSERT_NOT_NULL(player);

    player->playpause_state = kStepping;
    player->direction = kBackward;
    ok = apply_playback_state(player);
    if (ok != 0) {
        return ok;
    }

    gst_ok = gst_element_send_event(player->pipeline, gst_event_new_step(GST_FORMAT_BUFFERS, 1, 1, TRUE, FALSE));
    if (gst_ok == FALSE) {
        LOG_ERROR("Could not send frame-step event to pipeline. (gst_element_send_event)\n");
        return EIO;
    }

    return 0;
}

void gstplayer_set_sync_clock(struct gstplayer *player, GstClock *clock, int64_t latency_ns) {
    GstClockTime latency;

    ASSERT_NOT_NULL(player);

    latency = latency_ns >= 0 ? (GstClockTime) latency_ns : GST_CLOCK_TIME_NONE;

    GST_PLOG(player, "API", "gstplayer_set_sync_clock(clock=%s, latency=%" GST_TIME_FORMAT ") called (sync_mode=%d)",
        clock != NULL ? GST_OBJECT_NAME(clock) : "auto", GST_TIME_ARGS(latency), player->sync_mode);

    if (clock != player->sync_clock) {
        if (clock != NULL) {
            gst_object_ref(clock);
        }
        if (player->sync_clock != NULL) {
            gst_object_unref(player->sync_clock);
        }
        player->sync_clock = clock;

        if (player->pipeline != NULL) {
            if (clock != NULL) {
                gst_pipeline_use_clock(GST_PIPELINE(player->pipeline), clock);
            } else {
                gst_pipeline_auto_clock(GST_PIPELINE(player->pipeline));
            }

            // The pipeline only (re)selects its clock on PAUSED -> PLAYING. We don't force a state change here:
            // the old clock keeps running locally (a dead master doesn't stop playback), and the base time of
            // the new clock domain has to be chosen by the application anyway (playAt).
            if (player->playpause_state == kPlaying) {
                GST_PLOG_WARN(player, "SYNC", "Clock changed while playing: new clock takes effect at the next playAt/pause+play");
            }
        }
    }

    if (latency != player->sync_latency) {
        player->sync_latency = latency;
        if (player->pipeline != NULL) {
            // GST_CLOCK_TIME_NONE restores the automatically computed latency.
            gst_pipeline_set_latency(GST_PIPELINE(player->pipeline), latency);
        }
    }
}

int gstplayer_play_at(struct gstplayer *player, int64_t base_time_ns, int64_t position_ms) {
    ASSERT_NOT_NULL(player);

    GST_PLOG(player, "API", "gstplayer_play_at(base_time=%" GST_TIME_FORMAT ", position=%" PRId64 " ms) called (is_live=%d, sync_mode=%d)",
        GST_TIME_ARGS((GstClockTime) base_time_ns), position_ms, player->is_live, player->sync_mode);

    if (base_time_ns < 0) {
        return EINVAL;
    }

    if (player->pipeline == NULL) {
        GST_PLOG_ERR(player, "SYNC", "gstplayer_play_at called on an uninitialized player");
        return EINVAL;
    }

    if (player->sync_clock != NULL && !gst_clock_is_synced(player->sync_clock)) {
        GST_PLOG_WARN(player, "SYNC", "Clock %s is not synced yet, start time may be inaccurate", GST_OBJECT_NAME(player->sync_clock));
    }

    if (position_ms >= 0) {
        player->has_desired_position = true;
        player->desired_position_ms = position_ms;
        player->do_fast_seeking = false;
    }

    player->is_eos = false;
    player->playpause_state = kPlaying;
    player->direction = kForward;
    player->has_desired_base_time = true;
    player->desired_base_time = (GstClockTime) base_time_ns;

    int ok = apply_playback_state(player);
    if (ok != 0) {
        // don't let a later, unrelated apply_playback_state pick up a stale base time.
        player->has_desired_base_time = false;
    }
    return ok;
}

int gstplayer_timeline_add_clip(struct gstplayer *player, const char *path, int64_t in_ns, int64_t duration_ns, bool exact) {
    ASSERT_NOT_NULL(player);

    if (player->timeline == NULL) {
        GST_PLOG_ERR(player, "TIMELINE", "gstplayer_timeline_add_clip called on a player without a timeline");
        return ENOTSUP;
    }
    return timeline_feeder_add_clip(player->timeline, path, in_ns, duration_ns, exact);
}

int gstplayer_timeline_add_gap(struct gstplayer *player, int64_t duration_ns) {
    ASSERT_NOT_NULL(player);

    if (player->timeline == NULL) {
        GST_PLOG_ERR(player, "TIMELINE", "gstplayer_timeline_add_gap called on a player without a timeline");
        return ENOTSUP;
    }
    return timeline_feeder_add_gap(player->timeline, duration_ns);
}

struct notifier *gstplayer_get_video_info_notifier(struct gstplayer *player) {
    return &player->video_info_notifier;
}

struct notifier *gstplayer_get_buffering_state_notifier(struct gstplayer *player) {
    return &player->buffering_state_notifier;
}

struct notifier *gstplayer_get_error_notifier(struct gstplayer *player) {
    return &player->error_notifier;
}

struct notifier *gstplayer_get_eos_notifier(struct gstplayer *player) {
    return &player->eos_notifier;
}
