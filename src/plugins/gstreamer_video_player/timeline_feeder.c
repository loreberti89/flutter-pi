#define _GNU_SOURCE

#include "timeline_feeder.h"

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>

#define TIMELINE_LOG(feeder, fmt, ...) fprintf(stderr, "[TIMELINE #%" PRId64 "] " fmt "\n", (feeder)->player_id, ##__VA_ARGS__)

/// Frames after a clip's end to look at before closing it: B-frames shown before the end can come after a reference
/// frame past the end (in decode order). Only the references they need are passed on.
#define LOOKAHEAD_FRAMES 8

/// How long a pull from a clip reader waits before checking again whether the feeder is stopping.
#define PULL_TIMEOUT (200 * GST_MSECOND)

/// Timestamp of timeline time 0 in the pushed stream. Frames decoded only as references can come a little before
/// their clip's start (before 0 for the first clip): the offset keeps every timestamp positive.
#define TIMELINE_ORIGIN (3600 * GST_SECOND)

/// Limit for the reader's state changes (opening the file, seeking to the in-point).
#define READER_STATE_TIMEOUT (10 * GST_SECOND)

/// A clip, or a gap (path NULL): time on the timeline without video of this feeder (e.g. a video of another codec
/// is shown meanwhile); the last frame stays in the pipeline.
struct clip {
    char *path;
    int64_t in_ns;
    int64_t duration_ns;
    /// Start exactly at the in-point instead of the keyframe before it (see timeline_feeder_add_clip).
    bool exact;
};

/// A clip's demux pipeline: file -> demuxer -> parser (byte-stream, access units) -> appsink.
struct reader {
    struct clip *clip;
    GstElement *pipeline;
    GstAppSink *sink;
};

struct timeline_feeder {
    int64_t player_id;
    GstAppSrc *appsrc;
    char *parser_factory;
    char *media_type;

    GMutex lock;
    GCond cond;
    /// Clips not started yet (struct clip *). Under lock.
    GQueue clips;
    /// Under lock.
    bool stopping;

    /// The only segment of the stream: timeline time 0 is TIMELINE_ORIGIN, the position is the timeline time.
    GstSegment segment;

    GThread *thread;
};

static void clip_free(struct clip *clip) {
    if (clip == NULL) {
        return;
    }
    g_free(clip->path);
    g_free(clip);
}

static bool is_stopping(struct timeline_feeder *feeder) {
    bool stopping;

    g_mutex_lock(&feeder->lock);
    stopping = feeder->stopping;
    g_mutex_unlock(&feeder->lock);
    return stopping;
}

static void reader_close(struct reader *reader) {
    if (reader == NULL) {
        return;
    }
    gst_element_set_state(reader->pipeline, GST_STATE_NULL);
    gst_object_unref(reader->sink);
    gst_object_unref(reader->pipeline);
    g_free(reader);
}

/// Opens the clip's file and positions it on the keyframe at or before the in-point.
static struct reader *reader_open(struct timeline_feeder *feeder, struct clip *clip) {
    GstStateChangeReturn ret;
    GstElement *pipeline, *file, *sink;
    GError *error = NULL;
    char *description;

    description = g_strdup_printf(
        "filesrc name=file ! qtdemux ! %s config-interval=-1 ! %s,stream-format=byte-stream,alignment=au "
        "! appsink name=out sync=false max-buffers=64",
        feeder->parser_factory,
        feeder->media_type
    );
    pipeline = gst_parse_launch(description, &error);
    g_free(description);
    if (pipeline == NULL) {
        TIMELINE_LOG(feeder, "can't create the reader of %s: %s", clip->path, error ? error->message : "?");
        g_clear_error(&error);
        return NULL;
    }
    g_clear_error(&error);

    file = gst_bin_get_by_name(GST_BIN(pipeline), "file");
    sink = gst_bin_get_by_name(GST_BIN(pipeline), "out");
    g_object_set(file, "location", clip->path, NULL);
    gst_object_unref(file);

    ret = gst_element_set_state(pipeline, GST_STATE_PAUSED);
    if (ret != GST_STATE_CHANGE_FAILURE) {
        ret = gst_element_get_state(pipeline, NULL, NULL, READER_STATE_TIMEOUT);
    }
    if (ret == GST_STATE_CHANGE_FAILURE || ret == GST_STATE_CHANGE_ASYNC) {
        TIMELINE_LOG(feeder, "can't open %s", clip->path);
        goto fail;
    }

    if (clip->in_ns > 0) {
        if (!gst_element_seek_simple(
                pipeline,
                GST_FORMAT_TIME,
                GST_SEEK_FLAG_FLUSH | GST_SEEK_FLAG_KEY_UNIT | GST_SEEK_FLAG_SNAP_BEFORE,
                clip->in_ns
            )) {
            TIMELINE_LOG(feeder, "can't seek %s to %" GST_TIME_FORMAT, clip->path, GST_TIME_ARGS(clip->in_ns));
            goto fail;
        }
        gst_element_get_state(pipeline, NULL, NULL, READER_STATE_TIMEOUT);
    }

    if (gst_element_set_state(pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
        TIMELINE_LOG(feeder, "can't start the reader of %s", clip->path);
        goto fail;
    }

    struct reader *reader = g_new0(struct reader, 1);
    reader->clip = clip;
    reader->pipeline = pipeline;
    reader->sink = GST_APP_SINK(sink);
    return reader;

fail:
    gst_element_set_state(pipeline, GST_STATE_NULL);
    gst_object_unref(sink);
    gst_object_unref(pipeline);
    return NULL;
}

/// Where a clip's frames go on the timeline: file time @ref start is timeline time @ref timeline_start.
struct mapping {
    GstClockTime start;
    GstClockTime timeline_start;
};

static GstClockTime map_time(const struct mapping *mapping, GstClockTime file_time) {
    if (!GST_CLOCK_TIME_IS_VALID(file_time)) {
        return GST_CLOCK_TIME_NONE;
    }
    return TIMELINE_ORIGIN + mapping->timeline_start + file_time - mapping->start;
}

/// Pushes @p buffer with its timestamps moved to the timeline. Frames only needed as references are marked
/// decode-only.
///
/// The whole stream has one segment and every frame carries its timeline time: the decoder outputs frames late
/// (B-frame reordering), so a segment per clip would apply to the previous clip's last frames too.
static bool push(struct timeline_feeder *feeder, GstBuffer *buffer, const struct mapping *mapping, bool decode_only) {
    GstFlowReturn ret;
    GstSample *sample;
    GstBuffer *pushed;

    pushed = gst_buffer_copy(buffer);
    GST_BUFFER_PTS(pushed) = map_time(mapping, GST_BUFFER_PTS(buffer));
    GST_BUFFER_DTS(pushed) = map_time(mapping, GST_BUFFER_DTS(buffer));
    if (decode_only) {
        GST_BUFFER_FLAG_SET(pushed, GST_BUFFER_FLAG_DECODE_ONLY);
    }

    // No caps: the appsrc keeps its own (same codec, byte-stream), so the decoder sees one stream.
    sample = gst_sample_new(pushed, NULL, &feeder->segment, NULL);
    ret = gst_app_src_push_sample(feeder->appsrc, sample);
    gst_sample_unref(sample);
    gst_buffer_unref(pushed);

    if (ret != GST_FLOW_OK && ret != GST_FLOW_FLUSHING) {
        TIMELINE_LOG(feeder, "push failed: %s", gst_flow_get_name(ret));
    }
    return ret == GST_FLOW_OK;
}

/// Opens the clip that comes after the current one, if it's known, so it's ready when the current one ends.
/// Tried once per clip: a clip that can't be opened is tried again only when its turn comes.
static void prepare_next(struct timeline_feeder *feeder, struct reader **next, bool *tried) {
    struct clip *head;

    if (*next != NULL || *tried) {
        return;
    }

    g_mutex_lock(&feeder->lock);
    head = g_queue_peek_head(&feeder->clips);
    g_mutex_unlock(&feeder->lock);

    // Only the feeding thread pops clips, so head stays valid. A gap is skipped: the clip after it is opened when
    // its turn comes (there's the gap's time for it).
    if (head != NULL && head->path != NULL) {
        *tried = true;
        *next = reader_open(feeder, head);
    }
}

/// Pushes the clip read by @p reader, starting at @p timeline_start_ns. Returns false if the feeder must stop.
static bool push_clip(struct timeline_feeder *feeder, struct reader *reader, GstClockTime timeline_start_ns, struct reader **next) {
    GstClockTime start = GST_CLOCK_TIME_NONE, stop = GST_CLOCK_TIME_NONE;
    GPtrArray *held;
    struct mapping mapping;
    unsigned hidden = 0;
    bool ok = true, next_tried = false;

    held = g_ptr_array_new_with_free_func((GDestroyNotify) gst_buffer_unref);

    while (!is_stopping(feeder)) {
        GstSample *sample = gst_app_sink_try_pull_sample(reader->sink, PULL_TIMEOUT);
        if (sample == NULL) {
            if (gst_app_sink_is_eos(reader->sink)) {
                break;
            }
            continue;
        }

        GstBuffer *buffer = gst_sample_get_buffer(sample);
        GstClockTime pts = GST_BUFFER_PTS(buffer);

        if (!GST_CLOCK_TIME_IS_VALID(start)) {
            // The clip starts at its first frame (the keyframe at or before the in-point), or exactly at the
            // in-point: that file time goes at the clip's place on the timeline.
            start = GST_CLOCK_TIME_IS_VALID(pts) && !reader->clip->exact ? pts : (GstClockTime) reader->clip->in_ns;
            stop = start + reader->clip->duration_ns;
            mapping.start = start;
            mapping.timeline_start = timeline_start_ns;
            TIMELINE_LOG(
                feeder,
                "clip %s: %" GST_TIME_FORMAT " (in-point %" GST_TIME_FORMAT ") for %" GST_TIME_FORMAT " at timeline %" GST_TIME_FORMAT,
                reader->clip->path,
                GST_TIME_ARGS(start),
                GST_TIME_ARGS(reader->clip->in_ns),
                GST_TIME_ARGS(reader->clip->duration_ns),
                GST_TIME_ARGS(timeline_start_ns)
            );
        }

        if (GST_CLOCK_TIME_IS_VALID(pts) && pts >= stop) {
            // Past the end: needed only if a frame after it (in decode order) is still shown.
            g_ptr_array_add(held, gst_buffer_ref(buffer));
            gst_sample_unref(sample);
            if (held->len > LOOKAHEAD_FRAMES) {
                break;
            }
            continue;
        }

        for (guint i = 0; ok && i < held->len; i++) {
            ok = push(feeder, g_ptr_array_index(held, i), &mapping, true);
            hidden++;
        }
        g_ptr_array_set_size(held, 0);

        bool before_start = GST_CLOCK_TIME_IS_VALID(pts) && pts < start;
        if (ok) {
            ok = push(feeder, buffer, &mapping, before_start);
            hidden += before_start ? 1 : 0;
        }
        gst_sample_unref(sample);
        if (!ok) {
            break;
        }

        prepare_next(feeder, next, &next_tried);
    }

    g_ptr_array_unref(held);
    if (GST_CLOCK_TIME_IS_VALID(start)) {
        TIMELINE_LOG(feeder, "clip %s done (%u reference-only frames)", reader->clip->path, hidden);
    } else {
        TIMELINE_LOG(feeder, "clip %s has no frames from %" GST_TIME_FORMAT, reader->clip->path, GST_TIME_ARGS(reader->clip->in_ns));
    }
    return ok && !is_stopping(feeder);
}

/// Waits for the next clip. Returns NULL if the feeder is stopping.
static struct clip *pop_clip(struct timeline_feeder *feeder) {
    struct clip *clip = NULL;

    g_mutex_lock(&feeder->lock);
    while (!feeder->stopping && g_queue_is_empty(&feeder->clips)) {
        g_cond_wait(&feeder->cond, &feeder->lock);
    }
    if (!feeder->stopping) {
        clip = g_queue_pop_head(&feeder->clips);
    }
    g_mutex_unlock(&feeder->lock);
    return clip;
}

static gpointer feed(gpointer userdata) {
    struct timeline_feeder *feeder = userdata;
    struct reader *next = NULL;
    GstClockTime timeline_ns = 0;

    for (;;) {
        struct clip *clip = pop_clip(feeder);
        if (clip == NULL) {
            break;
        }

        if (clip->path == NULL) {
            TIMELINE_LOG(feeder, "gap of %" GST_TIME_FORMAT " at timeline %" GST_TIME_FORMAT, GST_TIME_ARGS(clip->duration_ns), GST_TIME_ARGS(timeline_ns));
            timeline_ns += clip->duration_ns;
            clip_free(clip);
            continue;
        }

        struct reader *reader;
        if (next != NULL && next->clip == clip) {
            reader = next;
        } else {
            reader_close(next);
            reader = reader_open(feeder, clip);
        }
        next = NULL;

        // A clip that can't be read keeps its place on the timeline (the last frame stays on screen).
        bool ok = reader == NULL || push_clip(feeder, reader, timeline_ns, &next);
        reader_close(reader);
        timeline_ns += clip->duration_ns;
        clip_free(clip);
        if (!ok) {
            break;
        }
    }

    reader_close(next);
    return NULL;
}

struct timeline_feeder *timeline_feeder_new(GstElement *appsrc, const char *parser_factory, int64_t player_id) {
    struct timeline_feeder *feeder;
    const char *media_type;

    if (strcmp(parser_factory, "h265parse") == 0) {
        media_type = "video/x-h265";
    } else if (strcmp(parser_factory, "h264parse") == 0) {
        media_type = "video/x-h264";
    } else {
        return NULL;
    }

    feeder = g_new0(struct timeline_feeder, 1);
    feeder->player_id = player_id;
    feeder->appsrc = GST_APP_SRC(gst_object_ref(appsrc));
    feeder->parser_factory = g_strdup(parser_factory);
    feeder->media_type = g_strdup(media_type);
    g_mutex_init(&feeder->lock);
    g_cond_init(&feeder->cond);
    g_queue_init(&feeder->clips);
    // No stop: the decoder answers EOS to frames past the stop, which would end the stream.
    gst_segment_init(&feeder->segment, GST_FORMAT_TIME);
    feeder->segment.start = TIMELINE_ORIGIN;
    feeder->segment.position = TIMELINE_ORIGIN;
    feeder->segment.time = 0;
    feeder->segment.base = 0;
    feeder->thread = g_thread_new("timeline-feeder", feed, feeder);
    return feeder;
}

int timeline_feeder_add_clip(struct timeline_feeder *feeder, const char *path, int64_t in_ns, int64_t duration_ns, bool exact) {
    struct clip *clip;

    if (path == NULL || in_ns < 0 || duration_ns <= 0) {
        return EINVAL;
    }

    clip = g_new0(struct clip, 1);
    clip->path = g_strdup(path);
    clip->in_ns = in_ns;
    clip->duration_ns = duration_ns;
    clip->exact = exact;

    g_mutex_lock(&feeder->lock);
    g_queue_push_tail(&feeder->clips, clip);
    g_cond_signal(&feeder->cond);
    g_mutex_unlock(&feeder->lock);
    return 0;
}

int timeline_feeder_add_gap(struct timeline_feeder *feeder, int64_t duration_ns) {
    struct clip *clip;

    if (duration_ns <= 0) {
        return EINVAL;
    }

    clip = g_new0(struct clip, 1);
    clip->duration_ns = duration_ns;

    g_mutex_lock(&feeder->lock);
    g_queue_push_tail(&feeder->clips, clip);
    g_cond_signal(&feeder->cond);
    g_mutex_unlock(&feeder->lock);
    return 0;
}

void timeline_feeder_stop(struct timeline_feeder *feeder) {
    g_mutex_lock(&feeder->lock);
    feeder->stopping = true;
    g_cond_signal(&feeder->cond);
    g_mutex_unlock(&feeder->lock);
}

void timeline_feeder_destroy(struct timeline_feeder *feeder) {
    timeline_feeder_stop(feeder);
    g_thread_join(feeder->thread);
    g_queue_clear_full(&feeder->clips, (GDestroyNotify) clip_free);
    g_cond_clear(&feeder->cond);
    g_mutex_clear(&feeder->lock);
    gst_object_unref(feeder->appsrc);
    g_free(feeder->parser_factory);
    g_free(feeder->media_type);
    g_free(feeder);
}
