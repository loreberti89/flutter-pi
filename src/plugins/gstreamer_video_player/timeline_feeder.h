#ifndef _FLUTTERPI_SRC_PLUGINS_GSTREAMER_VIDEO_PLAYER_TIMELINE_FEEDER_H
#define _FLUTTERPI_SRC_PLUGINS_GSTREAMER_VIDEO_PLAYER_TIMELINE_FEEDER_H

#include <stdbool.h>
#include <stdint.h>

#include <gst/gst.h>

/**
 * @brief Feeds a sequence of clips (pieces of video files) into an appsrc, so one decoder plays them back to back
 * without being closed: the video changes file at any point of a timeline with no gap.
 *
 * The appsrc (format=time, handle-segment-change=true, byte-stream/au caps of the clips' codec) is followed by the
 * parser and the decoder. Each clip is read by its own small demux pipeline, opened before the previous clip ends,
 * starting from the keyframe at or before its in-point. Its frames get timestamps on the timeline (one segment for
 * the whole stream): the timeline is the pipeline's running time and stream time (position). Frames that are only
 * needed as references (before the start, or B-frame references after the end) are marked
 * GST_BUFFER_FLAG_DECODE_ONLY: decoded, never shown.
 *
 * In-points should be keyframes: every frame from the keyframe before the in-point is decoded, and the decoder is
 * only about twice as fast as realtime.
 */
struct timeline_feeder;

/// @param appsrc the appsrc of the pipeline (a reference is taken).
/// @param parser_factory the parser for the clips' codec, e.g. "h265parse".
struct timeline_feeder *timeline_feeder_new(GstElement *appsrc, const char *parser_factory, int64_t player_id);

/// Appends a clip to the timeline: @p duration_ns of @p path from @p in_ns, right after the previous clip.
/// The clip starts at the keyframe at or before @p in_ns, or, if @p exact, exactly at @p in_ns: the frames from the
/// keyframe are decoded without being shown, which takes time. Use it for the first clip (decoded during the preroll,
/// before playback starts), so screens that join at different times show the same frame.
/// Thread-safe. Returns 0 or an errno value.
int timeline_feeder_add_clip(struct timeline_feeder *feeder, const char *path, int64_t in_ns, int64_t duration_ns, bool exact);

/// Appends a gap to the timeline: @p duration_ns without video from this feeder, right after the previous clip.
/// The last frame stays in the pipeline. The clip after a gap should be added with exact: its hidden frames are
/// decoded during the gap. Thread-safe.
int timeline_feeder_add_gap(struct timeline_feeder *feeder, int64_t duration_ns);

/// Asks the feeding thread to stop. Non-blocking: a push blocked in the appsrc returns once the pipeline is stopped.
void timeline_feeder_stop(struct timeline_feeder *feeder);

/// Stops, waits for the feeding thread and frees the feeder. Call after the pipeline is set to NULL.
void timeline_feeder_destroy(struct timeline_feeder *feeder);

#endif  // _FLUTTERPI_SRC_PLUGINS_GSTREAMER_VIDEO_PLAYER_TIMELINE_FEEDER_H
