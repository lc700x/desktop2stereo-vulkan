#import "macos_media_player.h"

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>
#import <os/lock.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#import <dispatch/dispatch.h>

#ifdef D2S_WITH_FFMPEG
#import "macos_media_mkv.h"
#else
struct D2SMkv;
#endif

// Decoded frames held for presentation-order sorting and the next due time.
#define D2S_FRAME_QUEUE_CAPACITY 32

@interface D2SMediaOutputDelegate : NSObject <AVPlayerItemOutputPullDelegate>
@end

@implementation D2SMediaOutputDelegate
- (void)outputMediaDataWillChange:(AVPlayerItemOutput *)sender {
    (void)sender;
}

- (void)outputSequenceWasFlushed:(AVPlayerItemOutput *)sender {
    (void)sender;
}
@end

struct D2SMediaPlayer {
    // Set for Matroska files, which replace the AVFoundation objects below.
    D2SMkv *mkv;
    int reorder_depth;
    int decode_errors;
    __strong AVPlayer *player;
    __strong AVPlayerItem *item;
    __strong AVAsset *asset;
    __strong AVPlayerItemVideoOutput *video_output;
    __strong D2SMediaOutputDelegate *output_delegate;
    dispatch_queue_t output_queue;
    __strong AVAssetReader *reader;
    __strong AVAssetReaderTrackOutput *reader_output;
    CMSampleBufferRef pending_sample;
    VTDecompressionSessionRef decompression_session;
    CMVideoFormatDescriptionRef format_description;
    // Sorted by presentation time; VideoToolbox returns decode order.
    CVPixelBufferRef queued_frames[D2S_FRAME_QUEUE_CAPACITY];
    double queued_pts[D2S_FRAME_QUEUE_CAPACITY];
    int queued_count;
    // Decode time of the newest submitted sample: no later sample can present
    // before it, so queued frames up to here are in final order.
    double decode_horizon;
    // The reader starts at the preceding keyframe; earlier frames are not shown.
    double frame_floor;
    // Decoding runs here so that it overlaps scaling and inference. The flags
    // below and the queue are guarded by decoder_lock; the reader and the
    // decompression session belong to this queue while decode_busy is set.
    dispatch_queue_t decode_queue;
    double decode_target;
    BOOL decode_busy;
    BOOL decode_cancel;
    BOOL decode_failed;
    VTPixelTransferSessionRef transfer_session;
    CVPixelBufferPoolRef scaled_pool;
    os_unfair_lock decoder_lock;
    BOOL reader_eof;
    BOOL hdr;
    BOOL direct_video_output;
    BOOL direct_frame_seen;
    BOOL direct_ready_seen;
    int32_t output_width;
    int32_t output_height;
    double direct_started_at;
    BOOL has_last_frame_pts;
    double last_frame_pts;
    double seek_target;
    double seek_started_at;
    char error[512];
};

static void d2s_media_set_error(D2SMediaPlayer *context, NSString *message) {
    if (context == NULL) return;
    const char *text = message.UTF8String ?: "unknown AVFoundation media error";
    snprintf(context->error, sizeof(context->error), "%s", text);
}

static void d2s_media_set_create_error(char *buffer, size_t capacity,
                                       NSString *message) {
    if (buffer == NULL || capacity == 0) return;
    const char *text = message.UTF8String ?: "unknown AVFoundation media error";
    snprintf(buffer, capacity, "%s", text);
}

static BOOL d2s_is_p010(OSType format) {
    return format == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
           format == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange;
}

static BOOL d2s_media_uses_direct_output(D2SMediaPlayer *context) {
    return context != NULL && context->direct_video_output && !context->hdr;
}

static void d2s_media_disable_video_track(D2SMediaPlayer *context) {
    if (context == NULL || context->item == nil) return;
    for (AVPlayerItemTrack *item_track in context->item.tracks) {
        if ([item_track.assetTrack.mediaType isEqualToString:AVMediaTypeVideo]) {
            item_track.enabled = NO;
        }
    }
}

static double d2s_media_time(D2SMediaPlayer *context) {
#ifdef D2S_WITH_FFMPEG
    if (context->mkv != NULL) return d2s_mkv_time(context->mkv);
#endif
    const CMTime time = context->player.currentTime;
    return CMTIME_IS_NUMERIC(time) ? CMTimeGetSeconds(time) : NAN;
}

static float d2s_media_rate(D2SMediaPlayer *context) {
#ifdef D2S_WITH_FFMPEG
    if (context->mkv != NULL) return d2s_mkv_rate(context->mkv);
#endif
    return context->player.rate;
}

// Presentation time up to which queued frames are in final order. Holds lock.
static double d2s_media_horizon(D2SMediaPlayer *context) {
    if (context->mkv == NULL) return context->decode_horizon;
    // Matroska has no decode times: allow for the stream's reorder depth.
    const int index = context->queued_count - 1 - context->reorder_depth;
    return index >= 0 ? context->queued_pts[index] : -INFINITY;
}

static void d2s_media_reset_reader(D2SMediaPlayer *context) {
    if (context->decode_queue != nil) {
        os_unfair_lock_lock(&context->decoder_lock);
        context->decode_cancel = YES;
        os_unfair_lock_unlock(&context->decoder_lock);
        dispatch_sync(context->decode_queue, ^{});
    }
    if (context == NULL) return;
    if (context->pending_sample != NULL) {
        CFRelease(context->pending_sample);
        context->pending_sample = NULL;
    }
    [context->reader cancelReading];
    context->reader_output = nil;
    context->reader = nil;
    if (context->decompression_session != NULL) {
        VTDecompressionSessionWaitForAsynchronousFrames(context->decompression_session);
        VTDecompressionSessionInvalidate(context->decompression_session);
        CFRelease(context->decompression_session);
        context->decompression_session = NULL;
    }
    if (context->format_description != NULL) {
        CFRelease(context->format_description);
        context->format_description = NULL;
    }
    os_unfair_lock_lock(&context->decoder_lock);
    context->decode_failed = NO;
    context->decode_cancel = NO;
    for (int index = 0; index < context->queued_count; ++index) {
        CVPixelBufferRelease(context->queued_frames[index]);
    }
    context->queued_count = 0;
    context->decode_horizon = -INFINITY;
    os_unfair_lock_unlock(&context->decoder_lock);
    context->reader_eof = NO;
}

static void d2s_media_decode_output(
    void *refcon,
    void *source_frame_refcon,
    OSStatus status,
    VTDecodeInfoFlags info_flags,
    CVImageBufferRef image_buffer,
    CMTime presentation_time_stamp,
    CMTime presentation_duration) {
    (void)source_frame_refcon;
    (void)info_flags;
    (void)presentation_duration;
    D2SMediaPlayer *context = (D2SMediaPlayer *)refcon;
    if (context == NULL || status != noErr || image_buffer == NULL) return;
    if (!CMTIME_IS_NUMERIC(presentation_time_stamp)) return;
    const double pts = CMTimeGetSeconds(presentation_time_stamp);
    CVPixelBufferRef pixel_buffer = (CVPixelBufferRef)image_buffer;
    CVPixelBufferRetain(pixel_buffer);
    os_unfair_lock_lock(&context->decoder_lock);
    if (context->queued_count == D2S_FRAME_QUEUE_CAPACITY) {
        CVPixelBufferRelease(context->queued_frames[0]);
        --context->queued_count;
        for (int index = 0; index < context->queued_count; ++index) {
            context->queued_frames[index] = context->queued_frames[index + 1];
            context->queued_pts[index] = context->queued_pts[index + 1];
        }
    }
    int slot = context->queued_count;
    while (slot > 0 && context->queued_pts[slot - 1] > pts) {
        context->queued_frames[slot] = context->queued_frames[slot - 1];
        context->queued_pts[slot] = context->queued_pts[slot - 1];
        --slot;
    }
    context->queued_frames[slot] = pixel_buffer;
    context->queued_pts[slot] = pts;
    ++context->queued_count;
    os_unfair_lock_unlock(&context->decoder_lock);
}

static CMVideoFormatDescriptionRef d2s_normalize_hevc_format(
    CMVideoFormatDescriptionRef source) {
    if (source == NULL || CMFormatDescriptionGetMediaSubType(source) != 'hev1') {
        return source == NULL ? NULL : (CMVideoFormatDescriptionRef)CFRetain(source);
    }
    size_t parameter_count = 0;
    int nal_length = 0;
    OSStatus status = CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
        source, 0, NULL, NULL, &parameter_count, &nal_length);
    if (status != noErr || parameter_count < 3 || parameter_count > 16) return NULL;
    const uint8_t *parameter_sets[16] = {0};
    size_t parameter_sizes[16] = {0};
    for (size_t index = 0; index < parameter_count; ++index) {
        status = CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
            source,
            index,
            &parameter_sets[index],
            &parameter_sizes[index],
            NULL,
            NULL);
        if (status != noErr) return NULL;
    }
    CMVideoFormatDescriptionRef normalized = NULL;
    status = CMVideoFormatDescriptionCreateFromHEVCParameterSets(
        kCFAllocatorDefault,
        parameter_count,
        parameter_sets,
        parameter_sizes,
        nal_length,
        CMFormatDescriptionGetExtensions(source),
        &normalized);
    return status == noErr ? normalized : NULL;
}

static BOOL d2s_media_decode_sample(D2SMediaPlayer *context, CMSampleBufferRef sample) {
    if (context == NULL || sample == NULL) return NO;
    CMVideoFormatDescriptionRef format = CMSampleBufferGetFormatDescription(sample);
    if (format == NULL) {
        return YES;
    }
    if (context->decompression_session == NULL) {
        CMVideoFormatDescriptionRef decoder_format = d2s_normalize_hevc_format(format);
        if (decoder_format == NULL) {
            d2s_media_set_error(context, @"HEVC format description could not be normalized");
            return NO;
        }
        context->format_description = decoder_format;
        NSMutableDictionary *attributes = [@{
            (id)kCVPixelBufferPixelFormatTypeKey:
                @(context->hdr ? kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                               : kCVPixelFormatType_32BGRA),
            (id)kCVPixelBufferMetalCompatibilityKey: @YES,
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        } mutableCopy];
        VTDecompressionOutputCallbackRecord callback_record = {
            d2s_media_decode_output,
            context,
        };
        NSDictionary *decoder_specification = @{
            (__bridge id)kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder:
                @YES,
        };
        OSStatus create_status = VTDecompressionSessionCreate(
            kCFAllocatorDefault,
            decoder_format,
            (__bridge CFDictionaryRef)decoder_specification,
            (__bridge CFDictionaryRef)attributes,
            &callback_record,
            &context->decompression_session);
        if (create_status != noErr || context->decompression_session == NULL) {
            FourCharCode subtype = CMFormatDescriptionGetMediaSubType(format);
            NSString *message = [NSString stringWithFormat:
                @"VideoToolbox hardware decoder creation failed (status=%d subtype=%c%c%c%c)",
                (int)create_status,
                (int)((subtype >> 24) & 0xff),
                (int)((subtype >> 16) & 0xff),
                (int)((subtype >> 8) & 0xff),
                (int)(subtype & 0xff)];
            d2s_media_set_error(context, message);
            return NO;
        }
        CFTypeRef hardware_decode = NULL;
        OSStatus hardware_status = VTSessionCopyProperty(
            (VTSessionRef)context->decompression_session,
            kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
            kCFAllocatorDefault,
            &hardware_decode);
        const BOOL hardware_verified = hardware_status == noErr &&
            hardware_decode != NULL &&
            CFGetTypeID(hardware_decode) == CFBooleanGetTypeID() &&
            CFBooleanGetValue((CFBooleanRef)hardware_decode);
        if (hardware_decode != NULL) CFRelease(hardware_decode);
        if (!hardware_verified) {
            VTDecompressionSessionInvalidate(context->decompression_session);
            CFRelease(context->decompression_session);
            context->decompression_session = NULL;
            d2s_media_set_error(context, @"VideoToolbox did not confirm hardware decoding");
            return NO;
        }
    }
    CMSampleBufferRef decode_sample = sample;
    if (CMFormatDescriptionGetMediaSubType(format) == 'hev1' &&
        context->format_description != format) {
        CMBlockBufferRef data_buffer = CMSampleBufferGetDataBuffer(sample);
        CMSampleTimingInfo timing = {0};
        if (data_buffer == NULL || CMSampleBufferGetSampleTimingInfo(sample, 0, &timing) != noErr ||
            CMSampleBufferCreateReady(
                kCFAllocatorDefault,
                data_buffer,
                context->format_description,
                1,
                1,
                &timing,
                0,
                NULL,
                &decode_sample) != noErr) {
            d2s_media_set_error(context, @"HEVC sample format normalization failed");
            return NO;
        }
    }
    OSStatus decode_status = VTDecompressionSessionDecodeFrame(
        context->decompression_session,
        decode_sample,
        0,
        NULL,
        NULL);
    if (decode_sample != sample) CFRelease(decode_sample);
    CMTime decode_time = CMSampleBufferGetDecodeTimeStamp(sample);
    if (!CMTIME_IS_NUMERIC(decode_time)) decode_time = CMSampleBufferGetPresentationTimeStamp(sample);
    if (decode_status == noErr && CMTIME_IS_NUMERIC(decode_time)) {
        os_unfair_lock_lock(&context->decoder_lock);
        context->decode_horizon = fmax(context->decode_horizon, CMTimeGetSeconds(decode_time));
        os_unfair_lock_unlock(&context->decoder_lock);
    }
    if (decode_status != noErr && context->mkv != NULL && ++context->decode_errors < 30) {
        return YES;  // a damaged or unreferenced picture: carry on with the next
    }
    if (decode_status == noErr) context->decode_errors = 0;
    if (decode_status != noErr) {
        d2s_media_set_error(
            context,
            [NSString stringWithFormat:@"VideoToolbox hardware decode failed (status=%d)",
                                       (int)decode_status]);
        return NO;
    }
    return YES;
}

static BOOL d2s_media_start_reader(D2SMediaPlayer *context, CMTime start_time) {
    if (context == NULL) return NO;
#ifdef D2S_WITH_FFMPEG
    if (context->mkv != NULL) {
        d2s_media_reset_reader(context);
        context->frame_floor = CMTimeGetSeconds(start_time);
        if (d2s_mkv_seek_video(context->mkv, context->frame_floor)) return YES;
        d2s_media_set_error(context, @"MKV seek failed");
        return NO;
    }
#endif
    if (context->asset == nil) return NO;
    d2s_media_reset_reader(context);
    AVAssetTrack *track = [[context->asset tracksWithMediaType:AVMediaTypeVideo] firstObject];
    if (track == nil) {
        d2s_media_set_error(context, @"AVFoundation asset has no video track");
        return NO;
    }
    // Keep compressed samples unmodified, then let VideoToolbox produce the
    // destination IOSurface. No CMSampleBuffer bytes are mapped into Python.
    AVAssetReaderTrackOutput *output =
        [[AVAssetReaderTrackOutput alloc] initWithTrack:track outputSettings:nil];
    if (output == nil) {
        d2s_media_set_error(context, @"AVFoundation video reader output creation failed");
        return NO;
    }
    output.alwaysCopiesSampleData = NO;
    NSError *reader_error = nil;
    AVAssetReader *reader = [[AVAssetReader alloc] initWithAsset:context->asset
                                                           error:&reader_error];
    if (reader == nil || reader_error != nil || ![reader canAddOutput:output]) {
        d2s_media_set_error(
            context,
            reader_error.localizedDescription ?: @"AVFoundation video reader creation failed");
        return NO;
    }
    CMTime duration = context->item.duration;
    if (CMTIME_IS_NUMERIC(duration) && CMTIME_IS_NUMERIC(start_time)) {
        CMTime remaining = CMTimeSubtract(duration, start_time);
        if (CMTimeCompare(remaining, kCMTimeZero) > 0) {
            reader.timeRange = CMTimeRangeMake(start_time, remaining);
        }
    }
    [reader addOutput:output];
    context->frame_floor = CMTIME_IS_NUMERIC(start_time) ? CMTimeGetSeconds(start_time) : 0.0;
    if (![reader startReading]) {
        d2s_media_set_error(
            context,
            reader.error.localizedDescription ?: @"AVFoundation video reader failed to start");
        return NO;
    }
    context->reader = reader;
    context->reader_output = output;
    return YES;
}

static CMSampleBufferRef d2s_media_next_reader_sample(D2SMediaPlayer *context) {
    if (context == NULL || context->reader_output == nil || context->reader_eof) return NULL;
    CMSampleBufferRef sample = [context->reader_output copyNextSampleBuffer];
    if (sample == NULL) {
        context->reader_eof = YES;
        if (context->reader.status == AVAssetReaderStatusFailed) {
            d2s_media_set_error(
                context,
                context->reader.error.localizedDescription ?: @"AVFoundation video reader failed");
        }
    }
    return sample;
}

// Runs on decode_queue until the frames up to decode_target are in final order.
static void d2s_media_decode_ahead(D2SMediaPlayer *context) {
    for (;;) {
        @autoreleasepool {
            os_unfair_lock_lock(&context->decoder_lock);
            const BOOL done = context->decode_cancel || context->decode_failed ||
                context->reader_eof || d2s_media_horizon(context) >= context->decode_target;
            if (done) context->decode_busy = NO;
            os_unfair_lock_unlock(&context->decoder_lock);
            if (done) return;
            CMSampleBufferRef sample = NULL;
            BOOL failed = NO;
#ifdef D2S_WITH_FFMPEG
            if (context->mkv != NULL) {
                bool read_failed = false;
                sample = d2s_mkv_next_video(context->mkv, &read_failed);
                failed = read_failed;
                if (failed) d2s_media_set_error(context, @"MKV read failed");
                else if (sample == NULL) context->reader_eof = YES;
            } else
#endif
            {
                sample = d2s_media_next_reader_sample(context);
                failed = sample == NULL && context->reader.status == AVAssetReaderStatusFailed;
            }
            if (sample != NULL) {
                failed = !d2s_media_decode_sample(context, sample);
                CFRelease(sample);
            }
            if (failed) {
                os_unfair_lock_lock(&context->decoder_lock);
                context->decode_failed = YES;
                os_unfair_lock_unlock(&context->decoder_lock);
            }
        }
    }
}

// Hands out the newest frame that is due, dropping the ones playback has already
// passed, and keeps the decoder ahead of `now`. Returns 1, 0 (nothing due) or -1.
static int d2s_media_take_due_frame(D2SMediaPlayer *context, double now,
                                    CVPixelBufferRef *frame, double *pts) {
    // While playing, a frame may go out this far ahead to cover processing latency.
    const double latest = now + (d2s_media_rate(context) > 0.0f ? 0.05 : 0.001);
    CVPixelBufferRef due = NULL;
    double due_pts = 0.0;
    os_unfair_lock_lock(&context->decoder_lock);
    while (context->queued_count > 0 && context->queued_pts[0] <= latest &&
           (context->reader_eof || context->queued_pts[0] <= d2s_media_horizon(context))) {
        if (context->queued_pts[0] < context->frame_floor - 0.001) {
            CVPixelBufferRelease(context->queued_frames[0]);
        } else {
            if (due != NULL) CVPixelBufferRelease(due);
            due = context->queued_frames[0];
            due_pts = context->queued_pts[0];
        }
        --context->queued_count;
        for (int index = 0; index < context->queued_count; ++index) {
            context->queued_frames[index] = context->queued_frames[index + 1];
            context->queued_pts[index] = context->queued_pts[index + 1];
        }
    }
    // A paused seek can land between two frames: show the first one after it.
    if (due == NULL && !context->has_last_frame_pts && context->queued_count > 0 &&
        context->queued_pts[0] >= context->frame_floor - 0.001 &&
        (context->reader_eof || context->queued_pts[0] <= d2s_media_horizon(context))) {
        due = context->queued_frames[0];
        due_pts = context->queued_pts[0];
        --context->queued_count;
        for (int index = 0; index < context->queued_count; ++index) {
            context->queued_frames[index] = context->queued_frames[index + 1];
            context->queued_pts[index] = context->queued_pts[index + 1];
        }
    }
    const BOOL failed = context->decode_failed;
    // Far enough past `latest` to absorb the caller's polling interval, and at
    // least a few frames on so a paused seek has one to show.
    context->decode_target = latest + 0.1;
    const BOOL start = !context->decode_busy && !failed && !context->reader_eof &&
        d2s_media_horizon(context) < context->decode_target;
    if (start) context->decode_busy = YES;
    os_unfair_lock_unlock(&context->decoder_lock);
    if (start) {
        dispatch_async(context->decode_queue, ^{ d2s_media_decode_ahead(context); });
    }
    if (failed) {
        if (due != NULL) CVPixelBufferRelease(due);
        return -1;
    }
    if (due == NULL) return 0;
    *frame = due;
    *pts = due_pts;
    return 1;
}

// Replaces `*frame` with a copy at the requested output size, if one was set.
static BOOL d2s_media_scale_frame(D2SMediaPlayer *context, CVPixelBufferRef *frame) {
    const size_t width = (size_t)context->output_width;
    const size_t height = (size_t)context->output_height;
    if (width == 0 || height == 0 ||
        (CVPixelBufferGetWidth(*frame) == width && CVPixelBufferGetHeight(*frame) == height)) {
        return YES;
    }
    if (context->transfer_session == NULL &&
        VTPixelTransferSessionCreate(kCFAllocatorDefault, &context->transfer_session) != noErr) {
        return NO;
    }
    if (context->scaled_pool == NULL) {
        NSDictionary *attributes = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(CVPixelBufferGetPixelFormatType(*frame)),
            (id)kCVPixelBufferWidthKey: @(width),
            (id)kCVPixelBufferHeightKey: @(height),
            (id)kCVPixelBufferMetalCompatibilityKey: @YES,
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        };
        if (CVPixelBufferPoolCreate(kCFAllocatorDefault, NULL,
                                    (__bridge CFDictionaryRef)attributes,
                                    &context->scaled_pool) != kCVReturnSuccess) {
            return NO;
        }
    }
    CVPixelBufferRef scaled = NULL;
    if (CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, context->scaled_pool,
                                           &scaled) != kCVReturnSuccess) {
        return NO;
    }
    // Matching colour tags keep this a resize; untagged HDR output would be
    // colour-converted, which is several times slower.
    CVBufferPropagateAttachments(*frame, scaled);
    if (VTPixelTransferSessionTransferImage(context->transfer_session, *frame, scaled) != noErr) {
        CVPixelBufferRelease(scaled);
        return NO;
    }
    CVPixelBufferRelease(*frame);
    *frame = scaled;
    return YES;
}

void *d2s_media_player_create(const char *path, int32_t hdr,
                              int32_t audio_enabled, int32_t output_width,
                              int32_t output_height, char *error_buffer,
                              size_t error_capacity) {
    @autoreleasepool {
        if (path == NULL || path[0] == '\0') {
            d2s_media_set_create_error(error_buffer, error_capacity,
                                       @"media path is empty");
            return NULL;
        }
        NSString *path_string = [NSString stringWithUTF8String:path];
        if (path_string == nil) {
            d2s_media_set_create_error(error_buffer, error_capacity,
                                       @"media path is not valid UTF-8");
            return NULL;
        }
#ifdef D2S_WITH_FFMPEG
        // This build of the bridge is only loaded for Matroska files.
        D2SMkv *mkv = d2s_mkv_open(path, audio_enabled != 0, error_buffer, error_capacity);
        if (mkv == NULL) return NULL;
        D2SMediaPlayer *matroska = (D2SMediaPlayer *)calloc(1, sizeof(D2SMediaPlayer));
        if (matroska == NULL) {
            d2s_mkv_close(mkv);
            d2s_media_set_create_error(error_buffer, error_capacity, @"MKV player allocation failed");
            return NULL;
        }
        matroska->mkv = mkv;
        matroska->hdr = hdr != 0;
        matroska->output_width = output_width;
        matroska->output_height = output_height;
        matroska->reorder_depth = d2s_mkv_reorder_depth(mkv);
        matroska->seek_target = -1.0;
        matroska->decode_queue = dispatch_queue_create(
            "com.desktop2stereo.media.decode",
            dispatch_queue_attr_make_with_qos_class(
                DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
        d2s_media_reset_reader(matroska);
        d2s_mkv_seek_clock(mkv, 0.0);
        d2s_mkv_set_playing(mkv, true);
        return matroska;
#endif
        NSURL *url = [NSURL fileURLWithPath:path_string];
        // HDR frames come from the VideoToolbox reader, which scales them itself.
        NSMutableDictionary *pixel_buffer_attributes = hdr == 0
            ? [@{
                (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
                (id)kCVPixelBufferMetalCompatibilityKey: @YES,
                (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
            } mutableCopy]
            : nil;
        if (output_width > 0 && output_height > 0) {
            pixel_buffer_attributes[(id)kCVPixelBufferWidthKey] = @(output_width);
            pixel_buffer_attributes[(id)kCVPixelBufferHeightKey] = @(output_height);
        }
        AVPlayerItemVideoOutput *video_output =
            [[AVPlayerItemVideoOutput alloc]
                initWithPixelBufferAttributes:pixel_buffer_attributes];
        if (video_output == nil) {
            d2s_media_set_create_error(error_buffer, error_capacity,
                                       @"AVPlayerItemVideoOutput creation failed");
            return NULL;
        }
        video_output.suppressesPlayerRendering = YES;

        D2SMediaPlayer *context =
            (D2SMediaPlayer *)calloc(1, sizeof(D2SMediaPlayer));
        if (context == NULL) {
            d2s_media_set_create_error(error_buffer, error_capacity,
                                       @"AVPlayer allocation failed");
            return NULL;
        }
        context->seek_target = -1.0;
        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:nil];
        dispatch_semaphore_t asset_loaded = dispatch_semaphore_create(0);
        [asset loadValuesAsynchronouslyForKeys:@[@"tracks", @"duration"]
                             completionHandler:^{
            dispatch_semaphore_signal(asset_loaded);
        }];
        long load_result = dispatch_semaphore_wait(
            asset_loaded,
            dispatch_time(DISPATCH_TIME_NOW, (int64_t)(15.0 * NSEC_PER_SEC)));
        if (load_result != 0) {
            free(context);
            d2s_media_set_create_error(error_buffer, error_capacity,
                                       @"AVFoundation metadata load timed out");
            return NULL;
        }
        NSError *asset_error = nil;
        if ([asset statusOfValueForKey:@"tracks" error:&asset_error] != AVKeyValueStatusLoaded) {
            free(context);
            d2s_media_set_create_error(
                error_buffer, error_capacity,
                asset_error.localizedDescription ?: @"AVFoundation could not load video tracks");
            return NULL;
        }

        context->hdr = hdr != 0;
        context->output_width = output_width;
        context->output_height = output_height;
        const char *direct_setting = getenv("D2S_MAC_MEDIA_DIRECT");
        const BOOL direct_disabled =
            direct_setting != NULL &&
            (strcmp(direct_setting, "0") == 0 ||
             strcasecmp(direct_setting, "false") == 0 ||
             strcasecmp(direct_setting, "no") == 0 ||
             strcasecmp(direct_setting, "off") == 0);
        context->direct_video_output = hdr == 0 && !direct_disabled;
        context->asset = asset;
        context->video_output = video_output;
        context->decode_queue = dispatch_queue_create(
            "com.desktop2stereo.media.decode",
            dispatch_queue_attr_make_with_qos_class(
                DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
        context->output_delegate = [[D2SMediaOutputDelegate alloc] init];
        context->output_queue = dispatch_queue_create(
            "com.desktop2stereo.avplayer.video-output", DISPATCH_QUEUE_SERIAL);
        [context->video_output setDelegate:context->output_delegate
                                      queue:context->output_queue];
        context->item = [AVPlayerItem playerItemWithAsset:asset];
        if (!context->direct_video_output) {
            d2s_media_disable_video_track(context);
        }
        [context->item addOutput:context->video_output];
        [context->video_output requestNotificationOfMediaDataChangeWithAdvanceInterval:0.03];
        context->player = [AVPlayer playerWithPlayerItem:context->item];
        context->player.automaticallyWaitsToMinimizeStalling = NO;
        // The caller pauses or loops at the end. AVPlayer's own end-of-item pause
        // can land after the loop's seek and play, leaving it stopped at zero.
        context->player.actionAtItemEnd = AVPlayerActionAtItemEndNone;
        context->player.allowsExternalPlayback = NO;
        context->player.muted = audio_enabled == 0;
        context->player.volume = audio_enabled == 0 ? 0.0f : 1.0f;
        if (!context->direct_video_output &&
            !d2s_media_start_reader(context, kCMTimeZero)) {
            d2s_media_set_create_error(
                error_buffer,
                error_capacity,
                [NSString stringWithUTF8String:context->error] ?:
                    @"AVFoundation video reader failed to start");
            [context->player pause];
            context->player = nil;
            context->item = nil;
            context->asset = nil;
            context->video_output = nil;
            context->output_delegate = nil;
            context->output_queue = nil;
            free(context);
            return NULL;
        }
        [context->player playImmediatelyAtRate:1.0f];
        context->direct_started_at = CFAbsoluteTimeGetCurrent();
        return context;
    }
}

int32_t d2s_media_player_copy_frame(void *handle, void **pixel_buffer,
                                    double *presentation_time) {
    @autoreleasepool {
        D2SMediaPlayer *context = (D2SMediaPlayer *)handle;
        if (context == NULL || pixel_buffer == NULL || presentation_time == NULL) {
            return -1;
        }
        *pixel_buffer = NULL;
        *presentation_time = 0.0;
        AVPlayerItemStatus status = context->mkv != NULL
            ? AVPlayerItemStatusReadyToPlay : context->item.status;
        if (status == AVPlayerItemStatusUnknown) {
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.001, true);
            status = context->item.status;
        }
        if (status == AVPlayerItemStatusFailed) {
            d2s_media_set_error(
                context, context->item.error.localizedDescription ?: @"AVPlayerItem failed");
            return -1;
        }
        if (status != AVPlayerItemStatusReadyToPlay) return 0;
        if (d2s_media_uses_direct_output(context)) {
            if (!context->direct_frame_seen && !context->direct_ready_seen) {
                // AVPlayerItem readiness can lag player creation (notably in
                // headless stream modes where the main run loop is only pumped
                // intermittently). Start the direct-output grace window from
                // the moment the item is actually ready so the 1.5s fallback
                // below cannot fire before AVPlayer has had a chance to
                // produce its first frame.
                context->direct_ready_seen = YES;
                context->direct_started_at = CFAbsoluteTimeGetCurrent();
            }
            CMTime host_time = CMClockGetTime(CMClockGetHostTimeClock());
            double host_seconds = CMTimeGetSeconds(host_time);
            CMTime item_time = [context->video_output itemTimeForHostTime:host_seconds];
            if (!CMTIME_IS_NUMERIC(item_time)) item_time = context->player.currentTime;
            if (!CMTIME_IS_NUMERIC(item_time)) return 0;

            CMTime display_time = kCMTimeInvalid;
            CVPixelBufferRef frame = [context->video_output
                copyPixelBufferForItemTime:item_time
                itemTimeForDisplay:&display_time];
            if (frame != NULL) {
                context->direct_frame_seen = YES;
                OSType pixel_format = CVPixelBufferGetPixelFormatType(frame);
                if (pixel_format != kCVPixelFormatType_32BGRA) {
                    CVPixelBufferRelease(frame);
                    d2s_media_disable_video_track(context);
                    CMTime start_time = context->player.currentTime;
                    if (!CMTIME_IS_NUMERIC(start_time)) start_time = kCMTimeZero;
                    if (!d2s_media_start_reader(context, start_time)) return -1;
                    context->direct_video_output = NO;
                    context->direct_frame_seen = NO;
                    context->has_last_frame_pts = NO;
                    context->seek_target = -1.0;
                    return 0;
                }
                if (!CMTIME_IS_NUMERIC(display_time)) display_time = item_time;
                double pts = CMTimeGetSeconds(display_time);
                // AVPlayerItemVideoOutput can still hand back the previous
                // timeline's frame right after a seek (e.g. the EOF tail frame
                // when looping back to 0). Drop frames that sit far from the
                // seek target so they cannot poison last_frame_pts and cause
                // every frame of the restarted timeline to be discarded.
                if (context->seek_target >= 0.0) {
                    if (fabs(pts - context->seek_target) > 1.0) {
                        CVPixelBufferRelease(frame);
                        return 0;
                    }
                    context->seek_target = -1.0;
                }
                if (context->has_last_frame_pts &&
                    pts <= context->last_frame_pts + 1.0e-6) {
                    CVPixelBufferRelease(frame);
                    return 0;
                }
                context->has_last_frame_pts = YES;
                context->last_frame_pts = pts;
                *presentation_time = pts;
                *pixel_buffer = frame;
                return 1;
            }
            if (!context->direct_frame_seen && context->player.rate > 0.0f &&
                CFAbsoluteTimeGetCurrent() - context->direct_started_at > 1.5) {
                d2s_media_disable_video_track(context);
                CMTime start_time = context->player.currentTime;
                if (!CMTIME_IS_NUMERIC(start_time)) start_time = kCMTimeZero;
                if (!d2s_media_start_reader(context, start_time)) return -1;
                context->direct_video_output = NO;
                context->direct_frame_seen = NO;
                context->has_last_frame_pts = NO;
                context->seek_target = -1.0;
            }
            return 0;
        }
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.001, true);
        if (context->mkv != NULL || context->reader_output != nil) {
            double current_seconds = d2s_media_time(context);
            if (!isfinite(current_seconds)) return 0;
            // The seek is asynchronous: decoding towards the old clock would
            // race through the restarted timeline, so hold the target until
            // the player arrives (or give up waiting).
            if (context->seek_target >= 0.0) {
                const double offset = current_seconds - context->seek_target;
                if ((offset > -0.25 && offset < 1.0) ||
                    CFAbsoluteTimeGetCurrent() - context->seek_started_at > 1.0) {
                    context->seek_target = -1.0;
                } else {
                    current_seconds = context->seek_target;
                }
            }
            CVPixelBufferRef decoded_frame = NULL;
            double decoded_seconds = 0.0;
            const int taken = d2s_media_take_due_frame(
                context, current_seconds, &decoded_frame, &decoded_seconds);
            if (taken <= 0) return taken;
            if (context->has_last_frame_pts &&
                decoded_seconds <= context->last_frame_pts + 1.0e-6) {
                CVPixelBufferRelease(decoded_frame);
                return 0;
            }
            OSType pixel_format = CVPixelBufferGetPixelFormatType(decoded_frame);
            const BOOL valid_format = context->hdr
                ? d2s_is_p010(pixel_format)
                : pixel_format == kCVPixelFormatType_32BGRA;
            if (!valid_format) {
                CVPixelBufferRelease(decoded_frame);
                d2s_media_set_error(
                    context,
                    context->hdr
                        ? @"VideoToolbox did not provide a 10-bit P010 IOSurface for HDR media"
                        : @"VideoToolbox did not provide a BGRA IOSurface for SDR media");
                return -2;
            }
            if (!d2s_media_scale_frame(context, &decoded_frame)) {
                CVPixelBufferRelease(decoded_frame);
                d2s_media_set_error(context, @"VideoToolbox could not scale the decoded frame");
                return -2;
            }
            context->has_last_frame_pts = YES;
            context->last_frame_pts = decoded_seconds;
            *presentation_time = decoded_seconds;
            *pixel_buffer = decoded_frame;
            return 1;
        }
        CMTime host_time = CMClockGetTime(CMClockGetHostTimeClock());
        double host_seconds = CMTimeGetSeconds(host_time);
        CMTime item_time = [context->video_output itemTimeForHostTime:host_seconds];
        if (!CMTIME_IS_NUMERIC(item_time)) item_time = context->player.currentTime;
        if (!CMTIME_IS_NUMERIC(item_time)) return 0;

        CMTime display_time = kCMTimeInvalid;
        CVPixelBufferRef frame = [context->video_output
            copyPixelBufferForItemTime:item_time
            itemTimeForDisplay:&display_time];
        if (frame == NULL) return 0;
        OSType pixel_format = CVPixelBufferGetPixelFormatType(frame);
        const BOOL valid_format = context->hdr
            ? d2s_is_p010(pixel_format)
            : pixel_format == kCVPixelFormatType_32BGRA;
        if (!valid_format) {
            CVPixelBufferRelease(frame);
            d2s_media_set_error(
                context,
                context->hdr
                    ? @"AVPlayer did not provide a 10-bit P010 IOSurface for HDR media"
                    : @"AVPlayer did not provide a BGRA IOSurface for SDR media");
            return -2;
        }
        if (!CMTIME_IS_NUMERIC(display_time)) display_time = item_time;
        double pts = CMTimeGetSeconds(display_time);
        if (context->has_last_frame_pts && pts <= context->last_frame_pts + 1.0e-6) {
            CVPixelBufferRelease(frame);
            return 0;
        }
        context->has_last_frame_pts = YES;
        context->last_frame_pts = pts;
        *presentation_time = pts;
        *pixel_buffer = frame;
        return 1;
    }
}

void d2s_media_player_release_frame(void *pixel_buffer) {
    if (pixel_buffer != NULL) CVPixelBufferRelease((CVPixelBufferRef)pixel_buffer);
}

int32_t d2s_media_player_set_playing(void *handle, int32_t playing) {
    @autoreleasepool {
        D2SMediaPlayer *context = (D2SMediaPlayer *)handle;
        if (context == NULL) return -1;
#ifdef D2S_WITH_FFMPEG
        if (context->mkv != NULL) {
            d2s_mkv_set_playing(context->mkv, playing != 0);
            return 0;
        }
#endif
        if (context->player == nil) return -1;
        if (playing) {
            if (!context->direct_frame_seen) {
                context->direct_started_at = CFAbsoluteTimeGetCurrent();
                context->direct_ready_seen = NO;
            }
            [context->player playImmediatelyAtRate:1.0f];
        }
        else [context->player pause];
        return 0;
    }
}

int32_t d2s_media_player_seek(void *handle, double position) {
    @autoreleasepool {
        D2SMediaPlayer *context = (D2SMediaPlayer *)handle;
        if (context == NULL || !isfinite(position)) return -1;
#ifdef D2S_WITH_FFMPEG
        if (context->mkv != NULL) {
            const double target = MAX(0.0, position);
            context->has_last_frame_pts = NO;
            if (!d2s_media_start_reader(context, CMTimeMakeWithSeconds(target, 90000))) return -1;
            d2s_mkv_seek_clock(context->mkv, target);
            return 0;
        }
#endif
        if (context->player == nil) return -1;
        [context->item cancelPendingSeeks];
        context->has_last_frame_pts = NO;
        CMTime target = CMTimeMakeWithSeconds(MAX(0.0, position), 600);
        context->seek_target = MAX(0.0, position);
        context->seek_started_at = CFAbsoluteTimeGetCurrent();
        if (d2s_media_uses_direct_output(context)) {
            context->direct_frame_seen = NO;
            context->direct_ready_seen = NO;
            context->direct_started_at = CFAbsoluteTimeGetCurrent();
            [context->video_output
                requestNotificationOfMediaDataChangeWithAdvanceInterval:0.03];
        } else if (!d2s_media_start_reader(context, target)) {
            return -1;
        }
        [context->player seekToTime:target
                    toleranceBefore:kCMTimeZero
                     toleranceAfter:kCMTimeZero];
        return 0;
    }
}

int32_t d2s_media_player_set_audio(void *handle, double volume, int32_t muted) {
    @autoreleasepool {
        D2SMediaPlayer *context = (D2SMediaPlayer *)handle;
        if (context == NULL || !isfinite(volume)) return -1;
#ifdef D2S_WITH_FFMPEG
        if (context->mkv != NULL) {
            d2s_mkv_set_volume(context->mkv, (float)fmin(1.0, fmax(0.0, volume)), muted != 0);
            return 0;
        }
#endif
        if (context->player == nil) return -1;
        context->player.volume = (float)fmin(1.0, fmax(0.0, volume));
        context->player.muted = muted != 0;
        return 0;
    }
}

double d2s_media_player_position(void *handle) {
    D2SMediaPlayer *context = (D2SMediaPlayer *)handle;
    if (context == NULL || (context->mkv == NULL && context->player == nil)) return 0.0;
    const double position = d2s_media_time(context);
    return isfinite(position) ? position : 0.0;
}

double d2s_media_player_duration(void *handle) {
    D2SMediaPlayer *context = (D2SMediaPlayer *)handle;
#ifdef D2S_WITH_FFMPEG
    if (context != NULL && context->mkv != NULL) return d2s_mkv_duration(context->mkv);
#endif
    if (context == NULL || context->item == nil) return 0.0;
    CMTime duration = context->item.duration;
    return CMTIME_IS_NUMERIC(duration) ? CMTimeGetSeconds(duration) : 0.0;
}

int32_t d2s_media_player_status(void *handle) {
    D2SMediaPlayer *context = (D2SMediaPlayer *)handle;
    if (context != NULL && context->mkv != NULL) return AVPlayerItemStatusReadyToPlay;
    return context == NULL || context->item == nil
        ? -1 : (int32_t)context->item.status;
}

const char *d2s_media_player_video_backend(void *handle) {
    D2SMediaPlayer *context = (D2SMediaPlayer *)handle;
    if (d2s_media_uses_direct_output(context)) {
        return "avfoundation-bgra-direct";
    }
    return context != NULL && context->hdr
        ? "avfoundation-p010-iosurface"
        : "avfoundation-bgra-reader";
}

const char *d2s_media_player_last_error(void *handle) {
    D2SMediaPlayer *context = (D2SMediaPlayer *)handle;
    return context == NULL ? "AVPlayer is not initialized" : context->error;
}

void d2s_media_player_destroy(void *handle) {
    @autoreleasepool {
        D2SMediaPlayer *context = (D2SMediaPlayer *)handle;
        if (context == NULL) return;
        [context->player pause];
#ifdef D2S_WITH_FFMPEG
        if (context->mkv != NULL) d2s_mkv_set_playing(context->mkv, false);
#endif
        d2s_media_reset_reader(context);
        if (context->transfer_session != NULL) {
            VTPixelTransferSessionInvalidate(context->transfer_session);
            CFRelease(context->transfer_session);
            context->transfer_session = NULL;
        }
        CVPixelBufferPoolRelease(context->scaled_pool);
        context->scaled_pool = NULL;
        [context->item removeOutput:context->video_output];
        context->player = nil;
        context->item = nil;
        context->asset = nil;
        context->video_output = nil;
        context->output_delegate = nil;
        context->output_queue = nil;
        context->decode_queue = nil;
#ifdef D2S_WITH_FFMPEG
        d2s_mkv_close(context->mkv);
#endif
        free(context);
    }
}
