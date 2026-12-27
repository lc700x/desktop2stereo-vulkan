#import "macos_media_mkv.h"

#import <AVFoundation/AVFoundation.h>
#import <CoreAudio/CoreAudioTypes.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// FFmpeg's media type enum collides with AVFoundation's AVMediaType string type.
#define AVMediaType FFmpegMediaType
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
}
#undef AVMediaType

static const int kAudioRate = 48000;
static const int kAudioChannels = 2;

struct D2SMkv {
    // Video and audio read the file independently, each on its own queue.
    AVFormatContext *video;
    AVFormatContext *audio;
    int video_stream;
    int audio_stream;
    AVPacket *video_packet;
    AVPacket *audio_packet;
    CMVideoFormatDescriptionRef video_format;
    int nal_length_size;
    bool is_hevc;
    bool await_keyframe;
    // Leading pictures of a CRA entry point reference frames never decoded.
    bool skip_rasl;
    double duration;

    AVCodecContext *audio_decoder;
    SwrContext *resampler;
    AVFrame *audio_frame;
    CMAudioFormatDescriptionRef audio_format;
    double audio_target;
    int64_t audio_next_sample;
    bool audio_started;
    bool audio_eof;

    __strong AVSampleBufferRenderSynchronizer *synchronizer;
    __strong AVSampleBufferAudioRenderer *renderer;
    __strong id flush_observer;
    dispatch_queue_t audio_queue;
    float rate;
};

static void d2s_mkv_error(char *error, size_t capacity, const char *message) {
    if (error != NULL && capacity > 0) snprintf(error, capacity, "%s", message);
}

static AVFormatContext *d2s_mkv_demuxer(const char *path, FFmpegMediaType type, int *stream) {
    AVFormatContext *context = NULL;
    if (avformat_open_input(&context, path, NULL, NULL) < 0) return NULL;
    if (avformat_find_stream_info(context, NULL) < 0) {
        avformat_close_input(&context);
        return NULL;
    }
    *stream = av_find_best_stream(context, type, -1, -1, NULL, 0);
    for (unsigned index = 0; index < context->nb_streams; ++index) {
        context->streams[index]->discard =
            (int)index == *stream ? AVDISCARD_DEFAULT : AVDISCARD_ALL;
    }
    return context;
}

static double d2s_mkv_seconds(const AVFormatContext *context, int stream, int64_t timestamp) {
    const double start = context->start_time == AV_NOPTS_VALUE
        ? 0.0 : (double)context->start_time / AV_TIME_BASE;
    return (double)timestamp * av_q2d(context->streams[stream]->time_base) - start;
}

// Cues index the video track, so both demuxers seek on it to the keyframe at or
// before `position`.
static bool d2s_mkv_seek_demuxer(AVFormatContext *context, double position) {
    const int video = av_find_best_stream(context, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
    if (video < 0) return false;
    const double start = context->start_time == AV_NOPTS_VALUE
        ? 0.0 : (double)context->start_time / AV_TIME_BASE;
    const int64_t target = (int64_t)llround(
        (position + start) / av_q2d(context->streams[video]->time_base));
    return av_seek_frame(context, video, target, AVSEEK_FLAG_BACKWARD) >= 0;
}

static NSString *d2s_mkv_primaries(AVColorPrimaries value) {
    if (value == AVCOL_PRI_BT2020) return (__bridge NSString *)kCVImageBufferColorPrimaries_ITU_R_2020;
    return (__bridge NSString *)kCVImageBufferColorPrimaries_ITU_R_709_2;
}

static NSString *d2s_mkv_transfer(AVColorTransferCharacteristic value) {
    if (value == AVCOL_TRC_SMPTE2084) {
        return (__bridge NSString *)kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ;
    }
    if (value == AVCOL_TRC_ARIB_STD_B67) {
        return (__bridge NSString *)kCVImageBufferTransferFunction_ITU_R_2100_HLG;
    }
    return (__bridge NSString *)kCVImageBufferTransferFunction_ITU_R_709_2;
}

static NSString *d2s_mkv_matrix(AVColorSpace value) {
    if (value == AVCOL_SPC_BT2020_NCL || value == AVCOL_SPC_BT2020_CL) {
        return (__bridge NSString *)kCVImageBufferYCbCrMatrix_ITU_R_2020;
    }
    return (__bridge NSString *)kCVImageBufferYCbCrMatrix_ITU_R_709_2;
}

static bool d2s_mkv_create_video_format(D2SMkv *mkv, char *error, size_t capacity) {
    const AVCodecParameters *parameters = mkv->video->streams[mkv->video_stream]->codecpar;
    if (parameters->codec_id != AV_CODEC_ID_HEVC && parameters->codec_id != AV_CODEC_ID_H264) {
        if (error != NULL && capacity > 0) {
            snprintf(error, capacity, "MKV playback supports HEVC and H.264 video only (found %s)",
                     avcodec_get_name(parameters->codec_id));
        }
        return false;
    }
    mkv->is_hevc = parameters->codec_id == AV_CODEC_ID_HEVC;
    // hvcC/avcC records start with version 1; anything else is a start-code stream.
    if (parameters->extradata_size < (mkv->is_hevc ? 23 : 7) || parameters->extradata[0] != 1) {
        d2s_mkv_error(error, capacity, "MKV video track has no usable decoder configuration");
        return false;
    }
    mkv->nal_length_size = (parameters->extradata[mkv->is_hevc ? 21 : 4] & 3) + 1;
    NSDictionary *extensions = @{
        (__bridge NSString *)kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms: @{
            (mkv->is_hevc ? @"hvcC" : @"avcC"):
                [NSData dataWithBytes:parameters->extradata length:parameters->extradata_size],
        },
        (__bridge NSString *)kCMFormatDescriptionExtension_ColorPrimaries:
            d2s_mkv_primaries(parameters->color_primaries),
        (__bridge NSString *)kCMFormatDescriptionExtension_TransferFunction:
            d2s_mkv_transfer(parameters->color_trc),
        (__bridge NSString *)kCMFormatDescriptionExtension_YCbCrMatrix:
            d2s_mkv_matrix(parameters->color_space),
    };
    if (CMVideoFormatDescriptionCreate(
            kCFAllocatorDefault,
            mkv->is_hevc ? kCMVideoCodecType_HEVC : kCMVideoCodecType_H264,
            parameters->width, parameters->height,
            (__bridge CFDictionaryRef)extensions, &mkv->video_format) != noErr) {
        d2s_mkv_error(error, capacity, "MKV video format description could not be created");
        return false;
    }
    return true;
}

// NAL type of the first coded slice in a length-prefixed HEVC access unit.
static int d2s_mkv_hevc_picture_type(const D2SMkv *mkv, const uint8_t *data, int size) {
    int offset = 0;
    while (offset + mkv->nal_length_size < size) {
        uint32_t length = 0;
        for (int index = 0; index < mkv->nal_length_size; ++index) {
            length = (length << 8) | data[offset + index];
        }
        offset += mkv->nal_length_size;
        if (length == 0 || length > (uint32_t)(size - offset)) break;
        const int type = (data[offset] >> 1) & 0x3f;
        if (type < 32) return type;
        offset += (int)length;
    }
    return -1;
}

bool d2s_mkv_seek_video(D2SMkv *mkv, double position) {
    mkv->await_keyframe = true;
    mkv->skip_rasl = false;
    return d2s_mkv_seek_demuxer(mkv->video, position);
}

CMSampleBufferRef d2s_mkv_next_video(D2SMkv *mkv, bool *failed) {
    *failed = false;
    AVPacket *packet = mkv->video_packet;
    for (;;) {
        av_packet_unref(packet);
        const int status = av_read_frame(mkv->video, packet);
        if (status < 0) {
            *failed = status != AVERROR_EOF;
            return NULL;
        }
        if (packet->stream_index != mkv->video_stream || packet->size <= 0) continue;
        const bool keyframe = (packet->flags & AV_PKT_FLAG_KEY) != 0;
        const int type = mkv->is_hevc
            ? d2s_mkv_hevc_picture_type(mkv, packet->data, packet->size) : -1;
        if (mkv->await_keyframe) {
            if (!keyframe) continue;
            mkv->await_keyframe = false;
            mkv->skip_rasl = type == 21;  // CRA_NUT
        } else if (mkv->skip_rasl) {
            if (type == 8 || type == 9) continue;  // RASL
            if (type >= 0 && type <= 5) mkv->skip_rasl = false;
        }
        const int64_t timestamp = packet->pts != AV_NOPTS_VALUE ? packet->pts : packet->dts;
        if (timestamp == AV_NOPTS_VALUE) continue;

        CMBlockBufferRef block = NULL;
        const size_t size = (size_t)packet->size;
        if (CMBlockBufferCreateWithMemoryBlock(
                kCFAllocatorDefault, NULL, size, kCFAllocatorDefault, NULL, 0, size,
                kCMBlockBufferAssureMemoryNowFlag, &block) != noErr ||
            CMBlockBufferReplaceDataBytes(packet->data, block, 0, size) != noErr) {
            if (block != NULL) CFRelease(block);
            *failed = true;
            return NULL;
        }
        CMSampleTimingInfo timing = {
            kCMTimeInvalid,
            CMTimeMakeWithSeconds(
                d2s_mkv_seconds(mkv->video, mkv->video_stream, timestamp), 90000),
            kCMTimeInvalid,
        };
        CMSampleBufferRef sample = NULL;
        const OSStatus created = CMSampleBufferCreateReady(
            kCFAllocatorDefault, block, mkv->video_format, 1, 1, &timing, 1, &size, &sample);
        CFRelease(block);
        if (created != noErr) {
            *failed = true;
            return NULL;
        }
        return sample;
    }
}

static CMSampleBufferRef d2s_mkv_audio_sample(D2SMkv *mkv, const float *samples,
                                              int count, int64_t first_sample) {
    const size_t bytes = (size_t)count * kAudioChannels * sizeof(float);
    CMBlockBufferRef block = NULL;
    if (CMBlockBufferCreateWithMemoryBlock(
            kCFAllocatorDefault, NULL, bytes, kCFAllocatorDefault, NULL, 0, bytes,
            kCMBlockBufferAssureMemoryNowFlag, &block) != noErr ||
        CMBlockBufferReplaceDataBytes(samples, block, 0, bytes) != noErr) {
        if (block != NULL) CFRelease(block);
        return NULL;
    }
    CMSampleBufferRef sample = NULL;
    CMAudioSampleBufferCreateReadyWithPacketDescriptions(
        kCFAllocatorDefault, block, mkv->audio_format, count,
        CMTimeMake(first_sample, kAudioRate), NULL, &sample);
    CFRelease(block);
    return sample;
}

// Runs on audio_queue. Returns the next stereo PCM chunk, or NULL at the end.
static CMSampleBufferRef d2s_mkv_next_audio(D2SMkv *mkv) {
    while (!mkv->audio_eof) {
        const int received = avcodec_receive_frame(mkv->audio_decoder, mkv->audio_frame);
        if (received == AVERROR(EAGAIN)) {
            av_packet_unref(mkv->audio_packet);
            if (av_read_frame(mkv->audio, mkv->audio_packet) < 0) {
                avcodec_send_packet(mkv->audio_decoder, NULL);
            } else if (mkv->audio_packet->stream_index == mkv->audio_stream) {
                avcodec_send_packet(mkv->audio_decoder, mkv->audio_packet);
            }
            continue;
        }
        if (received < 0) {
            mkv->audio_eof = true;
            break;
        }
        AVFrame *frame = mkv->audio_frame;
        const int capacity = swr_get_out_samples(mkv->resampler, frame->nb_samples);
        float *output = (float *)malloc((size_t)capacity * kAudioChannels * sizeof(float));
        if (output == NULL) break;
        uint8_t *planes[1] = {(uint8_t *)output};
        const int count = swr_convert(mkv->resampler, planes, capacity,
                                      (const uint8_t **)frame->extended_data, frame->nb_samples);
        int skip = 0;
        if (!mkv->audio_started && frame->best_effort_timestamp != AV_NOPTS_VALUE) {
            // Later chunks are counted on from the first, so timestamp jitter
            // cannot open gaps between them.
            const double first = d2s_mkv_seconds(
                mkv->audio, mkv->audio_stream, frame->best_effort_timestamp);
            mkv->audio_next_sample = llround(first * kAudioRate);
            const int64_t target = llround(mkv->audio_target * kAudioRate);
            if (mkv->audio_next_sample + count <= target) {
                free(output);
                av_frame_unref(frame);
                continue;  // still before the seek target
            }
            skip = target > mkv->audio_next_sample ? (int)(target - mkv->audio_next_sample) : 0;
            mkv->audio_next_sample += skip;
        }
        av_frame_unref(frame);
        if (count <= skip) {
            free(output);
            continue;
        }
        mkv->audio_started = true;
        CMSampleBufferRef sample = d2s_mkv_audio_sample(
            mkv, output + (size_t)skip * kAudioChannels, count - skip, mkv->audio_next_sample);
        mkv->audio_next_sample += count - skip;
        free(output);
        return sample;
    }
    return NULL;
}

// Runs on audio_queue: drop queued audio and continue from `position`.
static void d2s_mkv_reset_audio(D2SMkv *mkv, double position) {
    [mkv->renderer flush];
    d2s_mkv_seek_demuxer(mkv->audio, position);
    avcodec_flush_buffers(mkv->audio_decoder);
    swr_init(mkv->resampler);
    mkv->audio_target = position;
    mkv->audio_started = false;
    mkv->audio_eof = false;
}

static void d2s_mkv_feed_audio(D2SMkv *mkv) {
    [mkv->renderer requestMediaDataWhenReadyOnQueue:mkv->audio_queue usingBlock:^{
        while (mkv->renderer.readyForMoreMediaData) {
            @autoreleasepool {
                CMSampleBufferRef sample = d2s_mkv_next_audio(mkv);
                if (sample == NULL) {
                    [mkv->renderer stopRequestingMediaData];
                    return;
                }
                [mkv->renderer enqueueSampleBuffer:sample];
                CFRelease(sample);
            }
        }
    }];
}

void d2s_mkv_seek_clock(D2SMkv *mkv, double position) {
    [mkv->synchronizer setRate:0.0f time:CMTimeMakeWithSeconds(position, 90000)];
    if (mkv->renderer != nil) {
        [mkv->renderer stopRequestingMediaData];
        dispatch_sync(mkv->audio_queue, ^{ d2s_mkv_reset_audio(mkv, position); });
        d2s_mkv_feed_audio(mkv);
    }
    [mkv->synchronizer setRate:mkv->rate time:CMTimeMakeWithSeconds(position, 90000)];
}

void d2s_mkv_set_playing(D2SMkv *mkv, bool playing) {
    mkv->rate = playing ? 1.0f : 0.0f;
    mkv->synchronizer.rate = mkv->rate;
}

double d2s_mkv_time(const D2SMkv *mkv) {
    const CMTime time = mkv->synchronizer.currentTime;
    return CMTIME_IS_NUMERIC(time) ? fmax(0.0, CMTimeGetSeconds(time)) : 0.0;
}

float d2s_mkv_rate(const D2SMkv *mkv) { return mkv->rate; }

void d2s_mkv_set_volume(D2SMkv *mkv, float volume, bool muted) {
    mkv->renderer.volume = volume;
    mkv->renderer.muted = muted;
}

bool d2s_mkv_has_audio(const D2SMkv *mkv) { return mkv->renderer != nil; }

double d2s_mkv_duration(const D2SMkv *mkv) { return mkv->duration; }

int d2s_mkv_reorder_depth(const D2SMkv *mkv) {
    const int delay = mkv->video->streams[mkv->video_stream]->codecpar->video_delay;
    return delay < 4 ? 4 : (delay > 16 ? 16 : delay);
}

// Audio is optional: any failure here leaves a silent player with a clock.
static void d2s_mkv_open_audio(D2SMkv *mkv, const char *path) {
    mkv->audio = d2s_mkv_demuxer(path, AVMEDIA_TYPE_AUDIO, &mkv->audio_stream);
    if (mkv->audio == NULL || mkv->audio_stream < 0) return;
    const AVCodecParameters *parameters = mkv->audio->streams[mkv->audio_stream]->codecpar;
    const AVCodec *codec = avcodec_find_decoder(parameters->codec_id);
    if (codec == NULL) return;
    mkv->audio_decoder = avcodec_alloc_context3(codec);
    if (mkv->audio_decoder == NULL ||
        avcodec_parameters_to_context(mkv->audio_decoder, parameters) < 0 ||
        avcodec_open2(mkv->audio_decoder, codec, NULL) < 0) {
        return;
    }
    const AVChannelLayout stereo = AV_CHANNEL_LAYOUT_STEREO;
    if (swr_alloc_set_opts2(&mkv->resampler, &stereo, AV_SAMPLE_FMT_FLT, kAudioRate,
                            &mkv->audio_decoder->ch_layout, mkv->audio_decoder->sample_fmt,
                            mkv->audio_decoder->sample_rate, 0, NULL) < 0 ||
        swr_init(mkv->resampler) < 0) {
        return;
    }
    AudioStreamBasicDescription description = {0};
    description.mSampleRate = kAudioRate;
    description.mFormatID = kAudioFormatLinearPCM;
    description.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    description.mChannelsPerFrame = kAudioChannels;
    description.mBitsPerChannel = 32;
    description.mFramesPerPacket = 1;
    description.mBytesPerFrame = kAudioChannels * sizeof(float);
    description.mBytesPerPacket = description.mBytesPerFrame;
    if (CMAudioFormatDescriptionCreate(kCFAllocatorDefault, &description, 0, NULL, 0, NULL,
                                       NULL, &mkv->audio_format) != noErr) {
        return;
    }
    mkv->audio_frame = av_frame_alloc();
    mkv->audio_packet = av_packet_alloc();
    mkv->audio_queue = dispatch_queue_create(
        "com.desktop2stereo.media.mkv-audio", DISPATCH_QUEUE_SERIAL);
    mkv->renderer = [[AVSampleBufferAudioRenderer alloc] init];
    [mkv->synchronizer addRenderer:mkv->renderer];
    // An output device change discards queued audio: refill from the clock.
    mkv->flush_observer = [[NSNotificationCenter defaultCenter]
        addObserverForName:AVSampleBufferAudioRendererWasFlushedAutomaticallyNotification
                    object:mkv->renderer
                     queue:nil
                usingBlock:^(NSNotification *note) {
        (void)note;
        // close() removes this observer, then drains audio_queue.
        dispatch_async(mkv->audio_queue, ^{
            [mkv->renderer stopRequestingMediaData];
            d2s_mkv_reset_audio(mkv, d2s_mkv_time(mkv));
            d2s_mkv_feed_audio(mkv);
        });
    }];
}

D2SMkv *d2s_mkv_open(const char *path, bool audio_enabled, char *error, size_t capacity) {
    D2SMkv *mkv = (D2SMkv *)calloc(1, sizeof(D2SMkv));
    if (mkv == NULL) return NULL;
    av_log_set_level(AV_LOG_ERROR);
    mkv->video = d2s_mkv_demuxer(path, AVMEDIA_TYPE_VIDEO, &mkv->video_stream);
    if (mkv->video == NULL || mkv->video_stream < 0) {
        d2s_mkv_error(error, capacity, "MKV file has no readable video track");
        d2s_mkv_close(mkv);
        return NULL;
    }
    if (!d2s_mkv_create_video_format(mkv, error, capacity)) {
        d2s_mkv_close(mkv);
        return NULL;
    }
    mkv->video_packet = av_packet_alloc();
    mkv->await_keyframe = true;
    mkv->duration = mkv->video->duration == AV_NOPTS_VALUE
        ? 0.0 : (double)mkv->video->duration / AV_TIME_BASE;
    mkv->synchronizer = [[AVSampleBufferRenderSynchronizer alloc] init];
    if (@available(macOS 11.3, *)) {
        // Video is selected from this clock, so it must not stall on audio.
        mkv->synchronizer.delaysRateChangeUntilHasSufficientMediaData = NO;
    }
    if (audio_enabled) d2s_mkv_open_audio(mkv, path);
    return mkv;
}

void d2s_mkv_close(D2SMkv *mkv) {
    if (mkv == NULL) return;
    mkv->synchronizer.rate = 0.0f;
    if (mkv->flush_observer != nil) {
        [[NSNotificationCenter defaultCenter] removeObserver:mkv->flush_observer];
    }
    if (mkv->renderer != nil) {
        [mkv->renderer stopRequestingMediaData];
        dispatch_sync(mkv->audio_queue, ^{ [mkv->renderer flush]; });
    }
    mkv->flush_observer = nil;
    mkv->renderer = nil;
    mkv->synchronizer = nil;
    mkv->audio_queue = nil;
    if (mkv->video_format != NULL) CFRelease(mkv->video_format);
    if (mkv->audio_format != NULL) CFRelease(mkv->audio_format);
    av_packet_free(&mkv->video_packet);
    av_packet_free(&mkv->audio_packet);
    av_frame_free(&mkv->audio_frame);
    swr_free(&mkv->resampler);
    avcodec_free_context(&mkv->audio_decoder);
    avformat_close_input(&mkv->video);
    avformat_close_input(&mkv->audio);
    free(mkv);
}
