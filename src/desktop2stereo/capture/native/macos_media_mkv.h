#ifndef D2S_MACOS_MEDIA_MKV_H
#define D2S_MACOS_MEDIA_MKV_H

// Matroska source for the macOS media player, which AVFoundation cannot read.
// Packets are demuxed on demand with the bundled FFmpeg libraries: compressed
// video goes to the player's VideoToolbox decoder, and audio is decoded here and
// played on a render synchronizer that also serves as the playback clock.

#import <CoreMedia/CoreMedia.h>

#include <stddef.h>

struct D2SMkv;

D2SMkv *d2s_mkv_open(const char *path, bool audio_enabled, char *error, size_t capacity);
void d2s_mkv_close(D2SMkv *mkv);
double d2s_mkv_duration(const D2SMkv *mkv);
// Frames that may be decoded ahead of an earlier-presented one.
int d2s_mkv_reorder_depth(const D2SMkv *mkv);

// Video. Both belong to the player's decode queue (or run while it is drained).
bool d2s_mkv_seek_video(D2SMkv *mkv, double position);
// Returns a retained sample, or NULL at end of file (*failed set on a read error).
CMSampleBufferRef d2s_mkv_next_video(D2SMkv *mkv, bool *failed);

// Clock and audio.
void d2s_mkv_seek_clock(D2SMkv *mkv, double position);
void d2s_mkv_set_playing(D2SMkv *mkv, bool playing);
double d2s_mkv_time(const D2SMkv *mkv);
float d2s_mkv_rate(const D2SMkv *mkv);
void d2s_mkv_set_volume(D2SMkv *mkv, float volume, bool muted);
bool d2s_mkv_has_audio(const D2SMkv *mkv);

#endif
