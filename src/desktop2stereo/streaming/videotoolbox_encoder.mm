#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreVideo/CVMetalTextureCache.h>
#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

// One picture being encoded, one waiting for it and one being drawn.
static const int D2SPooledFrames = 3;

struct D2SVideoToolboxEncoder {
  CFTypeRef device = nullptr;
  CFTypeRef source_buffer = nullptr;
  CFTypeRef command_queue = nullptr;
  CFTypeRef resize_pipeline = nullptr;
  CVPixelBufferPoolRef pixel_pool = nullptr;
  CVMetalTextureCacheRef texture_cache = nullptr;
  VTCompressionSessionRef session = nullptr;
  int width = 0;
  int height = 0;
  int source_width = 0;
  int source_height = 0;
  int fps = 0;
  bool hevc = false;
  std::mutex mutex;
  std::condition_variable completed;
  bool waiting = false;
  bool failed = false;
  bool ready = false;
  bool keyframe = false;
  int64_t active_frame_index = 0;
  std::vector<uint8_t> bytes;
  std::string error;
};

struct D2SResizeParams {
  uint32_t source_width;
  uint32_t source_height;
  uint32_t target_width;
  uint32_t target_height;
  uint32_t region_count;
  uint32_t source_bgra;
  uint32_t regions[16];
};

static NSString *const D2SResizeMetalSource = @"\
#include <metal_stdlib>\n\
using namespace metal;\n\
struct ResizeParams { uint sw; uint sh; uint dw; uint dh; uint count; uint source_bgra; uint regions[16]; };\n\
static float3 d2s_fit(device const uchar4 *source, constant ResizeParams& p, uint2 gid) {\n\
  for (uint region = 0; region < p.count; ++region) {\n\
    constant uint *r = p.regions + region * 8;\n\
    if (gid.x < r[4] || gid.y < r[5] || gid.x >= r[6] || gid.y >= r[7]) continue;\n\
    uint2 low = uint2(r[0], r[1]); uint2 high = uint2(r[2], r[3]) - 1u;\n\
    uint2 src_size = high + 1u - low; uint2 dst_size = uint2(r[6] - r[4], r[7] - r[5]);\n\
    uint2 offset = gid - uint2(r[4], r[5]);\n\
    float4 color;\n\
    if (all(src_size == dst_size)) {\n\
      uint2 at = low + offset;\n\
      color = float4(source[at.y * p.sw + at.x]);\n\
    } else {\n\
      float2 coord = float2(low) + (float2(offset) + 0.5f) / float2(dst_size) * float2(src_size) - 0.5f;\n\
      coord = clamp(coord, float2(low), float2(high));\n\
      uint2 p0 = uint2(coord); uint2 p1 = min(p0 + 1u, high);\n\
      float2 f = coord - float2(p0);\n\
      color = mix(mix(float4(source[p0.y * p.sw + p0.x]), float4(source[p0.y * p.sw + p1.x]), f.x),\n\
                  mix(float4(source[p1.y * p.sw + p0.x]), float4(source[p1.y * p.sw + p1.x]), f.x), f.y);\n\
    }\n\
    return (p.source_bgra != 0 ? color.bgr : color.rgb) / 255.0f;\n\
  }\n\
  return float3(0.0f);\n\
}\n\
// One thread per 2x2 block: BT.709 limited range, which VideoToolbox also\n\
// picked for BGRA input, without its extra conversion pass before encoding.\n\
kernel void d2s_fit_nv12(device const uchar4 *source [[buffer(0)]],\n\
                         constant ResizeParams& p [[buffer(1)]],\n\
                         texture2d<float, access::write> luma [[texture(0)]],\n\
                         texture2d<float, access::write> chroma [[texture(1)]],\n\
                         uint2 gid [[thread_position_in_grid]]) {\n\
  const float3 weights = float3(0.2126f, 0.7152f, 0.0722f);\n\
  float3 sum = float3(0.0f);\n\
  for (uint i = 0; i < 4; ++i) {\n\
    uint2 at = gid * 2u + uint2(i & 1u, i >> 1u);\n\
    float3 rgb = d2s_fit(source, p, at);\n\
    luma.write(float4((16.0f + 219.0f * dot(rgb, weights)) / 255.0f, 0.0f, 0.0f, 1.0f), at);\n\
    if (i % 2 == 0) sum += rgb;  // 4:2:0 chroma sits on the left column\n\
  }\n\
  sum *= 0.5f;\n\
  float y = dot(sum, weights);\n\
  float2 uv = float2((sum.b - y) / 1.8556f, (sum.r - y) / 1.5748f);\n\
  chroma.write(float4((128.0f + 224.0f * uv) / 255.0f, 0.0f, 1.0f), gid);\n\
}\n\
";

struct D2SFrameContext {
  D2SVideoToolboxEncoder *owner;
  CVPixelBufferRef pixel_buffer;
  int64_t frame_index;
};

static void d2s_set_error(char *buffer, size_t capacity, const std::string &error) {
  if (!buffer || capacity == 0) return;
  std::strncpy(buffer, error.c_str(), capacity - 1);
  buffer[capacity - 1] = '\0';
}

static void d2s_append_start_code(std::vector<uint8_t> &out,
                                  const uint8_t *data, size_t size) {
  static constexpr uint8_t start_code[] = {0, 0, 0, 1};
  out.insert(out.end(), start_code, start_code + sizeof(start_code));
  out.insert(out.end(), data, data + size);
}

static bool d2s_append_parameter_sets(CMFormatDescriptionRef format,
                                      bool hevc,
                                      std::vector<uint8_t> &out,
                                      int *nal_length_size) {
  size_t count = 0;
  int header_length = 0;
  OSStatus status = noErr;
  if (hevc) {
    const uint8_t *parameter_set = nullptr;
    size_t parameter_size = 0;
    status = CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
        format, 0, &parameter_set, &parameter_size, &count, &header_length);
    if (status != noErr) return false;
    for (size_t index = 0; index < count; ++index) {
      status = CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
          format, index, &parameter_set, &parameter_size, nullptr, nullptr);
      if (status != noErr) return false;
      d2s_append_start_code(out, parameter_set, parameter_size);
    }
  } else {
    const uint8_t *parameter_set = nullptr;
    size_t parameter_size = 0;
    status = CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
        format, 0, &parameter_set, &parameter_size, &count, &header_length);
    if (status != noErr) return false;
    for (size_t index = 0; index < count; ++index) {
      status = CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
          format, index, &parameter_set, &parameter_size, nullptr, nullptr);
      if (status != noErr) return false;
      d2s_append_start_code(out, parameter_set, parameter_size);
    }
  }
  *nal_length_size = header_length;
  return header_length > 0 && header_length <= 4;
}

static bool d2s_append_annex_b(CMBlockBufferRef block,
                               CMFormatDescriptionRef format,
                               bool hevc, bool keyframe,
                               std::vector<uint8_t> &out) {
  const size_t total = CMBlockBufferGetDataLength(block);
  if (total == 0) return false;
  std::vector<uint8_t> data(total);
  if (CMBlockBufferCopyDataBytes(block, 0, total, data.data()) != noErr) return false;

  int nal_length_size = 0;
  if (keyframe && !d2s_append_parameter_sets(format, hevc, out, &nal_length_size)) {
    return false;
  }
  if (nal_length_size == 0) {
    const uint8_t *parameter_set = nullptr;
    size_t parameter_size = 0;
    size_t count = 0;
    int header_length = 0;
    if (hevc) {
      CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
          format, 0, &parameter_set, &parameter_size, &count, &header_length);
    } else {
      CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
          format, 0, &parameter_set, &parameter_size, &count, &header_length);
    }
    nal_length_size = header_length;
  }
  if (nal_length_size < 1 || nal_length_size > 4) return false;
  size_t offset = 0;
  while (offset + static_cast<size_t>(nal_length_size) <= total) {
    uint32_t length = 0;
    for (int byte = 0; byte < nal_length_size; ++byte) {
      length = (length << 8) | data[offset + byte];
    }
    offset += static_cast<size_t>(nal_length_size);
    if (length == 0 || length > total - offset) return false;
    d2s_append_start_code(out, data.data() + offset, length);
    offset += length;
  }
  return offset == total;
}

static void d2s_output_callback(void *, void *source_frame_refcon, OSStatus status,
                                VTEncodeInfoFlags, CMSampleBufferRef sample) {
  auto *frame = static_cast<D2SFrameContext *>(source_frame_refcon);
  auto *owner = frame->owner;
  const int64_t frame_index = frame->frame_index;
  std::vector<uint8_t> encoded;
  bool keyframe = false;
  std::string error;
  if (status != noErr) {
    error = "VideoToolbox encoding failed (" + std::to_string(status) + ")";
  } else if (sample && CMSampleBufferDataIsReady(sample)) {
    CFArrayRef attachments = CMSampleBufferGetSampleAttachmentsArray(sample, false);
    if (attachments && CFArrayGetCount(attachments) > 0) {
      auto *attachment = (CFDictionaryRef)CFArrayGetValueAtIndex(attachments, 0);
      keyframe = !CFDictionaryContainsKey(attachment, kCMSampleAttachmentKey_NotSync);
    }
    auto block = CMSampleBufferGetDataBuffer(sample);
    auto format = CMSampleBufferGetFormatDescription(sample);
    if (!block || !format ||
        !d2s_append_annex_b(block, format, owner->hevc, keyframe, encoded)) {
      error = "VideoToolbox returned an invalid compressed access unit";
    }
  } else {
    error = "VideoToolbox returned an empty compressed frame";
  }
  // Return the pooled pixel buffer before waking the caller: the pool is
  // capped, so its next frame must not race this release.
  CVPixelBufferRelease(frame->pixel_buffer);
  delete frame;
  {
    std::lock_guard<std::mutex> guard(owner->mutex);
    if (owner->waiting && owner->active_frame_index == frame_index) {
      owner->bytes = std::move(encoded);
      owner->error = std::move(error);
      owner->keyframe = keyframe;
      owner->ready = true;
    }
  }
  owner->completed.notify_one();
}

static void d2s_release_encoder_resources(D2SVideoToolboxEncoder *encoder) {
  if (encoder->session) {
    VTCompressionSessionCompleteFrames(encoder->session, kCMTimeInvalid);
    VTCompressionSessionInvalidate(encoder->session);
    CFRelease(encoder->session);
    encoder->session = nullptr;
  }
  if (encoder->pixel_pool) {
    CFRelease(encoder->pixel_pool);
    encoder->pixel_pool = nullptr;
  }
  if (encoder->texture_cache) {
    CFRelease(encoder->texture_cache);
    encoder->texture_cache = nullptr;
  }
  if (encoder->source_buffer) {
    CFRelease(encoder->source_buffer);
    encoder->source_buffer = nullptr;
  }
  if (encoder->command_queue) {
    CFRelease(encoder->command_queue);
    encoder->command_queue = nullptr;
  }
  if (encoder->resize_pipeline) {
    CFRelease(encoder->resize_pipeline);
    encoder->resize_pipeline = nullptr;
  }
  if (encoder->device) {
    CFRelease(encoder->device);
    encoder->device = nullptr;
  }
}

extern "C" {

void *d2s_videotoolbox_create(int width, int height, int fps, int bitrate,
                             int hevc, char *error, size_t error_capacity) {
  if (width < 2 || height < 2 || (width & 1) || (height & 1) ||
      width > 8192 || height > 8192 || fps < 1 || fps > 240 ||
      bitrate < 64000 || (hevc != 0 && hevc != 1)) {
    d2s_set_error(error, error_capacity, "Invalid VideoToolbox encoder settings");
    return nullptr;
  }
  auto *encoder = new D2SVideoToolboxEncoder();
  encoder->width = width;
  encoder->height = height;
  encoder->fps = fps;
  encoder->hevc = hevc != 0;
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      d2s_set_error(error, error_capacity, "Metal is unavailable on this Mac");
      delete encoder;
      return nullptr;
    }
    encoder->device = CFRetain((__bridge CFTypeRef)device);
    id<MTLCommandQueue> queue = [device newCommandQueue];
    NSError *metal_error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:D2SResizeMetalSource
                                                  options:nil error:&metal_error];
    id<MTLFunction> function = [library newFunctionWithName:@"d2s_fit_nv12"];
    id<MTLComputePipelineState> pipeline = function
        ? [device newComputePipelineStateWithFunction:function error:&metal_error]
        : nil;
    if (!queue || !pipeline) {
      d2s_set_error(error, error_capacity,
          "Could not initialize the Metal stereo-fit pipeline: " +
          std::string(metal_error.localizedDescription.UTF8String ?: "unknown Metal error"));
      d2s_release_encoder_resources(encoder);
      delete encoder;
      return nullptr;
    }
    encoder->command_queue = CFRetain((__bridge CFTypeRef)queue);
    encoder->resize_pipeline = CFRetain((__bridge CFTypeRef)pipeline);

    NSDictionary *pixel_attributes = @{
      (__bridge NSString *)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
      (__bridge NSString *)kCVPixelBufferWidthKey: @(width),
      (__bridge NSString *)kCVPixelBufferHeightKey: @(height),
      (__bridge NSString *)kCVPixelBufferMetalCompatibilityKey: @YES,
      (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
    };
    NSDictionary *pool_attributes = @{
      (__bridge NSString *)kCVPixelBufferPoolMinimumBufferCountKey: @(D2SPooledFrames),
    };
    OSStatus status = CVPixelBufferPoolCreate(
        kCFAllocatorDefault, (__bridge CFDictionaryRef)pool_attributes,
        (__bridge CFDictionaryRef)pixel_attributes, &encoder->pixel_pool);
    if (status == kCVReturnSuccess) {
      status = CVMetalTextureCacheCreate(
          kCFAllocatorDefault, nullptr, device, nullptr, &encoder->texture_cache);
    }
    if (status != kCVReturnSuccess || !encoder->pixel_pool || !encoder->texture_cache) {
      d2s_set_error(error, error_capacity,
          "Could not create Metal-compatible CoreVideo encoder buffers (" +
          std::to_string(status) + ")");
      d2s_release_encoder_resources(encoder);
      delete encoder;
      return nullptr;
    }

    NSDictionary *specification = @{
      (__bridge NSString *)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: @YES,
    };
    OSStatus session_status = VTCompressionSessionCreate(
        kCFAllocatorDefault, width, height,
        hevc ? kCMVideoCodecType_HEVC : kCMVideoCodecType_H264,
        (__bridge CFDictionaryRef)specification,
        (__bridge CFDictionaryRef)pixel_attributes,
        nullptr, d2s_output_callback, encoder, &encoder->session);
    if (session_status != noErr || !encoder->session) {
      d2s_set_error(error, error_capacity,
          "Hardware VideoToolbox encoder is unavailable (" +
          std::to_string(session_status) + ")");
      d2s_release_encoder_resources(encoder);
      delete encoder;
      return nullptr;
    }
    VTSessionSetProperty(encoder->session, kVTCompressionPropertyKey_RealTime, kCFBooleanTrue);
    VTSessionSetProperty(encoder->session, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse);
    VTSessionSetProperty(encoder->session, kVTCompressionPropertyKey_ExpectedFrameRate,
                         (__bridge CFNumberRef)@(fps));
    VTSessionSetProperty(encoder->session, kVTCompressionPropertyKey_AverageBitRate,
                         (__bridge CFNumberRef)@(bitrate));
    VTSessionSetProperty(encoder->session, kVTCompressionPropertyKey_MaxKeyFrameInterval,
                         (__bridge CFNumberRef)@(fps * 2));
    VTSessionSetProperty(encoder->session, kVTCompressionPropertyKey_ProfileLevel,
        hevc ? kVTProfileLevel_HEVC_Main_AutoLevel : kVTProfileLevel_H264_High_AutoLevel);
    session_status = VTCompressionSessionPrepareToEncodeFrames(encoder->session);
    if (session_status != noErr) {
      d2s_set_error(error, error_capacity,
          "VideoToolbox could not prepare the hardware encoder (" +
          std::to_string(session_status) + ")");
      d2s_release_encoder_resources(encoder);
      delete encoder;
      return nullptr;
    }
  }
  return encoder;
}

void *d2s_videotoolbox_source_buffer(void *handle, int width, int height,
                                    char *error, size_t error_capacity) {
  auto *encoder = static_cast<D2SVideoToolboxEncoder *>(handle);
  if (!encoder || width < 1 || height < 1 ||
      static_cast<uint64_t>(width) * height > 268435456ULL) {
    d2s_set_error(error, error_capacity, "Invalid native Metal source frame dimensions");
    return nullptr;
  }
  if (!encoder->source_buffer || encoder->source_width != width || encoder->source_height != height) {
    if (encoder->source_buffer) CFRelease(encoder->source_buffer);
    id<MTLDevice> device = (__bridge id<MTLDevice>)encoder->device;
    id<MTLBuffer> buffer = [device newBufferWithLength:(NSUInteger)width * height * 4
                                               options:MTLResourceStorageModeShared];
    if (!buffer) {
      encoder->source_buffer = nullptr;
      d2s_set_error(error, error_capacity, "Could not allocate the native Metal source buffer");
      return nullptr;
    }
    encoder->source_buffer = CFRetain((__bridge CFTypeRef)buffer);
    encoder->source_width = width;
    encoder->source_height = height;
  }
  return (__bridge void *)(__bridge id<MTLBuffer>)encoder->source_buffer;
}

// Draw the source buffer into a pooled NV12 picture. The caller owns the result
// and passes it to d2s_videotoolbox_encode_picture or d2s_videotoolbox_release_picture.
void *d2s_videotoolbox_draw_picture(void *handle, int region_count, int source_bgra,
                                    const int32_t *regions, char *error, size_t error_capacity) {
  auto *encoder = static_cast<D2SVideoToolboxEncoder *>(handle);
  if (!encoder || !regions || region_count < 1 || region_count > 2 || !encoder->source_buffer) {
    d2s_set_error(error, error_capacity, "Invalid VideoToolbox picture request");
    return nullptr;
  }
  for (int region = 0; region < region_count; ++region) {
    const int32_t *r = regions + region * 8;
    if (r[0] < 0 || r[1] < 0 || r[2] <= r[0] || r[3] <= r[1] ||
        r[2] > encoder->source_width || r[3] > encoder->source_height ||
        r[4] < 0 || r[5] < 0 || r[6] <= r[4] || r[7] <= r[5] ||
        r[6] > encoder->width || r[7] > encoder->height) {
      d2s_set_error(error, error_capacity, "Invalid stereo fit region");
      return nullptr;
    }
  }

  CVPixelBufferRef pixel_buffer = nullptr;
  NSDictionary *auxiliary_attributes = @{
    (__bridge NSString *)kCVPixelBufferPoolAllocationThresholdKey: @(D2SPooledFrames),
  };
  OSStatus status = CVPixelBufferPoolCreatePixelBufferWithAuxAttributes(
      kCFAllocatorDefault, encoder->pixel_pool,
      (__bridge CFDictionaryRef)auxiliary_attributes, &pixel_buffer);
  if (status != kCVReturnSuccess || !pixel_buffer) {
    d2s_set_error(error, error_capacity,
        "Could not acquire a pooled CoreVideo frame (" + std::to_string(status) + ")");
    return nullptr;
  }

  @autoreleasepool {
    CVMetalTextureRef planes[2] = {nullptr, nullptr};
    for (int plane = 0; plane < 2 && status == kCVReturnSuccess; ++plane) {
      status = CVMetalTextureCacheCreateTextureFromImage(
          kCFAllocatorDefault, encoder->texture_cache, pixel_buffer, nullptr,
          plane ? MTLPixelFormatRG8Unorm : MTLPixelFormatR8Unorm,
          encoder->width >> plane, encoder->height >> plane, plane, &planes[plane]);
    }
    id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)encoder->command_queue;
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)encoder->resize_pipeline;
    id<MTLCommandBuffer> command = status == kCVReturnSuccess ? [queue commandBuffer] : nil;
    id<MTLComputeCommandEncoder> compute = [command computeCommandEncoder];
    if (compute) {
      D2SResizeParams params{};
      params.source_width = encoder->source_width;
      params.source_height = encoder->source_height;
      params.target_width = encoder->width;
      params.target_height = encoder->height;
      params.region_count = static_cast<uint32_t>(region_count);
      params.source_bgra = source_bgra ? 1u : 0u;
      for (int i = 0; i < region_count * 8; ++i) {
        params.regions[i] = static_cast<uint32_t>(regions[i]);
      }
      [compute setComputePipelineState:pipeline];
      [compute setBuffer:(__bridge id<MTLBuffer>)encoder->source_buffer offset:0 atIndex:0];
      [compute setTexture:CVMetalTextureGetTexture(planes[0]) atIndex:0];
      [compute setTexture:CVMetalTextureGetTexture(planes[1]) atIndex:1];
      [compute setBytes:&params length:sizeof(params) atIndex:1];
      const NSUInteger tw = std::min<NSUInteger>(16, pipeline.maxTotalThreadsPerThreadgroup);
      const NSUInteger th = std::min<NSUInteger>(
          16, std::max<NSUInteger>(1, pipeline.maxTotalThreadsPerThreadgroup / tw));
      [compute dispatchThreads:MTLSizeMake(encoder->width / 2, encoder->height / 2, 1)
          threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
      [compute endEncoding];
      [command commit];
      [command waitUntilCompleted];
    }
    for (CVMetalTextureRef plane : planes) {
      if (plane) CFRelease(plane);
    }
    if (!compute || command.status != MTLCommandBufferStatusCompleted) {
      CVPixelBufferRelease(pixel_buffer);
      d2s_set_error(error, error_capacity, "Metal could not fit the stereo frame to the negotiated size");
      return nullptr;
    }
  }
  return pixel_buffer;
}

void d2s_videotoolbox_release_picture(void *picture) {
  CVPixelBufferRelease(static_cast<CVPixelBufferRef>(picture));
}

// Encode and release a drawn picture. May run while the next one is drawn.
int d2s_videotoolbox_encode_picture(void *handle, void *picture, int64_t frame_index,
                                    int force_keyframe, const uint8_t **output,
                                    size_t *output_size, int *is_keyframe,
                                    char *error, size_t error_capacity) {
  auto *encoder = static_cast<D2SVideoToolboxEncoder *>(handle);
  auto pixel_buffer = static_cast<CVPixelBufferRef>(picture);
  if (!encoder || !pixel_buffer || !output || !output_size || !is_keyframe) {
    CVPixelBufferRelease(pixel_buffer);
    d2s_set_error(error, error_capacity, "Invalid VideoToolbox encode request");
    return -1;
  }
  {
    std::lock_guard<std::mutex> guard(encoder->mutex);
    if (encoder->failed || encoder->waiting) {
      CVPixelBufferRelease(pixel_buffer);
      d2s_set_error(error, error_capacity, encoder->failed
          ? "VideoToolbox encoder failed and must reconnect"
          : "VideoToolbox encoder is already processing a frame");
      return -1;
    }
    encoder->waiting = true;
    encoder->ready = false;
    encoder->active_frame_index = frame_index;
    encoder->bytes.clear();
    encoder->error.clear();
  }

  auto *frame = new D2SFrameContext{encoder, pixel_buffer, frame_index};
  CFMutableDictionaryRef properties = nullptr;
  if (force_keyframe) {
    properties = CFDictionaryCreateMutable(kCFAllocatorDefault, 1,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    if (properties) {
      CFDictionarySetValue(properties, kVTEncodeFrameOptionKey_ForceKeyFrame, kCFBooleanTrue);
    }
  }
  VTEncodeInfoFlags flags = 0;
  OSStatus status = VTCompressionSessionEncodeFrame(
      encoder->session, pixel_buffer, CMTimeMake(frame_index, encoder->fps),
      CMTimeMake(1, encoder->fps), properties, frame, &flags);
  if (properties) CFRelease(properties);
  if (status != noErr) {
    CVPixelBufferRelease(pixel_buffer);
    delete frame;
    std::lock_guard<std::mutex> guard(encoder->mutex);
    encoder->waiting = false;
    d2s_set_error(error, error_capacity,
        "VideoToolbox rejected the frame (" + std::to_string(status) + ")");
    return -1;
  }

  std::unique_lock<std::mutex> lock(encoder->mutex);
  if (!encoder->completed.wait_for(lock, std::chrono::seconds(2),
                                   [&] { return encoder->ready; })) {
    encoder->waiting = false;
    encoder->failed = true;
    d2s_set_error(error, error_capacity, "VideoToolbox frame encoding timed out; reconnect to restart it");
    return -1;
  }
  encoder->waiting = false;
  if (!encoder->error.empty()) {
    d2s_set_error(error, error_capacity, encoder->error);
    return -1;
  }
  *output = encoder->bytes.data();
  *output_size = encoder->bytes.size();
  *is_keyframe = encoder->keyframe ? 1 : 0;
  return 0;
}

void d2s_videotoolbox_destroy(void *handle) {
  auto *encoder = static_cast<D2SVideoToolboxEncoder *>(handle);
  if (!encoder) return;
  d2s_release_encoder_resources(encoder);
  delete encoder;
}

}
