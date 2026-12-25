# Agent Experience Notes — AMD ROCm GPU zero-copy

Session: get local viewer + OpenXR running on AMD (ROCm) with GPU zero-copy (esp. depth), using `src\python3` as the ROCm env, without breaking the CUDA path.

## Environment facts
- `src\python3` = AMD ROCm env: Python 3.12, torch 2.11.0+rocm7.14.0, migraphx, wc_rocm (WindowsCaptureROCm capture), triton 3.7.1.
- `src\python3_cuda` = CUDA env (torch 2.11+cu128) — used to verify CUDA path unchanged.
- Machine: AMD Radeon RX 9060 XT (primary). NVIDIA RTX 5070 Ti was present but is now disabled. Virtual display adapters exist.
- Monitor on the AMD GPU: D270H (identity `DISPLAY\TUP0270\5&3b49acb3&8&UID4357`, manuf TUP, 1920x1200). Dell U2410(DP) `DELF017` is elsewhere.
- OpenXR runtime registered: Virtual Desktop Streamer (`VirtualDesktopXR (Bundled)`). Headset now connected.
- **MSVC / Windows SDK NOT installed.** This breaks triton: `triton.runtime.build.get_cc()` prefers the ROCm clang-cl, which needs MSVC headers for `stdlib.h` -> every `hip_utils` compile fails. Fix: point `CC` at triton's bundled tcc (`triton/runtime/tcc/tcc.exe`, has its own libc). Verified simple + atomic kernels run.

## Fixes (each committed)
1. **MIGraphX dtype bug**: `DistillPreprocessor.__init__` requires keyword-only `dtype`. MIGraphX provider now passes `dtype=_dtype_from_onnx_name(onnx_path, torch.float16)`; added `ModelOnnxPreprocessor.prepare(rgb, *, height, width)` for the graph-fixed input size.
2. **ROCm backend resolution** (`adapter.py` + `hot_reload.py`): on ROCm the stale `TensorRT: true` setting must NOT select `tensorrt_native` (that import fails and would request a divergent pipeline rebuild). Default is now `migraphx_rocm` on ROCm; explicit `Depth Backend` still respected. CUDA unchanged (verified side-by-side).
3. **Triton tcc** (`triton_runtime.py`): probe sets `CC` to bundled tcc when `find_msvc` finds nothing, so the honest triton probe succeeds and stereo kernels compile without MSVC.
4. **Viewer present path** (`vulkan_local_viewer.py`): `vkMapMemory` already returns a cffi buffer (remove double `ffi.buffer` wrap); convert GPU tensor pixels to bytes; wire `RocmVulkanImageImporter` on ROCm.
5. **ROCm HIP interop** (`rocm_vulkan_interop.py`): discover `amdhip64.dll` via `rocm_sdk` + `_rocm_sdk_*` bin dirs; drop `COLOR_ATTACHMENT` flag on `hipExternalMemoryGetMappedMipmappedArray` (local viewer image has no color-attachment usage -> HIP error 1).

## Current behavior (ROCm)
- Capture: wc_rocm -> HIP tensor `[H,W,4]` uint8 on `cuda:0` — GPU, both Monitor and Window input.
- Depth: MIGraphX zero-copy, `[MIGraphX] Zero-copy GPU path active | input=(1,3,294,518) fp16 -> output=(1,294,518) fp16`, ~12.5 ms/frame (engine `argument_from_pointer` + `run_async` on torch stream, `offload_copy=False`).
- Stereo: triton kernels (via tcc), warmup ~150 ms.
- Present (local viewer, ROCm): the importer's async `hipMemcpy2DToArrayAsync` + `hipSignalExternalSemaphoresAsync` on the **shared torch stream** left the stream in-flight so the next depth frame's `torch.cuda.synchronize()` hung (silent stall after frame 1). Fix: call importer `synchronize()` (hipStreamSynchronize) after copy+signal -> **~58 FPS full GPU** (monitor) / ~50-56 FPS (window). CPU-present fallback ~30 FPS.
- Streaming (MJPEG): `SBS FPS 61-63`, `convert_ms=0 submit_ms=0` (GPU), serving on the stream port.
- OpenXR: headset session active; MIGraphX zero-copy depth; Filament multiview projection composer renders the screen. Three blocking bugs fixed (HIP timeline external-semaphore unsupported):
  1. `prepare_source_for_sampling` indexed empty semaphore lists -> IndexError -> blank screen. Guard: when semaphores absent, transition the imported image to shader-read and return None.
  2. `release_consumer_frame` indexed empty release semaphores -> IndexError -> presenter thread death. Guard: when absent, return the image to GENERAL.
  3. Release now transitions SHADER_READ -> GENERAL so the next frame's sampling sees GENERAL (fixes "first frame then black" — the image was left shader-read after frame 1).
- **Open (validate with headset ON)**: confirm the OpenXR screen renders continuously (not "first frame then black") after the GENERAL-transition fix. OpenXR SBS ~12.5 FPS at 4K-per-eye (4608x4896) — perf tuning possible later.
- Glow (OpenXR): the `VulkanGlowSourceComputeBackend` source upload was the blocker. The HIP external-memory **buffer** import (`hipExternalMemoryGetMappedBuffer` + `hipMemcpy`) reads/writes **black** on AMD ROCm (isolated root cause: glow source buffer stays black -> black glow image darkens the scene). The HIP external-memory **image** import (`hipExternalMemoryGetMappedMipmappedArray` + `hipMemcpy2DToArrayAsync`) **works** — the local viewer uses it at ~58 FPS. Fix: on ROCm the glow source is uploaded as an RGBA8 Vulkan image (binding 0 = storage image in `d2s_glow_source_image.comp`), then `importer.synchronize()` completes the copy before the compute dispatch reads it. CUDA/NVIDIA keeps the planar sRGB storage-buffer source (binding 0 = storage buffer in `d2s_glow_source.comp`), byte-identical. HIP docs reference: rocm-examples `HIP-Basic/vulkan_interop` and HIP external-interop how-to (`hipExternalMemoryGetMappedMipmappedArray`/`hipMemcpy2DToArrayAsync`).
- Glow validation on AMD RX 9060 XT (headless VulkanContext, ROCm env): `VulkanGlowSourcePass(input_is_image=True)` and `(input_is_image=False)` both build compute pipelines + descriptor layouts OK (`vkCreateComputePipelines`). `RocmVulkanImageImporter.register_slot` on an RGBA8 `VulkanExportableImage` -> image lands in `VK_IMAGE_LAYOUT_GENERAL`; `copy_tensor` (hipMemcpy2DToArrayAsync) of an RGBA8 HIP tensor + `synchronize()` completes with no HIP error; `capabilities.external_memory=True, external_semaphore=True`. **Full backend submit verified**: built a device matching the OpenXR presenter (one shared family, `queueCreateInfoCount=1`, 2 queues, `compute_queue_index=1`) and ran `VulkanGlowSourceComputeBackend.submit` on a synthetic mid-gray sRGB `[1,3,64,64]=0.5` source -> `screen_light_rgb=(0.2159,0.2159,0.2159)` (== linear of sRGB 0.5), `sample_path=vulkan_compute_reduction`. This proves the glow compute reads real pixels via the HIP image import (the root cause of black glow is fixed and GPU-verified). Final visual confirm in the actual OpenXR headset is the only remaining step.
- **GUI capture tool on AMD**: `get_capture_tool_options` keyed the vendor branch on the label containing `"CUDA"`; the build path passes the resolved capture-tool name (`"WindowsCaptureROCm"` — no `"CUDA"` substring), so on AMD it fell back to `WindowsCapture` and the saved `WindowsCaptureROCm` never loaded → CPU capture (low SBS / freeze). Fix: branch on `devices_module.IS_ROCM` first. GUI must run on the **ROCm env** (`src\python3`) for `IS_ROCM` to be True. To get the GPU path: select `Capture Tool → WindowsCaptureROCm` in the GUI and save.

## Display / monitor refresh (Windows)
- App resolves a saved display by `stable_id` (e.g. `DISPLAY\TUP0270\9&1ce1d36&1&UID1796`) + `Monitor Index`; a re-plugged monitor changes the EDID instance, so the saved stable_id goes stale -> `configured input display is unavailable; refresh and select it again` at startup. Fix: update settings.yaml `Monitor Identity` / `Stereo Output Identity` stable_id to the current value from `utils.display_info.enumerate_displays()`.
- `utils.display_info.enumerate_displays()` lists index + name + manufacturer + model + serial + stable_id + size (authoritative for identity matching).

## HIP runtime reference (from old d2s v2.5.0)
- Old xr_viewer used HIP-GL interop: `hipGraphicsGLRegisterBuffer(pbo)` -> `hipGraphicsMapResources(1,&res,stream)` -> **synchronous `hipMemcpy`(D2D)** so the GPU write is complete before the GL consumer samples. Use the same ordering guarantee (sync/ordered copy) for HIP-Vulkan interop; HIP implements **binary** external semaphores but NOT **timeline** external semaphores.

## Notes
- cudnn.benchmark is False (already in DA3 path; also set in migraphx provider init).
- Keep paths relative/portable (no hard-coded absolute paths in app code); v2.5.0 `depth.py` derives ROCm paths from torch's location.
- v2.5.0 `depth.py` `MIGraphXEngine` is the reference zero-copy design; current `providers/amd/migraphx.py` matches it.
- Test artifacts live in `F:\desktop2stereo-vulkan\.tmp` (untracked).

## RTMP Streamer on Windows ROCm (direct_sbs.py)
- Root cause of "Nothing was written into output file": `VulkanDirectSbsOutput._select_video_encoder`
  probed `h264_vulkan` on AMD LLPC, failed, and previously raised the raw FFmpeg probe stderr as
  `RuntimeError(report.detail)`. Now falls back to the shared vendor chain
  (`super()._select_video_encoder`) -> on this machine `h264_amf` is selected. NVIDIA/macOS are
  untouched: their Vulkan probe succeeds and never enters the fallback.
- Second bug (surfaced once video worked): `FFmpeg exited with code 4294967291: [in#1] Error opening
  input: I/O error` at startup. Root cause: settings.yaml has no "Stereo Mix" key, so runtime_entry
  resolves `selected_audio = "soundcard:"` (empty device name after the prefix); `_audio_input_args`
  then built dshow `-i audio=` with an empty name -> FFmpeg aborts at input open.
  Fix (Windows-only, in `_audio_input_args`): empty `soundcard:`/`wasapi:` name -> auto-pick a dshow
  loopback device via `_auto_select_windows_audio` (Stereo Mix / virtual-audio-capturer / What U Hear
  only; never a random microphone), else return [] -> video-only stream. Both `_start_ffmpeg` and
  `submit_frame` additionally retry once with audio disabled when FFmpeg dies on the audio input.
  No loopback device exists on this machine -> RTMP now starts video-only (verified: command contains
  only `-i pipe:0`, no empty `audio=`).
- RTMP smoke test on this machine (main.py --runtime --runtime-seconds 30, WEBRTC):
  h264_amf publishes "live" (1 track H264) to MediaMTX for the full window with
  no audio errors. Two more pre-existing encoder-option bugs were fixed after
  the audio fix unmasked them:
  1. h264_amf has no FFmpeg "preset" option -> the shared hardware branch's
     "-preset fast" made AMF die at option-apply time; strip "-preset" in the
     AMF-only cleanup branch (NVENC/QSV/VAAPI/VideoToolbox/libx264 untouched).
  2. Windows force_key_frames used "expr:eq(n%fps\,0)": the % modulo operator
     is rejected by this bundled FFmpeg's force_key_frames evaluator for EVERY
     encoder (libx264 included: "Missing ')' or too many args"), and the "\," 
     escaping is wrong for argv-list spawning. Use "expr:eq(mod(n,fps),0)"
     unescaped (verified exits 0 for h264_amf and libx264). The block is
     Windows-only, so macOS is untouched; NVIDIA native paths (PyNv NVENC and
     the Vulkan native mux) build their own commands without force_key_frames
     and never select AMF, so they stay byte-identical.
  - AMD LLPC still cannot create the native Vulkan FFmpeg encoder ("native
    Vulkan FFmpeg encoder creation failed") and hip_gl_interop=False, so the
    auto chain lands on the stable h264_amf host-upload path
    (gpu_to_cpu=True zero_copy=False) - same design as the glow CPU fallback.
- Browser showed black frame for the AMD WebRTC stream even though MediaMTX
  relayed all RTP (0 lost/0 discarded). Verified two causes in the RTSP SPS
  (4D0433 = Main profile, level 5.1):
  1. Profile mismatch: MediaMTX answers the WHEP offer with Constrained
     Baseline (profile-level-id 42e01f) but AMF emitted Main (4D) NALs; the
     browser negotiated CB then refused Main packets.
  2. Level under-declared: level 5.1 caps 4K at ~30.3 fps (MaxMBPS 983040 /
     32400 MB per frame) and the stream ran 4K@40 -> invalid SPS -> strict
     browser decoders rejected it.
  Fix in the AMF branch of _ffmpeg_command (WEBRTC + H.264 + Windows only):
  force -profile:v constrained_baseline and the level required by
  resolution/fps via _required_h264_level/_format_h264_level (5.2 for
  4K@40, 4.0 for 1080p@30, 4.2 for 1080p@60). Verified SPS is now 424034
  (CB, level 5.2) and FFmpeg decodes the RTSP feed at ~50 fps. HEVC AMF
  keeps defaults; NVENC/QSV/VideoToolbox/libx264 and the NVIDIA/macOS
  selection never enter the "_amf" branch.
- FINAL browser black-frame root cause (AMF): the Constrained Baseline +
  level fix was necessary but not sufficient. Wire-level NAL capture
  (interleaved RTSP reader) showed AMF -usage ultralowlatency emits only ONE
  true IDR (NAL type 5) at stream start; -g and -force_key_frames turn into
  non-IDR I-slices (open-GOP). Browser WebRTC H.264 depacketizer needs a real
  IDR to start -> framesReceived stays 0 with 50k+ RTP packets flowing.
  Verification (180 frames, NAL type-5 count): ultralowlatency=1, lowlatency=1,
  webcam=6, transcoding=6. Fix: WEBRTC+H.264 AMF uses -usage webcam (low
  latency, true IDRs); SRT/RTSP keep ultralowlatency; HEVC/NVIDIA/macOS
  untouched. Verified: real 4K stream decodes in browser (framesDecoded 200,
  readyState 4, videoWidth 3840).
- Diagnostic tools built under .tmp: cdp_probe*.mjs (headless Chrome + CDP:
  video state, getStats codec/frames, real WHEP answer capture), rtsp_analyze*.py
  (interleaved RTP NAL/PT capture). Keep for future streaming debugging.
- RTMP/WebRTC audio on Windows: the bundled FFmpeg has NO native wasapi input
  (ffmpeg -devices shows only dshow/gdigrab/lavfi/vfwcap), so `-f wasapi` is
  impossible and the GUI's wasapi: device labels cannot be captured by FFmpeg
  directly. dshow can only see capture-side loopback devices (Stereo Mix /
  What U Hear / virtual cables); on machines with none of those (e.g. only a
  default speaker + VB-Cable), _auto_select_windows_audio returned "" and the
  stream ran video-only.
- Fix (direct_sbs.py, Windows-only): (1) _auto_select_windows_audio also
  matches VB-Audio virtual-cable devices ("CABLE Output/Input (VB-Audio
  Virtual Cable)", vb-audio, vb-cable, virtual cable, what u hear, wave out
  mix) while excluding microphone-named devices; (2) when still no dshow
  loopback exists, grab the default render device directly via the Python
  soundcard WASAPI loopback and feed its 48k stereo PCM to FFmpeg over
  localhost UDP (_start_wasapi_loopback_audio -> -f s16le -i udp://...).
  This is the answer to "can the sound card grab audio directly?": yes via
  WASAPI loopback (verified mean_volume -13.5 dB with a 440Hz tone), just not
  through FFmpeg itself on this build.
- Verified: MediaMTX "[path live] 2 tracks (H264, Opus)", WebRTC sessions read
  2 tracks, browser getStats audio inbound-rtp 1000 pkts/0 lost/jitter 0.024/
  totalSamplesReceived 943200 (48k decoded), video 760 frames decoded.

- REGRESSION FOLLOW-UP ("FPS becomes very low and no sound", fixed):
  Root cause was the dshow VB-Audio virtual-cable input, NOT the AMF usage
  mode. A/B in-app (same -usage webcam, only the audio input differs):
    * dshow "CABLE Output (VB-Audio Virtual Cable)" -> ~10 FPS, submit_ms
      ~90-130ms, and the cable captures digital silence when nothing is
      routed to it (no sound).
    * WASAPI default-speaker loopback (soundcard -> s16le udp://127.0.0.1) ->
      60 FPS steady, submit_ms 2.4ms, 2 tracks (H264, Opus).
  Standalone FFmpeg reproduces part of it: encode rate 167 FPS video-only vs
  72 FPS with the dshow cable input; with real-time pacing + RTSP muxing the
  muxer waits on the stalled/interleaved audio and the app's pipe write
  blocks (submit_ms ~90ms -> ~10 FPS).
  Also busted two earlier false leads: (a) "webcam caps at 27 FPS at 4K" was
  a testsrc2 producer artifact - with rawvideo 4K input every usage encodes
  ~75 FPS; (b) gops_per_idr / forced-idr / bf0 / sc_threshold cannot make
  ultralowlatency emit periodic IDR (still 1 per stream).
  Fix: _auto_select_windows_audio no longer falls back to virtual-cable
  dshow devices; machines without a real Stereo Mix loopback now go straight
  to the WASAPI default-speaker loopback (real system audio + full FPS).
  Real loopback dshow devices (Stereo Mix / virtual-audio-capturer) are still
  preferred when present. NVIDIA/macOS paths untouched. Diagnostics kept:
  D2S_AMF_USAGE (usage override, default webcam for WEBRTC+H.264),
  D2S_AMF_EXTRA (extra AMF args), D2S_FFMPEG_ECHO=1 (echo ffmpeg argv),
  D2S_FFMPEG_STATS=1 (echo ffmpeg frame/fps stats).

- "still no sound" follow-up (2026-09-01): full chain VERIFIED AUDIBLE end-to-end.
  Method: play 440Hz tone to the PC default speaker (soundcard player), run the
  app, connect NON-HEADLESS Chrome via WHEP, capture the video element's audio
  with WebAudio (AnalyserNode RMS). Result vs app: webaudio_rms 0.185-0.34 (loud
  tone), audio inbound-rtp 950 pkts / 897k samples / 0 concealment. So the
  capture->UDP->FFmpeg->Opus->RTSP->MediaMTX->WebRTC chain carries the PC's
  default-speaker audio correctly.
  CRITICAL MEASUREMENT TRAP: headless Chrome reports totalAudioEnergy=0 and
  audioLevel=0 (and often no audio inbound-rtp / muted track) for REAL audio,
  because headless mode has no audio output device. Always verify audio with
  NON-headless Chrome + WebAudio RMS (cdp_probe12.mjs), not headless getStats.
  Also: MediaMTX RTSP readers get 404 in the app context (only WebRTC/WHEP is
  meant to be consumed); the RTSP pull works against a manually-started
  MediaMTX with the same yml - so 404 there is not an audio failure.
  User-facing implication: the stream carries whatever plays on the Windows
  DEFAULT playback device (the one in "WASAPI loopback active: speaker=...").
  If the stream is silent: (a) nothing is playing to that device (check the
  new "WASAPI capture status: packets=N silent=M peak=..." log line every 5s),
  or (b) the viewer is muted/volume 0. GUI Stereo Mix dropdown lets the user
  pick a different loopback speaker to capture.

- "sound works but FPS 10 again" (2026-09-01): root cause = ANY dshow audio
  input throttles the AMF video pipeline, not just the VB-Cable. When the
  Realtek driver flakily exposes a dshow "Stereo Mix" capture device,
  _auto_select_windows_audio picked it -> real sound (Stereo Mix loops the
  Realtek output) but ~10 FPS (submit_ms ~90-145ms), exactly like the
  CABLE-Output case. Fixed by routing ALL Windows GUI audio sources
  ("soundcard:" and "wasapi:" labels, named or bare) through the Python
  soundcard WASAPI loopback sender; dshow is no longer used for prefixed
  labels. _auto_select_windows_audio removed (dead). Verified: WASAPI active,
  capture peaks 0.28-0.41, 60+ FPS steady (submit_ms 2.4ms), 2 tracks
  (H264, Opus), command shows "-f s16le -i udp://127.0.0.1:PORT" not dshow.
  Named speakers all open in loopback (Realtek 2nd output, D270H monitor,
  Realtek Digital, CABLE Input).

- "no sound for real test" resolution (2026-09-01): two independent fixes.
  (1) WASAPI-only audio (dshow throttles AMF video to 10 FPS) - committed
  a5f0cf6. (2) WebRTC ICE candidate poisoning: MediaMTX advertises ALL
  interface IPs as candidates, including the WSL/Hyper-V vEthernet
  (192.168.64.1) which remote LAN clients cannot reach -> sessions drop
  every 3-10s (reconnect loop) and audio never arrives. Verified in MediaMTX
  logs: user client (192.168.1.99) sessions rotated candidates 192.168.64.1/
  192.168.1.70 and died every 3-10s; after restricting candidates to real
  NICs (MTX_WEBRTCIPSFROMINTERFACES=no + MTX_WEBRTCADDITIONALHOSTS=<lan ips>
  from Get-NetAdapter Status=Up Virtual=False) the same client stayed
  connected for the whole run and the user heard sound. The app sets these
  env vars in _server_environment (Windows+WEBRTC only).
  IMPORTANT for testing: the GUI must be fully restarted to load code
  changes - a GUI started before a fix keeps running the old code (user's
  22:18 GUI ran the pre-ICE-fix code).

- "Video OK but no sound" root cause (2026-09-01, found 23:1x): the Windows
  WASAPI soundcard audio input used `-use_wallclock_as_timestamps 1` on the
  s16le/UDP demuxer. On the bundled FFmpeg build this SILENCES THE WHOLE
  AUDIO CHAIN: the Opus track is declared in the SDP but ZERO audio packets
  are ever produced. Symptoms: MediaMTX shows "2 tracks (H264, Opus)", the
  client subscribes to both, but the browser gets video only - inbound-rtp
  audio absent, audio receiver track muted, RTSP audio-only pull hangs with
  no astats report, local mp4 mux of the same chain = 0 bytes.
  Isolated with a 6-variant bisect (file mux): demuxer wallclock kills
  audio regardless of UDP-vs-file or aresample; no wallclock works.
  Fix (committed): drop the demuxer wallclock option on the soundcard input
  and re-anchor audio PTS to the wall clock in the FILTER graph instead:
  `-af asetpts=RTCTIME<+delay_us>,aresample=async=1` (order matters! asetpts
  must come BEFORE aresample; asetpts-after-aresample and asetpts-alone both
  produce empty audio on this build). The v2.5.0 -itsoffset audio delay is
  folded into the RTCTIME offset. Video input keeps use_wallclock_as_timestamps.
  Verified end-to-end: app run + tone -> WHEP probe shows audio inbound-rtp
  growing, receiver muted=false, WebAudio RMS 0.23-0.44; RTSP pull astats
  RMS -12 dB. Control (plain 0-based audio + wallclock video) confirmed the
  muxer then drops the audio (PTS gap), so the asetpts re-anchor is required.
  MediaMTX built-in player page (/live/) defaults video.muted=true - clients
  must unmute or open with ?muted=0; the page/reader.js otherwise handles
  audio correctly (recvonly transceivers for video+audio).

- Sound "jittering" root cause (2026-09-01/02): the WASAPI sender delivered
  each ~85 ms capture block as a ~0 ms burst of 17 datagrams followed by an
  ~85 ms gap (recorder.record returns one blocksize chunk per wakeup; the
  old code sent all datagrams back-to-back). FFmpeg's asetpts=RTCTIME stamps
  at processing time, so the burst compressed ~85 ms of audio into ~0 ms of
  timestamps -> client plays audio in fast bursts with gaps (jitter).
  Fix in wasapi_audio.py: dedicated paced sender thread draining the capture
  buffer at exactly one 240-frame datagram per 5 ms (udp_frames/samplerate),
  decoupled from the blocking capture loop. Also raise the Windows process
  timer resolution (winmm timeBeginPeriod(1)) and use time.perf_counter
  (QPC) for the send deadline: time.monotonic/Event.wait tick at ~15.6 ms on
  Windows and would quantize the 5 ms cadence into 3-packet bursts (measured
  artifact-free cadence now: min 2.6ms, median 5.1ms, p95 6.1ms, max 9ms,
  zero bursts, zero >50ms gaps; 199.8 pkt/s).
  IMPORTANT measurement trap: time.monotonic() on Windows ticks at ~15.6 ms;
  measuring UDP arrival deltas with it produces fake "0ms bursts + 16ms
  gaps". Always use time.perf_counter() for inter-packet timing.
  NVIDIA PyNvSrtVideoOutput (nvidia_encoder.py) audio filter migrated to the
  same chain as the AMD/shared path: asetpts=RTCTIME<+delay_us>,aresample=
  async=1 (was aresample=async=1000:first_pts=0 which has the 0-based-vs-
  wallclock gap -> audio dropped). python3_cuda bundle has soundcard+numpy;
  both bundles share the same ffmpeg.exe. The AMD (RTCTIME) and macOS
  (avfoundation, no soundcard code) filter behavior is unchanged.

- AMD ROCm OpenXR glow (2026-09-02): torch glow is now the ROCm DEFAULT
  (D2S_ROCm_TORCH_GLOW unset/1 = GPU torch glow; 0/false/off = cpu_fallback),
  with the upload upgraded to a zero-copy HIP/Vulkan path:
  VulkanExportableImage gains a tiling kwarg (the ROCm torch glow slots use
  VK_IMAGE_TILING_LINEAR with SAMPLED|TRANSFER_SRC usage - STORAGE requires
  the linear format feature set and is dropped for linear), a row_pitch()
  query (vkGetImageSubresourceLayout), and RocmVulkanImageImporter gains
  image_pointer() (hipImportExternalMemory + hipExternalMemoryGetMappedBuffer
  over the image memory) + copy_tensor_to_image() (synchronous
  hipMemcpy2D with the Vulkan row pitch straight into the shared memory).
  RocmTorchGlowSource prefers the zero-copy write and falls back to the
  mipmapped-array hipMemcpy2DToArray path; one log line reports which
  ("ROCm torch glow upload: zero_copy_hip_buffer" | "..._fallback").
  NVIDIA (vulkan compute backend + cuda array copy) and macOS untouched.
  Diagnosis findings on this machine: glow pipeline works end-to-end on
  ROCm (prewarm, publish, "Glow draw: surround pass executed mode=3"),
  the tool-quad overlays fail against VDXR (RuntimeFailureError in
  enumerate_swapchain_images, CAUGHT - "quad layer render error; skipping
  overlays"; D2S_OPENXR_DISABLE_TOOL_QUADS is the escape hatch), and the
  Quest 3 proximity sensor (mProximityPositive) MUST read worn for VDXR to
  deliver eye frames - software keep-awake (svc power stayon true,
  stay_on_while_plugged_in=7, screen_off_timeout=2147483647) does NOT
  override it; sensor is internal IR (between the lenses). Headless
  --runtime reads settings.yaml directly (no D2S settings-path override);
  capture display must exist (currently only a VITURE/MTT display present,
  Dell U2410 disconnected -> Monitor Index/Identity had to be pointed at the
  VITURE for the diagnosis; .tmp/settings.yaml.bak holds the previous file).

- AMD ROCm OpenXR glow device-drop saga (2026-09-04/05, Quest 2 + VDXR):
  * USER finding (in rocm_torch_glow_source comment): ROCm7 Windows driver
    drops the Vulkan device (~28s) whenever HIP writes Vulkan-imported
    external memory directly (mapped-buffer LINEAR, hipMemcpy2DToArray D2D
    all tested). Glow upload moved to host-staging path
    (hip_compute_host_staging: HIP->host->VulkanHostImage->vkCmdCopy) - the
    direct zero-copy hipMemcpy2D path was additionally REJECTED by a
    readback verifier (readback_mismatch=57600 = whole image -> pitch wrong).
  * A/B isolation on Quest 2: glow OFF (D2S_ROCm_TORCH_GLOW=0 cpu_fallback)
    stable 180s; glow ON -> VDXR xr.end_frame RuntimeFailureError ~30-40s
    into sustained ~70fps presentation (NOT device-lost-initiated; device
    lost is the aftermath of VDXR tearing the session). Glow worker errors
    surface after the runtime failure.
  * Reconnect robustness fixes applied (core_openxr_vulkan.py):
    (1) run_until now tolerates RuntimeFailureError (recreate session) instead
    of letting it kill the presenter thread;
    (2) close() destroys the XrInstance even on device lost - previously the
    instance leaked and every reconnect failed with LimitReachedError
    "loader does not support simultaneous XrInstances".
    Result: app survives the failure + reconnects, but VDXR then refuses
    re-init with "device or resource busy" (streamer holds session resources
    ~6-24s+); full app restart still needed for a clean session.
  * Tool-quad VDXR RuntimeFailureError on enumerate_swapchain_images fixed by
    user (pooled tool-quad swapchains, SAMPLED_BIT, destination_rect).
  * Log noise: Filament "Descriptor bindings updated between render-pass
    begin/end" spam every frame at 70fps (bindings 0-63) - validation-level
    concern, suspect for sustained-load driver faults but unproven.
  * Headset: Quest 2 adb 1WMHHB650V2013; keep-awake (stay_on=7,
    screen_off_timeout=max); Quest OS shows VD client interstitial broadcast
    loop when stream drops ("sendExtendedInterstitialBroadcast
    secondsSinceDetection=N"). Quest 3 proximity sensor never registers worn
    (mProximityPositive=false) - VDXR refuses eye frames; must wear/cover.

## TDR root-cause: undocumented cross-API ordering on ROCm (official HIP doc)
  * Diagnosis grounded in official HIP 7.2.1 "External resource interoperability"
    (rocm.docs.amd.com/projects/HIP/en/docs-7.2.1/how-to/hip_runtime_api/external_interop.html):
    **"access to the buffer should be synchronized between the APIs, e.g. queue
    syncs or semaphores."** The sample signals/walts binary external semaphores
    (hipWaitExternalSemaphoresAsync before the kernel, hipSignalExternalSemaphoresAsync
    after). It also imports the memory with 
    hipExternalMemoryHandleTypeOpaqueWin32Kmt paired to
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT.
  * The AMD/HIP eye path VIOLATED this: runtime_output created TIMELINE external
    semaphores, but hipImportExternalSemaphore is binary-only -> the ROCm importer
    threw "HIP timeline external semaphore is not implemented" -> the whole
    semaphore path fell back to a HIP-only `hipStreamSynchronize` with NO
    Vulkan-side ordering. HIP wrote the imported eye images every frame while the
    Vulkan composer sampled them, unconordinated -> the AMD driver TDR'd
    (~30-40s of sustained presentation; independent of depth-model size because
    the eye upload is still full 4K RGBA at Render Scale 100%).
  * FIX (implemented, not committed): on ROCm the eye path now uses BINARY
    external semaphores (timeline=False) exactly per the doc: HIP waits the
    Vulkan release semaphore -> copy_tensor -> HIP signals the ready semaphore ->
    Vulkan waits ready, samples -> Vulkan signals release. Gated by
    importer.capabilities.producer == "amd-rocm-hip" (_binary_external_semaphores).
    CUDA/NVIDIA path untouched (keeps timeline + wait/signal values).
    Files: runtime_output.py (semaphore type + wait/signal value gating + HIP
    stream drain after the ready signal, mirroring the proven-stable local-viewer
    copy->signal->synchronize pattern so a later depth-frame torch.cuda.synchronize
    does not stall on an in-flight eye copy), rocm_vulkan_interop.py (signal/wait
    accept + ignore timeline-style value=).
  * OPT-IN, AMD-only, DEFAULT OFF: D2S_ROCM_KMT_EXTERNAL_MEMORY=1 switches the
    eye image to VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT +
    hipExternalMemoryHandleTypeOpaqueWin32Kmt (per the HIP sample). Inert unless
    set; NVIDIA path never selects it.
  * Test plan: with D2S_ROCM_TORCH_GLOW=0 AND keep D2S_OPENXR_DISABLE_GLOW_DRAW=1,
    run OpenXR continuous wear 2-3 min. If the TDR is GONE, the missing cross-API
    ordering was the cause. Then re-enable glow (clear DISABLE_GLOW_DRAW, leave
    D2S_ROCm_TORCH_GLOW=1) and confirm glow renders + no crash.
  * Consistency verified headless: rocm_torch_glow_source.py math == shaders/
    d2s_glow_source.comp (8x8 stratified screen-light reduction; glow sample
    y-mirror + max(base_footprint, prefilter_scale=256 glow/surround/veil);
    320x180 RGBA8; temporal mix; 24-value edge lights top8/right4/bottom8/left4).
    Only transport differs (host-staging vs Vulkan compute) - output is
    pixel-equivalent, so visible glow matches NVIDIA path.
  * GLOW transport is already safe: rocm_torch_glow_source.py:320-326 documents
    the AMD "driver drops ~28s on any direct HIP write to Vulkan-imported memory"
    and moved the glow to HIP->host->Vulkan staging->copy_image. The EYES were the
    remaining direct HIP->imported write; the binary-semaphore fix now orders it
    like the proven local viewer (copy->signal->synchronize at ~58 FPS stable).
  * **Live validation (main.py --runtime, OpenXR Link, headset on):** the TDR is
    GONE. Test A (D2S_ROCm_TORCH_GLOW=0, DISABLE_GLOW_DRAW=1): "External binary
    semaphore cross-API sync: active=True", 71-71.2 FPS sustained, rt_depth
    14.9-23.4ms, NO TDR / no 2446ms stall / no device loss. Test B (glow ON,
    DISABLE_GLOW_DRAW cleared, D2S_GLOW_DIAGNOSTIC=1): "Glow draw: surround pass
    executed mode=3 draws=2" 2637 times (glow rendered continuously), last FPS
    sample present_fps=71.8 rt_depth=15.12ms rt_model=7.10ms rt_gpu_depth=17.61ms,
    NO TDR. The run only ended via VDXR "Runtime rejected a frame (client
    interstitial?)" -> session-recreate -> reconnect "device or resource busy",
    which is the HEADSET-STANDBY path ("Headset not detected or in standby"),
    not a glow/crash defect.
  * STARTUP blocker fixed (headless --runtime): settings.yaml had EMPTY
    "Monitor Identity:" and "Stereo Output Identity:" (both nested blocks), and
    the stereo output (Dell U2410 DELF017) is no longer connected. Pointed
    Stereo Output Identity at the current index-2 VITURE (MTT1337, 3840x2160)
    virtual display. Verify with display_info.enumerate_displays().
  * Remaining for completion: user must keep the headset screen awake (Quest
    auto-sleep ~45-60s triggers the VDXR interstitial) and visually confirm the
    glow matches the NVIDIA path (math is identical, but eyeball confirm pending).
  * Model can no longer read images (read_image fails) - verify visuals via logs.

- ROCm OpenXR eye handoff follow-up (2026-09-05, after user "glow not visible"
  report): RocmVulkanOutputAdapter previously inherited the CUDA adapter's
  timeline-semaphore setup, so every AMD session logged "HIP timeline external
  semaphore is not implemented", fell back to synchronized copies, and (in the
  report process) inherited a stale D2S_OPENXR_DISABLE_GLOW_DRAW=1 that made
  glow upload work but never draw. The adapter now creates binary HIP/Vulkan
  semaphores per eye slot, drains HIP before Vulkan waits (same proven pattern
  as the glow worker), consumes ready signals when a frame is dropped before
  sampling, and clears the stale legacy draw-disable while keeping an explicit
  AMD-only D2S_ROCM_DISABLE_GLOW_DRAW=1 switch. Prewarm workers are closed on
  presenter shutdown even when OpenXR never initializes.
  Validation on RX 9060 XT: nine-frame real-GPU eye handoff probe with binary
  semaphores passed; ROCm glow smoke (25s/530 uploads) and 286 focused tests
  passed. OpenXR headset validation still requires a connected/worn headset;
  last attempt reported "HMD form factor unavailable".

- ROCm glow device-loss root confirmed with Virtual Desktop's OpenXR.log
  (2026-09-05 16:46:59): xrEndFrame failed with `VkStatus failure [-4]`
  (VK_ERROR_DEVICE_LOST) at vkQueueSubmit inside the VDXR runtime ~12s after
  the session started with direct HIP->Vulkan glow image copies. Direct HIP
  writes into Vulkan-imported image memory are therefore NOT safe for the glow
  even with binary semaphores and HIP drain on this driver. RocmTorchGlowSource
  now defaults to the small host-staging transport (HIP compute -> CPU ->
  VulkanHostImage -> vkCmdCopy) again, while keeping the locking/lease/shutdown
  fixes from the earlier work. The eye adapter keeps the binary-semaphore
  HIP/Vulkan path (previously stable for 180s with glow off). Smoke on RX 9060
  XT: 424 host-staging glow publications / 46 lease checks / exact readbacks
  over 20s. NVIDIA path untouched.

- ROCm eye memory now uses the official HIP interop KMT handle pair by default
  (Vulkan `OPAQUE_WIN32_KMT_BIT` + `hipExternalMemoryHandleTypeOpaqueWin32Kmt`)
  when the ROCm output adapter creates eye images. D2S_ROCM_KMT_EXTERNAL_MEMORY=0
  reverts to the previous opaque Win32 handle. KMT export handles are not passed
  to CloseHandle. Headless RX 9060 XT probe: 36-frame binary-semaphore eye
  handoff with exact Vulkan readback passed; log shows
  `memory=kmt_win32`. OpenXR headset validation with this handle pair is pending.

- ROCm eye upload switched from HIP->imported-image memory to HIP->exported
  staging buffers + vkCmdCopyBufferToImage (Vulkan owns all image writes). KMT
  handle pair is used for both the image and the transfer buffers; direct HIP
  image writes still lost the Vulkan device after ~35s even with KMT +
  binary semaphores in the 17:00 run. New path logs
  `hip_staging_buffer_to_vulkan_image` and passed 36 real-GPU frames with exact
  Vulkan readback on RX 9060 XT. Headset validation pending.

- Buffer staging also lost the device (17:14 run survived ~3 minutes at 70 FPS
  before VkStatus -4). No HIP/Vulkan shared-memory variant is durable on this
  AMD/VDXR combination. Host staging (17:23) crashed after only ~20 seconds and
  slowed conversion to 26ms/frame, so the default is back to the HIP staging
  buffer path that sustained ~3 minutes. Pure Vulkan host staging is retained
  behind `D2S_ROCM_EYE_HOST_STAGING=1`.

- Direct A/B on VDXR, 1.0 supersampling, controller=none + tool quads disabled:
  no glow -> stable for the full 240s. Re-enabling ROCm torch glow (even with
  draw disabled) crashes within tens of seconds with VkStatus -4 / native
  exception. CPU fallback is stable but does not produce a Projection Composer
  glow image. Conclusion: the ROCm torch glow source/draw path itself is not
  stable on this AMD 26.8.1 + VDXR combination; transport changes do not fix it.
  Recommended temporary stable run:
  D2S_ROCm_TORCH_GLOW=0, D2S_ROCM_DISABLE_GLOW_DRAW=1,
  D2S_CONTROLLER_MODEL=none, D2S_OPENXR_DISABLE_TOOL_QUADS=1.

- ROCm glow now defaults to VulkanGlowSourceComputeBackend when the Vulkan
  context exposes compute queue 1 (D2S_ROCM_GLOW_VULKAN_COMPUTE=auto). HIP only
  feeds an exported buffer; Vulkan compute generates the glow image. Direct
  VDXR run at 1.0 supersampling: visible mode-1 glow drew continuously and no
  device loss occurred for ~2 minutes until the headset session ended. This is
  the first glow-on ROCm path without VkStatus -4. Full 4-minute validation
  with the headset kept awake is still pending.


- AMD media GPU-required fallback (2026-11-12): On RX 9060 XT / ROCm 7.16, NVDEC is unavailable, so `F:\Videos\test.mp4` selects FFmpeg AMF. The current FFmpeg `bgr24` rawvideo pipe returns a host `numpy.ndarray` (not a GPU-resident/zero-copy frame), which previously tripped the runtime's pre-preprocess GPU-residency guard. For Video/Image sources only, allow host input through capture preprocessing so it can upload/convert on the selected GPU; keep the post-preprocess GPU-device guard intact, and keep strict GPU capture enforcement for desktop Monitor/Window sources. Validation: media frame preprocessed to `cuda:0` on AMD ROCm; focused capture/pipeline/runtime tests: 327 passed, 1 skipped. Do not describe the AMF rawvideo pipe as zero-copy.


- AMD media startup bug report follow-up (2026-11-12): the reported fatal log was the pre-fix path that rejected host video frames before GPU preprocessing. Current `PollingCaptureRunner` preserves the source's `Video` mode on `CapturedFrame`; the GPU-required input residency guard exempts only `Video`/`Image`, and the post-preprocess GPU-device guard remains strict. Regression test now covers runner metadata flowing into that guard. Re-tested with `F:\Videos\test.mp4` on RX 9060 XT: decoded input was CPU (`frame_raw_device=cpu`), media guard accepted it, preprocessing produced `(1,3,1080,1920)` on `cuda:0`. Focused capture/media/preprocess/pipeline/runtime-entry suite: 327 passed, 1 skipped. This only validates media->GPU preprocessing, not a live OpenXR headset session. Also fixed playback pacing: FFmpeg AMF/software decode must keep `-re` even after NVDEC is disabled; `PollingCaptureRunner` has no playback pacing. Regression test checks the AMD fallback command retains `-re`.


- Media 4K HDR GPU preprocessing optimization (2026-11-12): the existing Triton media color/HDR conversion was gated to same-size output, so resized NVDEC RGBP and AMF NV12 frames fell through to slower Torch conversion. `capture/preprocess.py` now runs Triton conversion at source resolution on CUDA/ROCm and then GPU antialiased resize, preserving the prior conversion-before-resize order; NV12 and RGBP/BGR24 paths keep their Torch fallback. Added resized GPU-vs-CPU reference tests for PQ/HLG/SDR and NV12. On `F:\Videos\【顶级画质】B站首支4K 120FPS HDR10影片《文字大战》\P1-【4K 120FPS HDR10】文字大战.mp4` (3840x1920 HEVC HDR, target 1920x1080), RTX 2070 NVDEC RGBP repeated preprocess measured old Torch 17.95 ms/frame vs Triton+resize 1.20 ms/frame (~15x); max pixel difference 5.6e-6. RX 9060 XT AMF NV12 host-frame path measured 2.75 vs 2.44 ms/frame (~11%); max pixel difference 1.8e-6 and includes host-to-GPU upload. Triton block-size A/B kept block=256: AMD measured 2.66 ms at 256 vs 2.81/2.87/2.96 ms at 128/512/1024; CUDA differences were negligible. Decoder-only playback at requested 60 FPS averaged 59.8 FPS NVDEC and 61.7 FPS AMF after excluding startup/warm-up; per-read p95 remained ~28-29 ms, so treat cadence as bursty and do not infer smooth presentation. CUDA/ROCm focused suites each: 348 passed, 1 skipped (only source/decode/preprocess/runtime tests). No end-to-end 3D viewer/OpenXR presentation FPS was measured; use presenter `content_fps`/`present_fps` and capture-to-present latency for any 4K60 claim.

- GPU 3D playback optimization (2026-11-13): `stereo_runtime._depth_gaussian_triton` now has a model-weighted fused edge-aware Gaussian kernel for CUDA/ROCm. `anti_alias_depth(..., edge_threshold=...)` attempts this path and falls back to the existing Torch `unfold` implementation if Triton is unavailable or fails. On both RTX 2070 CUDA 12.8 and RX 9060 XT ROCm 7.16, 196x336 7x7 model-depth AA measured about 0.03 ms fused vs 1.11 ms Torch, with max absolute reference error below 3e-7. Added GPU parity coverage in `tests/test_display_antialias.py`.

- ROCm attention default (2026-11-13): `app_runtime.runtime_context` enables `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` for AMD devices before the depth runtime is constructed, unless the user explicitly sets it or disables `D2S_ROCM_AOTRITON`. On the local RX 9060 XT test, Distill-Any-Depth-Base PyTorch inference improved from about 32 ms to 21 ms and image-to-3D benchmark throughput from about 20.8 to 25.2 FPS. This is an app-local process setting; it does not change shell configuration.

- Full local video-to-3D benchmark (2026-11-13, `F:\Videos\2025-11-11 22-05-29.mkv`, 3840x2160, quality_4k, half-SBS): CUDA NVDEC + TensorRT CUDA Graph measured decode 0.38 ms/read, preprocessing 0.49 ms, depth 11.88 ms, synthesis 19.72 ms, total 32.46 ms (~30.8 FPS). ROCm FFmpeg AMF/NV12 + AOTriton PyTorch measured decode 10.14 ms/read, preprocessing 2.16 ms, depth 20.38 ms, synthesis 20.53 ms, total 53.21 ms (~18.8 FPS). Decoder-only reads remain roughly 60-77 FPS, so 4K60 end-to-end is not established; preserve these stage measurements when evaluating further changes.


- Updated local 4K video GPU throughput check (2026-11-13, `F:\Videos\2025-11-11 22-05-29.mkv`, 3840x2160 H.264 60fps; current Base/518, `quality_4k`, 2-layer config; `StereoRuntime.process_openxr_frame`, 10 warmups + 120 repeated-frame samples, no headset presentation/stream encode): CUDA selected native TensorRT, p50 12.98 ms, p95 13.85 ms, p99 13.87 ms (~76.7 mean FPS; p95-equivalent 72.2 FPS). ROCm selected MIGraphX zero-copy graph, p50 11.38 ms, p95 13.30 ms, p99 13.85 ms (~86.0 mean FPS; p95-equivalent 75.2 FPS). The runtime output path reports sub-ms synthesis after warm-up. These are 4K RGB->OpenXR stereo-compute measurements, not full capture-to-present FPS; do not claim end-to-end 4K60 without live presenter evidence.
- Separate paced 60-frame media-source check on the same file: RTX 2070 NVDEC delivered 60 frames at 60.96 measured FPS (mean `grab()` 16.40 ms, p95 27.95 ms); RX 9060 XT rejected NVDEC and correctly selected FFmpeg AMF/NV12, delivered 60 at 69.01 measured FPS (mean 14.49 ms, p95 13.32 ms). AMF raw pipe is CPU-backed; GPU preprocessing follows. Keep media decode and 3D-compute figures separate; current steady-state compute has headroom over 60 FPS, while production capture/presentation and audio still need a live end-to-end run to establish actual smooth 4K60 playback.


- ROCm 4K video 3D compute resolution check (2026-11-13, RX 9060 XT, `F:\Videos\2025-11-11 22-05-29.mkv`, 3840x2160, Base model, `quality_4k` OpenXR compute path): at 392 model-input height the run reported 8.866 ms mean, 10.262 ms p95, and 112.79 mean compute FPS; last GPU-event timing reported 1.226 ms total (0.969 ms depth + 0.213 ms synthesis). This is repeated-frame compute only, not decode-to-present or headset FPS. 392 is a speed/quality tradeoff; do not silently change the user's 518 setting. CUDA/ROCm preprocessing + depth antialias focused tests each pass: 50 passed, 1 skipped.
 Both local Python environments also pass `tests/test_pipeline.py tests/test_runtime_entry.py`: 271 passed each on ROCm (`src/python3`) and CUDA (`src/python3_cuda`); only existing `mss.mss` deprecation warning. `tests/test_capture_media.py tests/test_capture_factory.py` also pass 51/51 in both environments; warnings are the existing `mss.mss` deprecation.

- OpenXR Simulator integration run (2026-11-13, OpenXR-Simulator 1.7.1): launched the simulator by setting `XR_RUNTIME_JSON` only in the test process to `C:\Users\zjuli\AppData\Local\OpenXR-Simulator-v1.7.1\openxr_simulator.json`; the Windows runtime registration was not changed. The runtime identified a PICO 4 profile at 1280x1400 per eye. On RX 9060 XT / ROCm, the 4K HDR HEVC120 media run selected FFmpeg `hevc_amf` and emitted NV12 through a rawvideo pipe, so treat frames as host-backed, not zero-copy. MIGraphX depth and Triton stereo synthesis ran; while the file was active, observed SBS processing was about 45-51 FPS (adaptive target about 56-59 FPS). XR presentation was about 89 FPS (p50 ~12 ms, p95 ~18 ms), which is not the media-processing rate. At source EOF SBS fell to about 19-20 FPS; do not include that tail as steady playback. This simulator run did not establish end-to-end 4K60. Next benchmark should capture `FPSBreakdown` cap/raw/runtime/drop counters and per-stage timings; 45-51 FPS alone does not locate the bottleneck. Candidate areas to measure are AMF's host-frame transfer and synchronous `grab`; a bounded latest-frame prefetch must invalidate queued frames on seek/reopen and coordinate EOF/stop/pause.


- Media quality preservation boundary (2026-11-13): Preserve source video dimensions by default. The capture runtime passes the same UI `RenderSizeConfig` through `create_runtime_context` -> `CaptureConfig` -> media capture; AMF `vpp_amf` resizing is enabled only when that config resolves to a smaller size. `Render Scale: 100%` emits no VPP resize; explicit 85/75/50% settings produce only their corresponding UI-requested sizes. Do not add hidden resolution reduction or lower model-input quality to chase FPS. Regression coverage verifies all four UI scale tiers; media/factory/runtime-entry tests passed 134/134 in both `src/python3` (ROCm) and `src/python3_cuda` (CUDA), with only the existing `mss.mss` deprecation warning. OpenXR Simulator presentation FPS is not the optimization target; report decode, preprocessing, depth, synthesis, and presentation rates separately.


- Media player source/UI refactor (2026-11-14): User-facing capture sources are now `Monitor / Window / File`; saved `Video / Image` configurations migrate to `File`, and media subtype is derived from the path. For `File`, the GUI hides Capture Tool and shows a read-only path plus grouped Open File/Open Disc buttons; media selection happens in the output browser, not a system file picker. The GUI transport was reorganized to a separate seek row and a VLC-like transport row with `-10s`, play/pause and `+10s`. The player overlays are shared through `media_ui.py`; Local Viewer draws the bar/browser into both eye rects, OpenXR uses tool quads, and both consume the same revisioned media state/control files. Folder-derived playlists support current index, selection, previous/next/clear and automatic advance on EOF. Same-monitor Monitor 3D keeps its click-through/cursor path; different input/output Monitor/Window modes map absolute SBS pointer positions back to the captured monitor/window while File mode only consumes player controls.

- HDR P010 stride/color fix (2026-11-14): On RTX 2070, PyNvVideoCodec `OutputColorType.NATIVE` returns a P010 DLPack view shaped `(H*3/2, W)` with a byte-like column stride `(W, 2)`. Passing that view directly to the Triton YUV kernel produced repeated/tiled and magenta/green frames. `_decode_nvdec_frames` now reinterprets the underlying row-major storage as `(H*3/2, W)` with stride `(W, 1)` before cloning, still on GPU. The 4K HDR sample at 60s now produces a coherent red/gold stage frame instead of tiled colors, and the CUDA OpenXR Simulator run showed the corrected image. AMF HDR continues to skip `vpp_amf` because that chain produced uniform black P010 on the tested stack. Preserve the UI-only scaling rule; browser-only neutral backdrops are capped at 720p and do not affect media quality.


- HDR/SDR colour correction (2026-11-14): The P010 stride fix was necessary but not sufficient. PQ normalisation used Hable with a 10000-nit white point (`peak=100` in 100-nit units), making skin and midtones dark and oversaturated. `capture/preprocess.py` and `capture/preprocess_triton.py` now use Hable's standard 11.2 white point (1120 cd/m2). BT.2020/P3 -> BT.709 conversion now compresses out-of-gamut colours toward Rec.709 luminance instead of clipping each channel, preventing hue shifts in saturated highlights. HDR files with missing/`unknown` primaries or matrix tags now default to BT.2020/BT.2020nc. CUDA NVDEC and ROCm AMF both still emit the fused `triton_media_p010_hdr_fused` path; CUDA remains GPU-resident and AMF remains host-decode followed by GPU preprocess. Use the RTX 2070 + AMD RX 9060 XT 4K HDR sample for regression and compare against PotPlayer on the same frame.

- Media overlay control closure (2026-11-14): `browse_close` now clears `_browser_mode`, so the last paused frame returns instead of the browser neutral frame. Added shared `browse_select`; Local Viewer single-click selects and double-click opens, OpenXR first trigger selects and second trigger opens. Media-bar hit testing now supports absolute progress seek, volume, and disabled controls. Local Viewer drags seek/volume at 20 Hz and sends a final value on release while freezing polled state during the drag. Media bars remain as a 6 px low-alpha handle after the 3 s auto-hide; hovering the handle restores the full bar. Pointers inside an expanded bar/browser panel are consumed rather than forwarded to the captured screen/window. OpenXR keeps the ghost handle ray target, throttles joystick scrolling, and chooses one visual hover hand while still allowing both hands to press. Bar and browser texture keys are split so browser RGBA is no longer re-uploaded for every position tick; bar redraw is whole-second only. GUI Open File/Open Disc remain usable for images, while play/seek/volume are disabled when there is no video/audio; `ready=False` is published on stop.

- Video EOF presentation (2026-11-14): `MediaCaptureSource.grab()` previously returned `None` on the EOF transition while the last decoded frame stayed in `_frame`. The presenter could latch that black transition and never receive the retained frame. EOF now returns `_frame` immediately after stopping audio/decoders and marks `playing=False`, `_eof=True`; automatic playlist advance still happens first when a next item exists. Added a regression test.

- Verification (2026-11-14): Full suites pass in both local environments after the colour, overlay, EOF, runtime-settings and depth-normalization work: CUDA `2806 passed, 34 skipped`; ROCm `2770 passed, 70 skipped`. Focused media/OpenXR/UI tests pass on both backends. A live GUI Local Viewer run confirmed the HDR sample renders with natural skin/red-gold/blue-purple colours in SBS; the test runtime was stopped after capture. `main.py --runtime` now falls back to saved `Media Path`, playback position, volume/mute and browser directory when the GUI environment variables are absent; a live probe loaded the 4K HDR file with `zero_copy=true` and `zero_copy_ready=true`.

- ZipDepth EdgePad assets (2026-11-14): Confirmed the public HuggingFace repo `lc700x/ZipDepth-EdgePad` contains `LICENSE`, `README.md`, `zipdepth_edgepad_384.onnx`, `zipdepth_wide_512x288.onnx`, and `zipdepth_wide_672x384.onnx` (about 70 MB total). Local verified staging path is `C:\Users\zjuli\.rea\temp\zipdepth-edgepad-2026-10-08`. The widescreen `672x384` model is the preferred D2S default, `512x288` is the lower-latency option, and square `384x384` is compatibility-only. These are complete depth graphs (single `image` -> `depth` output), not the legacy ZipDepth encoder/decoder split; do not route them through the six-feature encoder branch. License is MIT; preserve Fabio Tosi/Nightfall notices. No repository model weights were added.

- Subagent research queue (2026-11-14): InfiniDepth official-contract review and ZipDepth EdgePad provider integration review were delegated read-only. Current evidence points to the EdgePad models being directly usable as full ONNX graphs on CUDA/TensorRT and ROCm/MIGraphX after a dedicated full-graph provider path; the existing ZipDepth provider's encoder-only contract is not sufficient. Do not claim a model upload failure: the HF API showed all three ONNX files and metadata present.

- InfiniDepth stability audit (2026-11-14): The clearest confirmed bug was `_normalize_depth` accepting `+Inf` into the 98th-percentile bound: a single `+Inf` could collapse an otherwise valid frame to near-black. It now replaces NaN/±Inf before percentile selection, and `tests/test_fp16_nan_guards.py` covers the range-collapse case. Remaining high-priority risks from the official-contract review: InfiniDepth PyTorch/MIGraphX defaults use FP16 while the official reference is FP32; fixed-raster plus generic upsampling does not use the official arbitrary-resolution query path; the provider returns the raw head output without an explicit `pred_depth` vs `pred_disparity` contract; and per-frame percentile normalization has no temporal stabilization. Do not invert depth or add global EMA until near/far direction and scene-cut reset behavior are locked by tests and provider parity evidence.

- OpenXR Glow-off background/visibility fix (2026-11-14): controller precomposition is now allowed only with a transparent (`clear_color[3] == 0`) projection clear. The previous opaque black clear (`0,0,0,1`) plus the screen-underlay destination-alpha blend hid the virtual screen; using an opaque clear with precomposition also left the finite screen quad transparent outside its silhouette, so the runtime backdrop was visible. Default Glow-off now uses the normal screen pass with an opaque black full-viewport clear, then the transparent Filament controller/laser overlay. Unit coverage in `tests/test_openxr_vulkan.py` asserts opaque clears do not enter precomposition. OpenXR Simulator capture with Pico 4 auto render scale (`1843x2016` per eye) showed a visible stereo screen and sampled frame corners at RGB `(0,0,0)`; the live preview used source `3840x1920`, screen footprint `960x556`, and the direct `downsample_lanczos_rcas` path.
- Verification after OpenXR background fix (2026-11-14): focused OpenXR/screen suites pass on both environments (`425 passed, 1 skipped` each); shader manifest and `spirv-val` pass. ROCm full suite: `2773 passed, 70 skipped`. CUDA full suite: `2806 passed, 36 skipped` with one order-dependent `test_quality_scale_gpu_preprocess_matches_final_pipeline_size[100%-capture_size1]` CUDA context failure; the same test passes in isolation and `tests/test_pipeline.py` passes as a file (`206 passed`). The simulator capture after the fix showed visible stereo screen content with all sampled frame corners exactly RGB `(0,0,0)`.
- Media Player GUI/output ownership (2026-11-14): The capture-mode display label `Input File` is now `Media Player` / `媒体播放器` while the persisted value remains `File`. In File mode the main GUI keeps only the source-mode selector and hides every media control/button, including path, open file/disc, transport, seek, volume, and status. Local Viewer and OpenXR own the complete media workflow through the shared media bar/browser: file and disc opening, mounts, directory navigation, playlist controls, and explicit Open (single-click select; double-click or Open activates). Starting File mode with no saved path now opens the output browser as the intended initial state without surfacing a false media error; stale saved paths still report the error. Focused CUDA/ROCm tests pass (`76 passed` on each environment).
- Media Player UI verification (2026-11-14): CUDA and ROCm both pass the integrated media/GUI/Local Viewer/OpenXR suite (`643 passed, 1 skipped` each), including hidden main-GUI media widgets, Media Player localization, empty-path browser startup, Local Viewer browse/open dispatch, and OpenXR browse/open dispatch. Browser preview confirmed the explicit localized Open button at the bottom-right while retaining mounts, path navigation, playlist controls, and double-click activation.
- Local Viewer media overlay invisibility root cause (2026-11-14): media bar/browser/pointer `VulkanFpsOverlay` instances were created before the swapchain but were omitted from `_create_swapchain().available_overlays`, so `on_swapchain_recreated()` never built their framebuffers. `record_rects()` then always returned false (`not self._framebuffers`). The media overlays are now included in swapchain image-usage registration and receive both `on_swapchain_recreated` and `on_swapchain_destroyed`; focused CUDA/ROCm integration suites pass (`733 passed, 1 skipped` each).
- Recent media history and capture-tool UX (2026-11-14): `MediaBrowser` now has a stable JSON history (`media-recent.json`) shared across Local Viewer/OpenXR sessions. Successful media opens prepend the resolved path; the browser shows up to five recent items with a delete `x`, and both viewer and OpenXR dispatch recent-open/recent-remove through the revisioned command channel. History is included in browser texture keys so deletion redraws immediately. The main GUI capture-mode selector still displays the Capture Tool label/dropdown in Media Player mode, but the dropdown is disabled; all media controls remain hidden. The browser also exposes an explicit localized Open button.
- Media playback speed/UI closure (2026-11-15): `MediaCaptureSource` now decodes video on a bounded `MediaFramePump` (default 8 frames, `D2S_MEDIA_FRAME_BUFFER`) instead of letting a slow inference consumer back-pressure the demuxer. The presentation clock remains wall-clock based and stale queued frames are discarded, so a 4K120 source still advances one source second per wall second while the 3D pipeline consumes about 30 FPS. A direct FFmpeg-AMF probe with a deliberately slow consumer measured `playback_fps=60`, consumer `28.55 FPS`, `speed_ratio=1.0` over 10 seconds. Pausing stops the pump but retains the queued frames and last displayed frame for warm resume/seeking. The Local Viewer media bar now follows the reference player hierarchy: times above a slim full-width timeline, a larger accent-ring Play/Pause target, large 64 px secondary controls, text-fit Open File/Open Disc buttons, previous/next playlist controls, and equal outer padding / equal flexible gutters around the three control groups. Volume dragging maps to the inset slider track rather than the whole bar. The shared media inventory now mirrors Oku3D at exactly 59 video and 49 image extensions, with Pillow/OpenCV/FFmpeg still-image fallback. Runtime pipeline media-depth reuse now requires an exact source identity match `(media_generation, source_frame_index, source_pts)` plus matching source-target/render-size/depth-settings keys and a 250 ms maximum age (`D2S_MEDIA_DEPTH_REUSE_MAX_AGE_MS`); changed content, missing identity, seek/reopen, source switch, render-size change, or depth-setting change fails closed. If inference is late for changed content, the pipeline skips that output update rather than substituting stale depth; cursor-only reuse remains a separate gated path.
- Local Viewer player-bar polish (2026-11-15): the media bar now follows the supplied Bilibili-style reference hierarchy while retaining Desktop2Stereo-specific Open File/Open Disc controls: timestamps above a slim full-width scrubber; a prominent 80 px accent-ring Play/Pause control; 64 px previous/next/±10s/mute targets; equal outer margins and equal flexible gutters between the left/utility/transport groups; and an inset volume slider whose click/drag coordinates map to the visible track. Pointer polling supplements GLFW cursor events so controls can still reveal when the viewer uses click-through cursor passthrough.
- Stable FPS plan progress (2026-11-15): Phase 0 baseline is documented in `docs/stable-fps-baseline.md`. Phase 1 exact-depth identity is implemented: media frames carry `(media_generation, source_frame_index, source_pts)` through `PollingCaptureRunner`, the pipeline cache key includes that identity plus source-target/render-size/depth-settings, and changed or ambiguous content fails closed. Debug output now carries the media identity and `media_depth_cache_reason`. A pure `StableCadenceGovernor` policy module (`stereo_runtime/cadence_governor.py`) with 72/60/45/30 hysteresis, queue/depth-age guards, and observe-only default is unit-tested; it is not yet wired to change presentation cadence.
- Stable FPS observability/observe run (2026-11-15): `FPSBreakdown` now emits media generation/source frame/PTS, exact-cache reason, depth reuse/age, OpenXR render time, and observe-only cadence active/proposed/reason/queue/drop fields. Local Viewer metrics now emit `present_unique_fps` and `present_repeat_fps` separately from `content_fps`. A 40s 4K HDR local-viewer run with `D2S_CADENCE_GOVERNOR_OBSERVE=1` and target 59 Hz stayed `cadence_active=59 / proposed=59 / reason=steady`; presentation was 58.05-59.16 FPS, unique content 31.78-32.32 FPS, and changed frames reported `depth_cache=no_cache` rather than reusing unrelated depth. The baseline document records the run and remaining cadence-governor control work.

## GPU media/capture frame-pool follow-up (2026-11-15)

- The D3D11VA HDR video path now uses a slot-indexed ROCm tensor pool in
  `capture/media_d3d11.py`. The decoder's shared BGRA texture slots are copied
  on a dedicated HIP stream, then the consumer stream is ordered with
  `wait_stream`; per-frame `stream.synchronize()` is gone. Keep the pool sized
  to the native decoder ring (8) so a slot is not overwritten before its
  previous consumer work is ordered.
- The native FFmpeg D3D11 decoder closes both shared fence `HANDLE`s and maps
  PQ and HLG BT.2020 plus SDR full/studio range through the D3D11 Video
  Processor to SDR BT.709. Unsupported hardware/codecs still fall back to
  AMF/software.
- `apply-wc-rocm-patches.py` now builds a six-slot per-D3D11-texture HIP tensor
  pool, uses a dedicated capture stream, waits on the consumer stream only when
  a slot wraps, and orders the consumer stream against the copy before calling
  the frame handler. The installed `src/python3/Lib/site-packages/wc_rocm`
  wrapper must be regenerated with this patch and the native `_wc_rocm.pyd`
  rebuilt.
- `capture/backends/windows_capture_event.py` defaults CUDA WGC to bounded
  output-buffer reuse (6) and passes `output_buffer_count=6` to the patched
  ROCm wrapper. `D2S_WGC_REUSE_OUTPUT_BUFFER=0` and
  `D2S_WGC_OUTPUT_BUFFER_COUNT=N` remain explicit overrides.
- Verified 4K HDR media: import p50 ~0.20 ms / p95 ~1.08 ms; Local Viewer
  media read p50 ~0.32 ms / p95 ~0.62 ms; OpenXR media read p50 ~0.40-0.44 ms
  / p95 ~1.4-1.9 ms, buffer 8/8, decode pump ~120 fps. OpenXR rendered
  non-black SBS; its harness stop still produced Windows `0xC0000409` in the
  simulator/Filament teardown path (Local Viewer exits cleanly).
- Monitor and Window `WindowsCaptureROCm` Local Viewer smoke runs exit 0.
  The native WGC-only 4K desktop probe measured ~38 fps, so do not attribute
  that ceiling to a CPU readback in the D2S capture path.

## SteamVR OpenXR startup crash follow-up (2026-11-15)

- Bug report: AMD RX 9060 XT, OpenXR Link, Monitor capture, system default
  SteamVR/OpenXR crashed with `0xC0000005` immediately after
  `Vulkan queue topology`, before reference-space/session logs.
- Stabilization: ROCm Vulkan Glow prewarm now runs only after
  `_create_session_and_swapchains()`, and it is skipped when the persisted/
  environment Glow mode is explicitly `off`. Do not move this prewarm back
  before the XR session exists.
- Stabilization: keep the bundled `wc_rocm` capture copy on the shared current
  CUDA/HIP stream. The experimental dedicated HIP capture stream was reverted
  because concurrent HIP capture during SteamVR Vulkan initialization is an
  unnecessary AMD driver risk. Keep the six-slot tensor pool and shared-stream
  ordering.
- Verified after the change: OpenXR Simulator + Monitor capture reached
  `Reference space selected: STAGE` and logged
  `ROCm Vulkan compute glow pre-warm skipped: configured mode off`; SteamVR
  without an active HMD entered standby and exited 0. A headset-connected
  SteamVR retest is still required for final end-to-end confirmation.

## Media playback timing and tearing (2026-11-15)

- Root cause of 120 fps judder: Windows `time.monotonic()` on the tested host
  advanced only in ~15.6 ms quanta, while a 120 fps source frame is 8.33 ms.
  Media position, frame-pump pacing, OpenCV/NVDEC deadlines and the playback
  anchor now use `time.perf_counter()` (QPC). Do not use `monotonic()` for media
  timestamps or pacing.
- Buffered source selection now uses the decoder's actual emitted frame period
  (`_last_source_frame_duration`) and waits for the newest source frame whose PTS
  has reached the media clock. It no longer consumes an older frame merely
  because the exact next sample is a few milliseconds late. This removes
  alternating 1/2/3-source-frame jumps when 120 fps input is sampled at 59/60/72
  fps. Timeout holds the last valid frame and retries on the next consumer tick.
- Local Viewer media playback now forces VSync even when the general `VSync`
  setting is false. File/Video/Image capture resolves to
  `FIFO_LATEST_READY`/`FIFO`; `Present ASAP` may reduce queue latency but cannot
  switch a tear-free swapchain to `IMMEDIATE` or `MAILBOX`. OpenXR presentation
  continues through the runtime compositor, which is already tear-free.
- Verified with the 4K 120 fps HDR10 sample from 60 s: QPC clock ratio was
  0.999736 over 27.01 s in Local Viewer and 1.000114 over 21.00 s in OpenXR
  (errors -7.1 ms and +2.4 ms respectively). Local Viewer logged
  `Present mode: FIFO_LATEST_READY vsync=True`. Source-PTS tick tests cover
  59/60/72/90/120 Hz output against 120 fps input. Full suite:
  `2816 passed, 70 skipped`.

## OpenXR media browser selection and shared sizing (2026-11-15)

- Root cause of dead file-row clicks in OpenXR: `_handle_media_overlay_input()`
  correctly emitted `action="entry"` plus a path value, but
  `_dispatch_media_overlay_hit()` only handled the Local Viewer encoding
  `"entry:<path>"`. File rows therefore did nothing while bar buttons worked.
  The dispatcher now handles `hit == "entry"` with its value and resolves to
  `browse_select` (first click) or `browse_open` (double click).
- OpenXR entry selection is locked from trigger-down and committed on release.
  Ray smoothing can move by a few pixels during the press; requiring the release
  frame to still hit the same tiny row made clicks cancel. The presenter updates
  `browser_selection` optimistically on release so the row highlights before the
  media state file refreshes.
- Shared browser sizing is now `1600x1200` (4:3). The main file rows are about
  91 px high with 21 px text; top/bottom browser actions are at least 56 px and
  the sidebar uses 56-60 px item targets, following the Horizon/MetaXR 48 px
  minimum interaction target. OpenXR uses a 0.94 x 0.90 screen fit; Local Viewer
  uses a 0.98 x 0.88 eye fit. Browser painting and hit testing share the same
  geometry.
- OpenXR Simulator live verification: single trigger click selected
  `F:\Videos\d2s lossless scailing`, wrote
  `{"action":"browse_select","value":{"path":"F:\\Videos\\d2s lossless scailing"}}`,
  updated `browser_selection`, and rendered the blue selected-row state. Full
  suite: `2817 passed, 70 skipped`.

## Media browser spacing, playlist handoff, and audio (2026-11-15)

- Local Viewer and OpenXR use the same `1600x1200` media browser texture and the
  same painting/hit-test geometry. Do not fork the browser layout in either
  presenter. The Local Viewer browser is verified in the real Vulkan
  Half-SBS window, including single-click row selection, Open navigation, and
  the large left/right-eye presentation.
- Browser footer actions use a `48 px` content inset and `24 px` group gap in
  texture coordinates. This keeps Previous / Next / Clear aligned with the
  sidebar content inset and prevents the group from hugging the lower-left
  corner after scaling into each eye.
- Playlist auto-advance must return the next decoded frame, not the recursive
  `grab()` result. `_finish_video_stream()` previously returned
  `(frame, size)`, which became a tuple `frame_raw` and crashed preprocessing
  with `TypeError: frame_raw must be a torch.Tensor or numpy.ndarray`. The
  regression is covered by `tests/test_capture_media.py`.
- Windows media audio prefers the WASAPI default output device. MME can open
  successfully but later fail writes with `PortAudioError` and "no driver
  installed"; use `D2S_MEDIA_AUDIO_DEVICE` only as an explicit override, and
  always fall back to the system default if the preferred device cannot open.
  Runtime audio write failures must set `audio_error`, stop/close the audio
  stream and FFmpeg audio process, and never escape as an unhandled thread
  exception.
- Verification (2026-11-15): full suite `2821 passed, 70 skipped`; a live Local
  Viewer run played media for 20 seconds with no `audio_error`, opened the
  shared browser, selected a row, and navigated a directory through the
  in-output Open action. Screenshots:
  `.scratch/media-client-test-20261115/viewer-footer-spacing-verified.png` and
  `.scratch/media-client-test-20261115/browser-footer-spacing-final-preview.png`.

## OpenXR sampling flicker on Quest 2 over Virtual Desktop (2026-11-15)

- Wireless Quest 2 debug target: `192.168.0.192:5555` (`hollywood`,
  Android 14 / SDK 34). Virtual Desktop client PID `6121` reports a stable
  `90/90 FPS`, `Tear=0`, `Stale=0`, and `Stale2/5/10/max=0/0/0/0`, so the
  observed flicker is not a lost-headset-compositor frame.
- Root cause: `build_projection_screen_sampling_plan()` used a hard ~1%
  native-scale threshold. Small head-pose changes moved the projected screen
  footprint between roughly 1893, 1918, and 1975 px for a 1920 px source,
  repeatedly toggling `downsample_lanczos_rcas`, `native_mip`, and
  `upscale_easu`. The presenter applied every new plan immediately, causing
  visible sharpness/scale pulsing even though XR submission stayed at target.
- Stabilization: keep a 10% native deadband around source width, quantize
  non-native quality widths to 64 px, and require a candidate sampling plan to
  persist for at least 0.60 seconds and 8 frames before applying it. Source
  resolution changes (playlist/media changes) still switch immediately.
- Verified on the Quest 2 + Virtual Desktop path with a 75-second OpenXR run:
  only one sampling plan was applied (`1920x800 native_mip`), media decode was
  `23.97 FPS`, capture/runtime were `24 FPS`, XR presentation was `71.9 FPS`,
  `xr_no_fresh=0`, and headset VrApi remained `90/90`, `Stale=0`, `Tear=0`.
  Full suite: `2824 passed, 70 skipped`.

## OpenXR media cadence and source-order stability (2026-11-15)

- 24 fps media on the 90 Hz OpenXR Simulator must consume the nearest
  compositor tick, not wait until the nominal source timestamp has passed.
  `_select_presentable_output_frame()` permits at most half an XR tick early,
  producing the required 3/4/4/4 tick pulldown instead of every frame landing
  four ticks late (22.5 fps) and overflowing the presenter queue.
- A selected `_pending_output` must never be replaced by another queued media
  frame before that pending frame is rendered/committed. The presenter now
  returns the existing pending frame and leaves the queue untouched, preventing
  a forward skip caused by selecting ahead.
- When decoder cadence already matches playback cadence, `_take_buffered_frame`
  preserves source order and only drops stale frames after more than roughly
  three source periods of lag. Higher-rate sources still use deterministic
  decimation. `media_stale_drops` reports bounded catch-up drops.
- OpenXR now records the actual committed media source sequence when
  `D2S_OPENXR_SCREEN_INTERVAL_TRACE=1`; use committed source indexes, not the
  pre-render selection trace, when judging playback order.
- A/B result: this is not AMD-only. With AMD Vulkan forced off and CUDA +
  RTX 2070 Vulkan forced on via `VK_ICD_FILENAMES`/`VK_DRIVER_FILES`, the same
  source-order class reproduced (including startup commit gaps and queue
  overflows). The pure NVIDIA NVDEC/TensorRT path also showed more severe
  startup throttling. Do not attribute this playback bug solely to ROCm.
- Final AMD ROCm + OpenXR Simulator verification: 735 committed media frames
  from source 38 through 776 had exactly one startup gap (38 -> 43) and then a
  contiguous sequence; XR submission stayed about 90 fps. The user confirmed
  the live playback is stable.
- Verification: focused ROCm and CUDA suites each `546 passed, 2 skipped`.
  ROCm full suite `2832 passed, 70 skipped`. CUDA full suite produced the
  known order-dependent `test_quality_scale_gpu_preprocess_matches_final_pipeline_size[100%-capture_size1]`
  context error after `2863 passed, 37 skipped`; the test passes alone and the
  complete `tests/test_pipeline.py` file passes `208 passed`.
- Do not commit `src/desktop2stereo/settings.yaml`; it contains user-local media
  path, resume position, display identity, and playback state.

## 4K120 HDR media deterministic decimation and refresh-rate matching (2026-11-15)

- Do not wall-clock-skip arbitrary 2/3/4/5 source frames for heavy 4K120
  media. File playback now selects a deterministic 3:1 source cadence
  (`0,3,6,9...`) at the decoder frame-pump boundary when source is >=90 fps and
  the source pixel count is at least `3840x1600`. Default target is 40 fps;
  `D2S_MEDIA_DECIMATION_TARGET_FPS` can override it and `<=0` disables this
  cadence cap.
- Decimated source frames are consumed in strict FIFO order and paced by source
  PTS plus a minimum playback period. Do not bypass the wall clock entirely:
  doing that fills `raw_q` faster than runtime consumption and causes overwrite
  jumps/fast-forward behavior. Do not re-drop queued decimated frames by wall
  clock either.
- Audio remains 1.0x real time. This mode does not slow playback and does not
  reuse stale depth. The visual update rate follows the actual depth+SBS
  throughput, while source time advances naturally.
- For high-frame-rate media, request `XR_FB_display_refresh_rate` 120 Hz when
  the runtime enumerates it. On Quest 2 this lets the actual ~40 fps output land
  every third 120 Hz tick. Runtimes that do not expose 120 Hz fall back
  unsupported; the simulator currently exposes no refresh-rate extension.
- Simulator verification on
  `F:\Videos\【顶级画质】B站首支4K 120FPS HDR10影片《文字大战》\P1-【4K 120FPS HDR10】文字大战.mp4`
  showed `media_decode_fps≈40`, actual SBS `≈38 fps`, and committed source
  deltas overwhelmingly exactly `3`; steady state had no dynamic 6/12/24-frame
  jumps. Two startup queue overflows remain during initial priming.
- LSFG is not installed on this host and is an external final-window capture
  tool; it cannot directly interpolate OpenXR per-eye swapchains. If frame
  generation is added later, interpolate final per-eye/SBS color frames, not
  depth alone. Interpolated depth without corresponding color/occlusion data is
  not considered safe.
- Focused ROCm and CUDA media/OpenXR/output tests after this change:
  `520 passed, 2 skipped` in each environment.

## 2026-11-15 media repair follow-up

Canonical current lessons and measured limitations are in AGENTS.md under
"Media timeline, XR input and playlist repairs". The previous statement that
Lossless Scaling is not installed is obsolete: the user provided its location
as D:\Lossless Scaling. No LSFG integration was added in this repair.
The remaining native ROCm presenter command-coalescing bug was covered by a
new regression test. The post-repair Quest run had no input focus and zero
presented frames, so it is not acceptance evidence. Do not claim complete
CUDA/ROCm headset smoothness from that run or from tests alone.

## Media remote-input isolation

See AGENTS.md "Media-player controller desktop isolation" for the guards and
verification. Desktop/window forwarding is preserved; file/video/image mode
retains player/XR controls but cannot inject Windows input. Both bundled
backend regression runs passed 566 tests with 1 skip. The newest live ROCm
VDXR repro had no HMD form factor and zero presented frames, so it is not a
successful black-screen fix or hardware interaction acceptance.

## 2026-11-16 media AV/pause verification

Current source-PTS audio/display synchronization, GPU pause-frame ownership,
clock conversion, measured ROCm Quest 2 results and CUDA hardware limitation
are recorded in AGENTS.md under "Media audio/display clock and pause ownership".
The measured AV error is PortAudio DAC vs OpenXR predicted display time, not
headset acoustic/video recording. RTX 2070 was disabled (Windows code 22), so
CPU fallback is not CUDA hardware acceptance. See the ignored run summary
runtime-diagnostics/media-acceptance/rocm-av-final-summary.json for this run.

## Media tick scheduler rollback (2026-11-17)

- The OpenXR integer-tick scheduler and the OpenXR-only 24 fps startup override
  were rejected after the user reported severe Quest 2/VDXR judder. Roll back to
  the prior float `_media_next_present_at` deadline and the deterministic 40 fps
  startup path. Do not reintroduce a frame-counter/tick scheduler merely because
  source-index deltas look regular; the headset view is the acceptance signal.
- Keep the already-verified audio clock, pause-frame ownership, ordered media
  queues, controller isolation, and playlist behavior. The Local Viewer cadence
  target API remains available; OpenXR no longer retargets the active media
  source to 24 fps.
- ROCm Quest 2 rollback check: 1750 presents, steady-state source-index deltas
  all 3, source-PTS speed 1.00017x, audio DAC-vs-display median -9.51 ms and
  p95 4.65 ms, zero PCM/device underruns. Predicted display intervals still show
  the runtime's 1/2-tick pulldown, so this is source-cadence evidence, not a
  claim of visually perfect compositor pacing.
- A follow-up experiment that advanced the float deadline with
  `media_playback_period_s` was rejected: the live ROCm Quest 2 run fell to
  0.9932x source-PTS speed (0.9973x in steady state), despite retaining source
  deltas of 3. Reverted to the rollback scheduler; do not use playback period as
  a replacement for the source frame pump/display-tick phase without a new
  end-to-end design.
- A source-PTS -> actual-XR-tick attempt (40 fps rational phase, no 24 fps
  target) was also rejected: the live ROCm Quest 2 run produced only 680
  presents and 0.4538x source-PTS speed with a long stall. It was fully
  reverted. Do not reintroduce any source-PTS tick mapping without proving that
  queue starvation and source-time speed remain within acceptance bounds.
- Raising `D2S_MEDIA_DECIMATION_TARGET_FPS` from 40 to 60 was also rejected:
  the ROCm Quest 2 run reached only 0.7905x source-PTS speed with source deltas
  of 2, so the GPU/presenter path cannot sustain 60 fps without a separate
  optimization. Keep the default 40 fps target until measured end-to-end
  headroom exists.
- The OpenXR refresh-rate extension returns wrapped `c_float` scalars.
  `_request_media_display_refresh_rate()` must unwrap every enumerate/get result;
  otherwise the request raises `ValueError` and never changes refresh. After the
  fix VDXR confirmed `supported=(72.0,)`, `requested=72.0`, `actual=72.0`. The
  40 fps steady run then measured 1.00006x source-PTS speed; the refresh fix is
  retained independently of the rejected scheduler experiments.
- Use the confirmed runtime display period (`_display_period_s`) for the media
  half-tick deadline check instead of the jittery CPU loop duration. The
  retained ROCm Quest 2 run measured 1.00003x source-PTS speed with source
  deltas of 3. Do not use `media_playback_period_s` to advance the float
  deadline; that variant measured 0.99731x and was reverted.
- VDXR rejects an unenumerated 80 Hz refresh request with
  `DisplayRefreshRateUnsupportedFBError`; only 72 Hz is currently available.
  Do not assume 40 fps can be made integral by switching this runtime to 80 Hz.
- Two parallel inference workers did not rescue the 60 fps target: the ROCm
  Quest 2 run measured 0.6870x source-PTS speed. Keep single-worker 40 fps as
  the present throughput ceiling unless the capture/runtime synchronization
  path is optimized separately.
- Full regression environments: ROCm `2905 passed, 70 skipped`; CUDA
  `2717 passed, 257 skipped`. CUDA hardware remains unavailable
  (`torch.cuda.is_available() == False`), so no CUDA headset acceptance is
  claimed.


## Hardware-adaptive media cadence work in progress (2026-11-17)

- User now explicitly requires hardware-adaptive rates and original playback
  duration. A default fixed 40/30 FPS cap is no longer an accepted solution.
  MediaCadenceController selects source divisors from measured decode/runtime/
  presentation service cost, reduces on sustained overload, and waits for
  sustained headroom before recovering one divisor. Source PTS stays in
  original source-frame units; the environment FPS override is an explicit
  ceiling, not the production default.
- Adaptive changes drain already-selected buffered frames before changing the
  source divisor. Never clear that queue to force a faster recovery; that
  produced large 49/57/65-source-frame jumps during the first experiment.
- The Local Viewer reports its actual output refresh to the source controller;
  it no longer forces a process-global fixed media target. OpenXR reports its
  actual predicted display period and keeps the existing float scheduler.
- Preserve linear-light pixel-coverage filtering. Fusing the existing integer
  horizontal box filter and sRGB transfers, including the transposed vertical
  pass, removes repeated full-frame Torch intermediates. GPU comparisons cover
  float16/float32, 2/3/4 ratios and non-contiguous transposed tensors. CPU, RGBA,
  uint8, non-integral ratios and compiler failures retain the reference filter.
- The initial roughly 40 ms "SBS" measurement included output-quality work,
  not just packing. Standalone packing was about 1 ms. Do not label a grouped
  stage as one kernel. The fused-filter A/B sustained 30 FPS / 1.000001x source
  speed on the ROCm Local Viewer 4K120 source, versus about 15 FPS / 0.51x
  before optimization, with identical quality settings.
- D3D11 decode-ahead external fence waits otherwise interleave with inference
  on the default HIP stream. Complete the required owned ring-image clone on
  the importer stream before publishing, and record its consumer stream. This
  remains GPU-resident. Do not launch an unused FFmpeg raw pipe when the active
  decoder is the native ffmpeg-d3d11va-gpu backend.
- Clean adaptive ROCm tail test: selected 24 FPS in this hardware/load/profile,
  steady source speed 1.000336x, steady source deltas all 5, no new PCM/device
  underruns, DAC-vs-submission absolute error p95 about 24.55 ms. However the
  46.333 s presented source span took 46.820 s from first to last presentation.
  Startup overload still adds about 0.49 s; original-duration acceptance is NOT
  complete and must not be claimed from the steady-state speed alone.
- Do not run GPU regression tests concurrently with playback benchmarks.
  Those compete for GPU/context startup and contaminate adaptive rate evidence.
- Post-change OpenXR hardware acceptance is pending: after a runtime close,
  Virtual Desktop returned to its desktop environment. Subsequent sessions
  were SYNCHRONIZED with zero layers/presents and are explicitly failures,
  not passing runs. Preserve Guardian/proximity state and have the user return
  Virtual Desktop to VR before measuring several videos in one XR session.


## Media cadence/source-clock continuation (2026-11-17 evening)

- The earlier adaptive decoder cost was not a valid per-output service metric:
  NVDEC batches can wait for many original frames. When the look-ahead queue
  is nonstarving, those waits must not lower the proven playback rate. Lock
  a sustained 1.0x rate, require 15 seconds and 25% next-rung service headroom
  to recover, and also treat missing selected-frame delivery as over-budget
  even if wall-clock source speed remains 1.0x through catch-up drops.
- NVDEC explicitly uses an owned non-default CUDA decode stream. Its copy
  stream waits for that decode stream only; discarded intermediate batches
  release their decoder surfaces BEFORE fetching the next ring batch. Actual
  short final batch length, not requested length, advances source identity.
- Presentation-synchronized media holds the first real source frame while
  warmup/calibration runs. Four GPU-complete executions of that actual frame
  measure initial service cost; discard the engine-init sample and select an
  initial divisor with downstream headroom. No user playback clock or PCM
  playback starts until the first successful presentation. Resume re-anchors
  to its first newly presented frame but does not rerun calibration.
- Prepare future media frames by the measured capture-return-to-presentation
  latency. This is an internal scheduling lead, NOT an audio delay, source-PTS
  alteration or playback-rate adjustment. Reused XR frames cannot increase
  that latency estimate. FIFO chosen media frames must remain ordered at WSI:
  Local Viewer media uses plain FIFO, never FIFO_LATEST_READY; desktop capture
  retains latest-ready behavior.
- The previous ~170 ms EOF "duration error" included decoder/audio cleanup.
  Acceptance records EOF at entry BEFORE cleanup and uses an explicit single
  requested-file playlist, not an implicit folder scan. A decoded item at or
  beyond declared duration must not block ordered EOF; decode-ahead reaching
  EOF cannot stop the last source-time interval or audio early.
- Natural AAC EOF can precede the final video frame slightly. Record audio
  decoder EOF and trailing PCM silence separately, rather than labeling its
  natural partial final callback an underrun. Underruns before decoder EOF and
  PortAudio device underflows remain reported; decoder failure is not success.
- Current CUDA FIFO/EOF retests: 23.976 fps anime had source deltas all 1 and
  ~6.56 ms EOF duration difference; 60 fps recording selected 30 fps, deltas
  all 2 and ~43.18 ms duration difference. No new steady video skips in either
  measured segment. The one recording audio "underrun" was 36 ms before video
  EOF and is now separately classified as natural audio EOF; post-change live
  audio retest remains necessary. These are timestamp ledgers, not acoustic
  measurements or measured physical scanout times.
- A sequential six-case CUDA/ROCm FIFO/EOF batch is running via exec session
  81140; inspect its authoritative live status before waiting/restarting. Logs
  and JSONs are under ignored runtime-diagnostics/media-acceptance/20261117-matrix
  with *-fifo-eof names. Some early cases precede the latest delivery-rate/audio
  EOF fixes and must not be claimed as final current-code acceptance.
- Latest hardware state: Quest 2 reachable, proximity enabled/normal and
  HEADSET_UNMOUNTED; Guardian still disabled from its inherited state. No
  proximity/boundary changes were made. ADB attachment or wake does not prove
  XR input focus; user must wear/connect Virtual Desktop in VR for OpenXR
  hardware presentation acceptance. Goal remains incomplete.


## Native H.264 padding, current test results and remaining work (2026-11-17)

- Repeated ROCm 1080p H.264 tests initially fell back to FFmpeg because the
  native decoder compared D3D11 texture dimensions against visible output.
  Macroblock padding (1088 texture rows for 1080 visible rows) is legitimate.
  Native process_frame now validates AVFrame width/height minus cropping and
  supplies explicit VP source/destination/output rectangles. Rebuilt/deployed
  native DLL SHA256: 569ff8333b53eab871ade07ee8f1b71016a78f414575edc66b16546d45361f63.
  Subsequent 1080p tests remained ffmpeg-d3d11va-gpu with no fallback.
- Resume now anchors only to an output at or after the first newly captured
  resume index, never a pre-pause queued frame. The controller ignores its
  first two seconds after that epoch to avoid downshifting on wakeup/preroll.
- Each selected queue item owns its selected playback rate and terminal-partial
  status. Reading the current global rate after a pop can retag an older frame
  during a cadence change. Pipeline metadata now preserves the terminal flag.
  Partial NVDEC EOF batches advance by the actual returned original count.
- Source-index regularity alone is insufficient. The analyzer also reports PTS
  gap candidates. One 60 fps MKV tail gap (468.417 -> 468.450) is in the ORIGINAL
  video, confirmed with offline FFmpeg showinfo; it is not a runtime drop.
  Reference output is retained under the ignored matrix folder as
  recording60-original-eof-reference.log. Do not invent an absent 468.433 frame.
- CUDA anime current-verify was interrupted by a .viewer seek request and has
  extra generations; it cannot prove uninterrupted duration. The separate
  cuda-local-anime24-uninterrupted run has 719 presents, deltas all 1,
  EOF duration difference -6.01 ms, and no new PCM/device underruns.
- Current-code six-case local matrix files use *-current-verify names. ROCm
  120 fps source selected 30 fps (step 4) and showed zero source-index/PTS
  anomalies, source speed about 1.000235x and EOF error +0.34 ms. ROCm anime
  selected 23.976 fps with continuous source indices. ROCm recording retained
  60 fps; its sole PTS candidate is the original MKV gap above. CUDA recording
  selected 30 fps (step 2), continuous selected indices and EOF error -0.63 ms.
- CUDA 4K120 still downshifted 20 -> 15 fps after sustained overload. Its EOF
  source duration was about 30.0375 s for 30.0 s, and its clock-ledger AV absolute
  p95 was about 38.58 ms. Its terminal short batch was correctly marked at
  capture but the old presenter log omitted that flag; propagation is now
  fixed and has focused regression coverage. Do not call the whole goal done.
- Latest nearest-subsystem ROCm regression: 961 passed, 1 skipped. Separate
  CUDA gate: 710 passed, 1 skipped. Two desktop-input tests previously depended
  on user-local/stale media UI state after pipeline tests; their desktop-only
  fixtures now explicitly isolate the media-mode predicate. Production media
  controller isolation remains unchanged and separately covered.
- Exec sessions 81140, 47011 and 71708 are terminal. Last single-file retest was
  exec 35230; inspect its handle/process status before waiting or restarting.
  No gameplay/cadence benchmark should overlap real GPU regression work.
- Remaining: validate current OpenXR on a worn, VR-connected Quest/VDXR session;
  do not accept SYNCHRONIZED/zero-presents as proof. Tighten local presentation
  deadline behavior and prepare-lead selection if the CUDA transition/late
  terminal image persists. Source preparation already has a measured lead,
  but Local Viewer fresh frames are still submitted ASAP rather than held to
  an explicit source-PTS presentation deadline. Do not resurrect rejected
  OpenXR integer-tick/source-tick schedulers to patch this local issue.
- The objective remains active: all of local + OpenXR source order, real speed,
  original playback duration and AV synchronization must be proved. Clock-ledger
  evidence excludes physical scanout, Virtual Desktop transport and headset
  acoustics; it is not end-to-end acoustic/visual acceptance.


### End-of-turn verification handoff

- Terminal-partial status now propagates through _attach_capture_debug; the
  latest nearest-subsystem ROCm gate is clean: 961 passed, 1 skipped, only the
  existing mss deprecation warnings. The scroll-sign test also isolates live
  physical input; the decode-pacing test mocks capture.media.time only, not
  the global time module used by background keyboard-watch threads.
- CUDA anime uninterrupted retest is terminal: 719 presents, all source deltas
  1, EOF difference -6.01 ms, no new PCM/device underruns. Its AV timestamp
  absolute p95 is ~33.41 ms; this remains a DAC/submission ledger, not scanout.
- Exec 35230 is terminal. Active last check is exec 90531, CUDA Local Viewer
  4K120 HDR tail, with pause/resume, current metadata propagation and control
  auditing. Files are cuda-local-hdr120-terminal-check.* in the ignored matrix
  directory. Revalidate this exact handle/process before waiting or restarting.
- Next local step: inspect that check, especially its selected-rate transition,
  terminal partial count, PTS candidates and timing. If needed, add a source-PTS
  presentation deadline to Local Viewer media rather than merely increasing
  preparation lead. Keep desktop latest-wins and the accepted OpenXR float
  scheduler unchanged. OpenXR current-code real-headset coverage still missing.

- Exec 90531 has now been independently observed terminal (exit 0); no media acceptance or pytest process remains. Inspect its saved terminal-check JSON/summary next, not a live wait.

- Latest CUDA terminal-check is NOT acceptance: whole source speed 0.988391x;
  a 30.0 s source segment took 30.291299 s (291.30 ms late). First steady segment
  23.446 fresh fps / 0.976925x, later 17.592 fresh fps / 1.005913x after adaptive
  change. Selected-index and native/counted-PTS anomalies are zero; the one EOF
  partial is now correctly reported. PCM/device underrun deltas zero; timestamp
  AV absolute p95 40.57 ms. This confirms that regular source indices and good
  audio counters do not prove original playback duration.
- Highest-priority next fix is the shared source-PTS/prepare/display deadline
  contract: decode-ahead cannot retain a separate minimum emit phase that keeps
  an overload-induced delay forever. Keep selected FIFO frames and plan future
  divisors, then hold prepared media to absolute presentation deadlines on the
  Local Viewer. Validate before changing the accepted OpenXR float scheduling;
  no integer tick workaround or image-quality reduction is authorized.


## Verified Quest source-clock work after connection (2026-11-17)

- User confirmed Quest connection. Real VDXR presentation was independently
  observed FOCUSED with two retained layers and readable headset screenshots.
  Sensor/Guardian states were only read, never changed.
- OpenXR now selects media by the live source epoch against QPC-converted
  predicted display time, with a half-display-period nearest-tick tolerance.
  This is an absolute FLOAT source deadline, not an integer frame/tick mapping.
  The existing float scheduler remains the fallback when no source provider
  exists. A single preroll frame can start the epoch; pause retains the pending
  output and displays cached GPU eyes; resume uses the new epoch. Old seek/open
  generations are rejected BEFORE GPU ring conversion.
- The acceptance ledger now records only successful on_media_presented feedback,
  not pre-xrEndFrame commits. The same converted predicted display clock is
  reused for scheduling and AV feedback. It also reports applied controls,
  missing requested paths and scenario-thread errors; partial scenarios cannot
  return a false passing exit code. PermissionError on atomic control-file
  replace is retried boundedly, because Windows readers can briefly hold it.
- Real 220-second ROCm/Quest2/VDXR source-clock test covered three requested
  videos in one XR session. Steady before/after-pause results:
  * anime23.976: 23.974/23.979 fresh FPS, 0.999926/1.000104x source speed,
    all selected source steps 1, no index/PTS anomalies.
  * recording60: 30.011/30.086 fresh FPS, 1.000373/1.002873x speed,
    selected steps 2, no index/PTS anomalies.
  * 4K120 HDR: 39.992/40.003 fresh FPS, 0.999794/1.000082x speed,
    selected steps 3, no index/PTS anomalies.
  All sampled sessions FOCUSED. Pause observations retained one identical
  source image with two layers. New steady PCM/device underrun deltas zero.
  AV absolute p95 ~16.31/15.48/16.73 ms by PortAudio DAC vs predicted-display
  timestamp ledger; this is NOT a headset acoustic/scanout recording.
- Headset VrApi samples separately confirmed 72/72, Stale=0, Tear=0.
  Raw logs are ignored matrix files rocm-openxr-source-clock-headset-vrapi*.log.
- A subsequent multi-file EOF test measured anime and recording tails but its
  scenario failed before HDR: Windows PermissionError during command replacement,
  and its old explicit playlist auto-opened an unrequested file. Both are now
  made explicit/repaired in the test harness. Do not treat that partial test as
  full duration acceptance. Preserve original folder/managed playlist behavior
  in product code; the harness now keeps one active requested file per switch.
- Current EOF rerun handle exec 89605 (rocm-openxr-quest-eof-complete.*) was
  confirmed alive but only SYNCHRONIZED/state3, zero layers/presents. Headset
  screenshot was black and UI dump exposed vrshell only. User has been asked
  to return Virtual Desktop to VR; the same process is waiting, not restarted.
  Revalidate its exact process/handle before any wait or further GPU benchmark.
- Remaining full objective: current-code real XR three-file EOF duration proof,
  repeat final Local Viewer matrix with absolute deadlines/independent controls,
  run regression after live tests stop, and user-visible smoothness/audio check.
  Stable source speed alone does not establish whole-file duration or sound
  arriving at headset speakers in sync with physical panel scanout.


## Quest EOF restoration and clock-epoch proof (2026-11-17)

- User restored the nonblack Quest session. rocm-openxr-quest-eof-restored ran
  FOCUSED and reached EOF for all three requested files without scenario errors
  or missing files. Its apparent 13..70 ms duration differences exposed a
  measurement mismatch: callback arrival is not the predicted display epoch,
  and command-file processing completion is not the source pause instant.
- The harness now stores presentation_at_relative_s and exact source-clock
  pause/resume epochs. The analyzer uses those epochs, not a processing delay,
  for duration and playback speed. MediaCaptureSource publishes paused_at and
  resumed_at as part of its live presentation clock.
- A first XR image can finish initialization AFTER its predicted tick. The
  presenter must not anchor source time in that unsubmitted past. It explicitly
  reports late_first_submission_fallback for that first epoch. Normal supported
  frames retain xr_predicted_display_qpc; unsupported runtime conversion uses
  submitted_frame_fallback at successful submission, not the beginning of the
  CPU loop. This is not a claim of measured physical scanout time.
- Current clock-ledger EOF test independently reached all three EOFs with rc=0,
  scenario_errors=[], missing_media_paths=[] in one real Quest/VDXR session:
  * anime: remaining source 30.030030 s, playing 30.036124 s, +6.09 ms;
    steady 23.978/23.977 FPS, 1.000083/1.000036x, selected steps 1.
  * 60 FPS recording: remaining 30.0 s, playing 30.003042 s, +3.04 ms;
    steady 29.950/30.012 FPS, 0.998333/1.000359x, selected steps 2.
  * 4K120 HDR: remaining 29.999 s, playing 30.002954 s, +3.95 ms;
    steady 39.982/39.991 FPS, 0.999548/0.999776x, selected steps 3.
  Both index and PTS anomaly counts zero in the measured segments. New steady
  PCM/device underrun deltas zero, AV absolute p95 13.69/12.90/17.36 ms by
  PortAudio DAC vs XR time ledger. All sampled session states FOCUSED.
- Current harness also records eye-image dimensions, projection-swapchain
  dimensions, runtime-to-presentation latency and model/output dimensions. Do
  not call a 4K120 source file a measured 4K60 output result; actual eye images
  and stage times must accompany any such performance claim.
- Exec 14532 and 91515 are terminal. Latest nearest-subsystem ROCm regression
  after epoch tests: 990 passed, 1 skipped; selected lint and diff checks pass.
- In progress: exec 84094 is a sequential owned batch: full 120 FPS video in
  ROCm OpenXR first (max 385s), then six Local Viewer tail cases (ROCm/CUDA x
  anime/recording/HDR). The OpenXR child PID 72664 was confirmed live under
  launcher PID 79440 but SYNCHRONIZED/zero-presents after the prior runtime
  close; user has been asked to switch Virtual Desktop back to VR. Never run
  GPU regression tests while this batch is active or restart it from a stale
  observation. If it times out, retain the rc=3 no-presentation failure; local
  batch continues sequentially. Whole-film/current-local acceptance is still
  required and is not replaced by the passing thirty-second XR tail proof.


## Windows bundled Python environments

- Use `src/python3_cuda/python.exe` for CUDA benchmarks and tests. The
  ROCm 7 environment is `src/python3/python.exe`; never infer CUDA from
  a generic `python` command or run CUDA acceptance through the ROCm interpreter.


## Verification gate

- Do not consider source edits complete until relevant tests have been run and passed. Add or update focused regression tests for behavior changes, then run the focused module and broader related checks when practical. If a required test cannot run, state exactly what remains unverified instead of implying completion.

## XR black-screen diagnosis constraints (2026-11-29)

- User clarification: for the current black-screen investigation, use the local
  `C:\Users\zjuli\OpenXR-Simulator` runtime and `mcp__openxr_simulator_*` MCP
  tools. Do not substitute `metavr xrsim` / MetaXRSimulator.
- Rejected hypothesis: a stale Pico headset preset was not the root cause. The
  runtime correctly detects `Oculus Quest2`; auto-correction to the Quest 2
  preset is useful hardening, but must not be reported as the black-screen fix.
- Confirmed symptom: XR keeps running while the headset image is entirely
  black. In media playback, diagnostics still reported roughly 60.5 decode FPS,
  50 fresh screen frames/s, 71.9 XR presents/s, active Vulkan composition, and
  zero projection/overlay failures. A Quest ADB screenshot was completely black.
  Monitor capture in the same OpenXR path was visible, so compare media-mode
  composition against the working monitor path rather than treating this as an
  app crash.
- Launch the app under test with `XR_RUNTIME_JSON` set only in that process to
  `C:\Users\zjuli\OpenXR-Simulator\openxr_simulator.json`. Use the local
  simulator MCP to inspect session state, capture the composed frame, and read
  simulator logs.
- Useful stage boundary already built into the presenter:
  `D2S_SBS_CAPTURE_DIR` writes pre-projection left/right eye images. Use that to
  separate black upstream SBS/media output from a later OpenXR composition or
  Filament-clear failure.

- Local MCP simulator isolation (2026-11-29): launching the app with only
  `XR_RUNTIME_JSON=C:\Users\zjuli\OpenXR-Simulator\openxr_simulator.json`
  produced a FOCUSED session, 1340+ frames, and a clearly visible media image in
  `openxr_simulator_capture_screenshot`. The same media mode was all-black over
  VirtualDesktopXR on Quest. Therefore the media/depth/SBS pipeline and generic
  OpenXR layer submission are not globally black; the remaining fault is in the
  VDXR/Quest-specific presentation path or a runtime/adapter interaction.
- Use `mcp__openxr_simulator_*` for every XR test from this point unless the user
  explicitly requests a physical Quest run.

- Confirmed root cause for the reproduced XR/media black screen (2026-11-29):
  persisted `Media Playback Position` was `346.35s` on a `346.410333s` file.
  `MediaCaptureSource._open()` clamped that to `duration - 0.05s`, inside the
  EOF tail; only a few frames decoded, the pipeline then repeated/stalled, and
  every XR output was black. This was not a headset-preset or resolution fault:
  the same `2619x2857` per-eye target displayed correctly when playback started
  at 10 seconds.
- Fix: `_safe_media_position()` with a 0.5s EOF guard. Startup/play resumes in
  the final 0.5s restart at zero; explicit seeks clamp to `duration - 0.5s` so
  the final decodable image can be held. Regression test added in
  `tests/test_capture_media.py`.
- Local OpenXR Simulator MCP verification: malformed saved position `346.35s`
  now restarted to zero; diagnostics showed `source_pts` advancing to `19.733`,
  `media_decode_fps=59.64`, `xr_present_fps=90`, and a visible stereo media
  capture at per-eye `2619x2857`. Related tests: `1029 passed, 7 skipped`.
- Every XR rendering test must continue to use the local `openxr_simulator` MCP
  with `XR_RUNTIME_JSON=C:\Users\zjuli\OpenXR-Simulator\openxr_simulator.json`;
  do not use MetaXRSimulator / `metavr xrsim` unless explicitly requested.
- ROCm eye tearing (2026-12-25, RX 9060 XT): `hipMemcpy` device-to-device does not block
  the host. It returns in ~0.01 ms and, with inference queued on the same stream, finishes up
  to 24 ms later, so a Vulkan read submitted right after it saw partial eye buffers. Any
  HIP->Vulkan buffer handoff without an external semaphore must use
  `RocmVulkanImageImporter.copy_tensors_to_buffers_and_wait` (own non-blocking stream +
  bounded event poll). The Vulkan glow source, JPEG encoder and local viewer still call
  `copy_tensor_to_buffer` directly and have not been checked.
