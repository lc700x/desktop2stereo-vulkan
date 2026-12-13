from __future__ import annotations

import math
import re
from dataclasses import dataclass


DEFAULT_XR_HEADSET_MODEL = "PICO 4 / 4 Ultra"
XR_HEADSET_HORIZONTAL_FOV_DEG = 60.0


@dataclass(frozen=True)
class XRHeadsetPreset:
    key: str
    category: str
    display_name: str
    distance_m: float
    # Application sampling tier, not a claim about a vendor's exact panel
    # specification. It is selected by the GUI headset model.
    resolution_tier_k: int
    # Multiplier of the OpenXR runtime's recommended eye image size used by
    # the Headset optimized mode. The runtime's recommended/max extents still
    # clamp the actual swapchain dimensions.
    recommended_render_scale: float = 1.0

    @property
    def width_m(self) -> float:
        return round(self.distance_m * 2.0 * math.tan(math.radians(XR_HEADSET_HORIZONTAL_FOV_DEG) * 0.5), 2)

    @property
    def height_m(self) -> float:
        return round(self.width_m * 9.0 / 16.0, 2)

    @property
    def diagonal_in(self) -> int:
        return round(math.hypot(self.width_m, self.height_m) / 0.0254)


XR_HEADSET_PRESETS = tuple(sorted((
    # Use published panel-to-default-eye-buffer ratios in Headset optimized
    # mode where vendors document both values. Other models retain the runtime
    # recommendation; projection sampling adapts to the live swapchain.
    # Huawei VR Glass: 1600x1600 per eye; vendor states 70/90 Hz by mode.
    XRHeadsetPreset("Huawei VR Glass", "vr", "Huawei VR Glass", 1.5, 2),
    # Meta official default render target is 1728x1760 per eye at scale 1.0.
    XRHeadsetPreset("Meta VR Glasses", "vr", "Meta VR Glasses", 1.5, 4, 1.0),
    # YVR 1: published product specs list 2160x2160 per eye at 90 Hz.
    XRHeadsetPreset("YVR 1", "vr", "YVR 1", 1.5, 4),
    # YVR2 official recommended eye buffer is 1600x1600.
    XRHeadsetPreset("YVR 2", "vr", "YVR 2", 1.5, 4, 1.0),
    # Play For Dream MR: official display 3840x3552/eye; recommended buffer 2880x2664.
    XRHeadsetPreset("Play For Dream MR", "vr", "Play For Dream MR", 1.5, 8, 4.0 / 3.0),
    # Qiyu X: 2560x2560 per eye with pancake optics (user-provided spec).
    XRHeadsetPreset("Qiyu X", "vr", "Qiyu X", 1.5, 8),
    # QIYU official spec: 2160x2160 per eye, 90 Hz.
    XRHeadsetPreset("Qiyu 3", "vr", "Qiyu 3", 1.5, 4),
    # QIYU official spec: 2560x1440 total, 90 Hz (1280x1440 per eye).
    XRHeadsetPreset("Qiyu Dream", "vr", "Qiyu Dream", 1.5, 2),
    # QIYU official spec: 3664x1920 total, 90 Hz.
    XRHeadsetPreset("Qiyu Dream Pro", "vr", "Qiyu Dream Pro", 1.5, 4),
    # QIYU official spec: 3664x1920 total, 90 Hz.
    XRHeadsetPreset("Qiyu Mix", "vr", "Qiyu Mix", 1.5, 4),
    # Lenovo product material gives 3664x1920 total and 72/90 Hz; support article
    # specifies 93-degree FOV.
    XRHeadsetPreset("Lenovo Legion VR700", "vr", "Lenovo Legion VR700", 1.5, 4),
    XRHeadsetPreset("Meta Quest 2", "vr", "Meta Quest 2", 1.3, 2, 1.24),
    XRHeadsetPreset("Meta Quest 3", "vr", "Meta Quest 3", 1.3, 4, 1.24),
    XRHeadsetPreset("Meta Quest 3S", "vr", "Meta Quest 3S", 1.3, 4, 1.09),
    XRHeadsetPreset("Meta Quest Pro", "vr", "Meta Quest Pro", 1.1, 4, 1.23),
    # PICO documents 2160px/eye against a 1504px default eye buffer for PICO 4.
    XRHeadsetPreset("PICO 4 / 4 Ultra", "vr", "PICO 4 / PICO 4 Ultra", 20.0, 4, 1.44),
    # Neo 3's 1832x1920 panel/eye and ~1500x1500 default buffer give a
    # geometric-mean scale of about 1.25.
    XRHeadsetPreset("PICO Neo3", "vr", "PICO Neo3", 1.5, 4, 1.25),
    # PICO lists 3840x3552 per eye, but not a default OpenXR eye buffer.
    XRHeadsetPreset("Pico Space Pro", "vr", "PICO Space Pro", 1.5, 8),
    XRHeadsetPreset("HTC VIVE XR Elite", "vr", "HTC VIVE XR Elite", 20.0, 4),
    XRHeadsetPreset("HTC VIVE Focus 3 / Vision", "vr", "HTC VIVE Focus 3 / Vision", 1.5, 4),
    XRHeadsetPreset("HTC VIVE Pro / Cosmos", "vr", "HTC VIVE Pro / Cosmos", 1.5, 2),
    XRHeadsetPreset("Valve Index", "vr", "Valve Index", 1.5, 2),
    XRHeadsetPreset("Pimax Crystal / Light", "vr", "Pimax Crystal / Light", 1.0, 8),
    # Pimax lists Crystal Super at 3840x3840 per eye and Dream Air at
    # 3840x3552 per eye; both map to the 8K-class sampling tier.
    XRHeadsetPreset("Pimax Crystal Super", "vr", "Pimax Crystal Super", 1.0, 8),
    XRHeadsetPreset("Pimax Dream Air", "vr", "Pimax Dream Air", 1.0, 8),
    XRHeadsetPreset("Pimax 8K/5K/Artisan", "vr", "Pimax 8K/5K/Artisan", 1.5, 8),
    XRHeadsetPreset("DPVR E4 / E3", "vr", "DPVR E4 / E3", 1.0, 4),
    XRHeadsetPreset("Sony PS VR2", "vr", "Sony PS VR2", 2.0, 4),
    XRHeadsetPreset("Apple Vision Pro", "vr", "Apple Vision Pro", 1.5, 8),
    XRHeadsetPreset("Varjo Aero / XR-3", "vr", "Varjo Aero / XR-3", 1.5, 8),
    XRHeadsetPreset("Viture One / Pro / Lite", "ar", "Viture One / Pro / Lite", 3.0, 2),
    XRHeadsetPreset("RayNeo Air 2 / 3 / 2s / Plus", "ar", "RayNeo Air 2 / 3 / 2s / Plus", 4.0, 2),
    XRHeadsetPreset("XREAL Air / Air 2 / Pro", "ar", "XREAL Air / Air 2 / Pro", 4.0, 2),
    XRHeadsetPreset("Rokid Max / Max Pro / AR Lite", "ar", "Rokid Max / Max Pro / AR Lite", 6.0, 2),
    XRHeadsetPreset("Huawei Vision Glass", "ar", "Huawei Vision Glass", 4.0, 2),
    XRHeadsetPreset("Thunderobot Air 1S", "ar", "Thunderobot Air 1S", 4.0, 2),
), key=lambda preset: preset.display_name.casefold()))

_PRESETS_BY_KEY = {preset.key: preset for preset in XR_HEADSET_PRESETS}
_PRESETS_BY_DISPLAY = {preset.display_name: preset for preset in XR_HEADSET_PRESETS}
_PRESET_ALIASES = {
    "小派Super": "Pimax Crystal Super",
    "小派 Super": "Pimax Crystal Super",
    "Pimax Super": "Pimax Crystal Super",
    "DreamAir": "Pimax Dream Air",
    "Dream Air": "Pimax Dream Air",
    "小派 Dream Air": "Pimax Dream Air",
    "雷鸟 Air 2 / 3 / 2s / Plus": "RayNeo Air 2 / 3 / 2s / Plus",
    "雷神 Air 1S": "Thunderobot Air 1S",
    "华为 Vision Glass": "Huawei Vision Glass",
    "Pico 4 / 4 Ultra": "PICO 4 / PICO 4 Ultra",
    "PICO 4 / PICO 4 Ultra": "PICO 4 / PICO 4 Ultra",
    "Pico Neo 3": "PICO Neo3",
    "Pico Space Pro": "Pico Space Pro",
    "YVR1": "YVR 1",
    "YVR2": "YVR 2",
    "Play for Dream MR": "Play For Dream MR",
}
_SYSTEM_NAME_PRESETS = (
    (("qiyudreampro",), "Qiyu Dream Pro"),
    (("qiyudream",), "Qiyu Dream"),
    (("huaweivrglass",), "Huawei VR Glass"),
    (("metavrglasses",), "Meta VR Glasses"),
    (("qiyux",), "Qiyu X"),
    (("qiyu3",), "Qiyu 3"),
    (("qiyumix",), "Qiyu Mix"),
    (("lenovolegionvr700",), "Lenovo Legion VR700"),
    (("yvr2",), "YVR 2"),
    (("yvr1",), "YVR 1"),
    (("playfordreammr",), "Play For Dream MR"),
    (("quest3s",), "Meta Quest 3S"),
    (("quest3",), "Meta Quest 3"),
    (("questpro",), "Meta Quest Pro"),
    (("quest2",), "Meta Quest 2"),
    (("picospacepro",), "Pico Space Pro"),
    (("pico4ultra",), "PICO 4 / 4 Ultra"),
    (("pico4",), "PICO 4 / 4 Ultra"),
    (("piconeo3",), "PICO Neo3"),
    (("vivexrelite",), "HTC VIVE XR Elite"),
    (("vivefocus3", "vivefocusvision"), "HTC VIVE Focus 3 / Vision"),
    (("vivepro", "vivecosmos", "cosmos"), "HTC VIVE Pro / Cosmos"),
    (("valveindex",), "Valve Index"),
    (("pimaxcrystalsuper", "crystalsuper", "pimaxsuper"), "Pimax Crystal Super"),
    (("pimaxdreamair", "dreamair"), "Pimax Dream Air"),
    (("pimaxcrystal", "crystal"), "Pimax Crystal / Light"),
    (("pimax8k", "pimax5k", "pimaxartisan"), "Pimax 8K/5K/Artisan"),
    (("dpvrsuper", "dpvre4", "dpvre3"), "DPVR E4 / E3"),
    (("playstationvr2", "psvr2"), "Sony PS VR2"),
    (("visionpro",), "Apple Vision Pro"),
    (("varjoaero", "varjoxr3"), "Varjo Aero / XR-3"),
)


def _normalized_system_name(value: str | bytes | None) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def detect_xr_headset_preset(value: str | bytes | None) -> XRHeadsetPreset | None:
    """Map an OpenXR runtime system name to the closest UI headset preset."""
    normalized = _normalized_system_name(value)
    if not normalized:
        return None
    for tokens, preset_key in _SYSTEM_NAME_PRESETS:
        if any(token in normalized for token in tokens):
            return _PRESETS_BY_KEY[preset_key]
    return None


def controller_model_for_xr_headset(headset_key: str | None) -> str | None:
    key = resolve_xr_headset_preset(headset_key).key
    key_folded = key.casefold()
    if key.startswith("Meta Quest"):
        return "QUEST"
    if key_folded.startswith("pico"):
        return "PICO"
    if key == "Valve Index":
        return "INDEX"
    if key.startswith("HTC VIVE"):
        return "VIVE"
    return None


def resolve_xr_headset_preset(value: str | None) -> XRHeadsetPreset:
    text = str(value or "").strip()
    text = _PRESET_ALIASES.get(text, text)
    preset = _PRESETS_BY_KEY.get(text) or _PRESETS_BY_DISPLAY.get(text)
    return preset or _PRESETS_BY_KEY[DEFAULT_XR_HEADSET_MODEL]


def format_xr_headset_option(preset: XRHeadsetPreset, locale: str = "EN") -> str:
    return preset.display_name


def xr_headset_options(locale: str = "EN") -> list[str]:
    return [format_xr_headset_option(preset, locale) for preset in XR_HEADSET_PRESETS]


def xr_headset_to_display(value: str | None, locale: str = "EN") -> str:
    return format_xr_headset_option(resolve_xr_headset_preset(value), locale)


def display_to_xr_headset(value: str | None) -> str:
    text = str(value or "").strip()
    for preset in XR_HEADSET_PRESETS:
        if text == preset.key or text == preset.display_name:
            return preset.key
        if f"/ {preset.display_name} -" in text:
            return preset.key
    return resolve_xr_headset_preset(text).key
