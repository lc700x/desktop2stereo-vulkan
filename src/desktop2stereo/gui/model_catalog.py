"""Lightweight depth-model metadata for GUI startup."""

V25_GUI_MODEL_NAMES = (
    "Distill-Any-Depth-Small",
    "Distill-Any-Depth-Base",
    "Distill-Any-Depth-Large",
    "InfiniDepth-Small",
    "InfiniDepth-SmallPlus",
    "InfiniDepth-Base",
    "InfiniDepth-Large",
    "ZipDepth-Base",
    "ZipDepth-Small",
    "Depth-Anything-V2-Small",
    "Depth-Anything-V2-Base",
    "Depth-Anything-V2-Large",
    "Video-Depth-Anything-Small",
    "Video-Depth-Anything-Base",
    "Video-Depth-Anything-Large",
    "DA3-SMALL",
    "DA3-BASE",
    "DA3-LARGE",
    "DA3-GIANT",
    "DA3NESTED-GIANT-LARGE",
    "DA3MONO-LARGE",
    "DA3METRIC-LARGE",
    "Depth-Anything-V2-Metric-Outdoor-Small",
    "Depth-Anything-V2-Metric-Outdoor-Base",
    "Depth-Anything-V2-Metric-Outdoor-Large",
    "Depth-Anything-V2-Metric-Indoor-Small",
    "Depth-Anything-V2-Metric-Indoor-Base",
    "Depth-Anything-V2-Metric-Indoor-Large",
    "Metric-Video-Depth-Anything-Small",
    "Metric-Video-Depth-Anything-Base",
    "Metric-Video-Depth-Anything-Large",
    "depth-anything-small",
    "depth-anything-base",
    "depth-anything-large",
    "depth-anything-indoor-large",
    "depth-anything-outdoor-large",
    "DepthPro-Large",
    "DepthPro2-S",
    "DepthPro2-B",
    "DepthPro2-L",
    "DepthPro2-H",
    "MoGe3-L",
    "MoGe3-G",
    "FlashDepth-S",
    "FlashDepth-L",
    "FlashDepth-Full",
)


def _model_license(name):
    if name.startswith("DepthPro2-"):
        return {"license_id": "apple-research-only", "research_only": False}
    if name.startswith("MoGe3-"):
        return {"license_id": "cc-by-nc-sa-4.0", "research_only": False}
    if name.startswith("FlashDepth-"):
        return {"license_id": "apache-2.0", "research_only": False}
    return {}


def _resolutions_for_model(name):
    if name.startswith("DepthPro2-"):
        # Depth Pro 2 pads native input to multiples of 32; its DINOv3
        # backbone uses patch 16. Keep both constraints exact.
        return [320, 352, 384, 448, 512, 640, 768]
    if name.startswith(("MoGe3-", "FlashDepth-")):
        # MoGe-3 uses DINOv2 patch 14. FlashDepth-S/L train at 518
        # (37x14); Full supports the higher 2K streaming inference profile.
        return [294, 336, 392, 448, 518]
    if name in {"ZipDepth-Base", "ZipDepth-Small"}:
        return [192, 224, 288, 352, 384, 448, 512]
    if name.startswith("InfiniDepth-"):
        return [192, 240, 304, 336, 384, 448, 512]
    if name.startswith("DA3"):
        return [182, 224, 280, 322, 378, 434, 504]
    if name == "DepthPro-Large":
        return [1536]
    return [196, 238, 294, 336, 392, 448, 518]


GUI_MODEL_CATALOG = {
    name: {
        "resolutions": _resolutions_for_model(name),
        **_model_license(name),
    }
    for name in V25_GUI_MODEL_NAMES
}
