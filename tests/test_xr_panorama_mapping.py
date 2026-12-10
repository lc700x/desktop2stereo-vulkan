from pathlib import Path
import json
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = ROOT / "src" / "desktop2stereo" / "xr_viewer" / "environments"
PANORAMA_SHADER = ROOT / "src" / "desktop2stereo" / "shaders" / "d2s_projection_panorama.frag"


def test_all_panorama_profiles_use_equirectangular_full_sphere_sources():
    panorama_profiles = []
    for profile_path in sorted(ENVIRONMENTS.glob("*/profile.json")):
        profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
        if profile.get("environment_type") != "panorama":
            continue
        background = profile.get("background")
        assert isinstance(background, dict), profile_path
        assert background.get("type") == "equirectangular", profile_path
        assert (profile_path.parent / str(background.get("image"))).is_file(), profile_path
        panorama_profiles.append(profile_path.parent.name)

    assert panorama_profiles == [
        "hdr_aurora", "hdr_cloud", "hdr_katong", "hdr_lakesky",
        "hdr_skycloud", "hdr_universe",
    ]


def test_vulkan_panorama_shader_maps_the_full_equirectangular_sphere():
    shader = PANORAMA_SHADER.read_text(encoding="utf-8")

    assert "atan(d.x,-d.z)/(2.0*PI)+0.5" in shader
    assert "0.5-asin(clamp(d.y,-1.0,1.0))/PI" in shader


def test_panorama_card_previews_keep_a_consistent_16_9_perspective_frame():
    for key in (
        "hdr_aurora", "hdr_cloud", "hdr_katong", "hdr_lakesky",
        "hdr_skycloud", "hdr_universe",
    ):
        with Image.open(ENVIRONMENTS / key / "preview.jpg") as preview:
            assert preview.size == (640, 360), key
            assert preview.mode == "RGB", key
