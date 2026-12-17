# SPDX-License-Identifier: GPL-3.0-only
"""The output node sets: the blueprint files ComfyUI lists for this pack, and their place in the example workflows."""
import glob
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The workflows are kept apart from the node pack: BSMT_WORKFLOWS names their folder; without it these tests are skipped.
WORKFLOWS = os.environ.get("BSMT_WORKFLOWS", "")
SETS = {
    "BS Output - Light Video (H.264)": {"CreateVideo": 1, "SaveVideo": 1},
    "BS Output - Master Video (ProRes)": {"CreateVideo": 2, "SaveVideo": 2, "SaveAudio": 1, "StringConcatenate": 2},
    "BS Output - Frames (PNG 16-bit)": {"SequenceIO_SavePNG": 1, "CreateVideo": 1, "SaveVideo": 1, "SaveAudio": 1, "StringConcatenate": 2},
    "BS Output - Frames (EXR 32-bit)": {"SequenceIO_SaveEXR": 1, "CreateVideo": 1, "SaveVideo": 1, "SaveAudio": 1, "StringConcatenate": 2},
}


def _load(name):
    with open(os.path.join(ROOT, "subgraphs", name + ".json"), encoding="utf-8") as fh:
        return json.load(fh)


def _inner(wf, node_type):
    return [n for n in wf["definitions"]["subgraphs"][0]["nodes"] if n["type"] == node_type]


def test_the_folder_holds_exactly_the_four_sets():
    found = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(ROOT, "subgraphs", "*.json")))
    assert found == sorted(SETS)


@pytest.mark.parametrize("name", sorted(SETS))
def test_a_set_is_one_node_with_its_definition(name):
    wf = _load(name)
    subs = wf["definitions"]["subgraphs"]
    assert len(wf["nodes"]) == 1 and len(subs) == 1 and wf["links"] == []
    sg, node = subs[0], wf["nodes"][0]
    assert node["type"] == sg["id"] and node["title"] == name and sg["name"] == name
    assert sg["category"] == "Bone-Studio Minimax Tools/Output" and len(sg["description"]) > 40
    counts = {}
    for n in sg["nodes"]:
        counts[n["type"]] = counts.get(n["type"], 0) + 1
    assert counts == SETS[name]
    slots = [i["name"] for i in node["inputs"]]
    assert slots[:2] == ["images", "audio"] and "fps" in slots
    assert all(i.get("link") is None for i in node["inputs"])          # nothing dangles: the set is dropped in unconnected
    widgets = [i for i in node["inputs"] if "widget" in i]
    assert len(widgets) == len(node["widgets_values"])                 # every value on the node has its slot
    ids = {n["id"] for n in sg["nodes"]} | {sg["inputNode"]["id"], sg["outputNode"]["id"]}
    assert all(link["origin_id"] in ids and link["target_id"] in ids for link in sg["links"])


def test_light_video_is_h264_in_an_mp4():
    wf = _load("BS Output - Light Video (H.264)")
    save = _inner(wf, "SaveVideo")[0]["widgets_values"]
    assert save[1:5] == ["mp4", "h264", "re-encode", 18]


def test_master_is_prores_422_ten_bit_with_a_preview_and_lossless_sound():
    wf = _load("BS Output - Master Video (ProRes)")
    makes = [n["widgets_values"] for n in _inner(wf, "CreateVideo")]
    assert [24, 10, "sRGB", "422", "none"] in makes                    # 10-bit 4:2:2 is what makes the core pick ProRes 422 HQ
    saves = [n["widgets_values"] for n in _inner(wf, "SaveVideo")]
    assert any(s[1:3] == ["mov", "prores"] for s in saves) and any(s[1:3] == ["mp4", "h264"] for s in saves)
    assert sorted(n["widgets_values"][1] for n in _inner(wf, "StringConcatenate")) == ["_audio", "_preview"]
    node = wf["nodes"][0]
    assert node["widgets_values"][-1] == "422" and any("444" in (i.get("label") or "") for i in node["inputs"])


def test_frames_are_sixteen_bit_png_or_float_exr_numbered_from_1001():
    png = _inner(_load("BS Output - Frames (PNG 16-bit)"), "SequenceIO_SavePNG")[0]["widgets_values"]
    assert png[1:3] == ["frame.####", 1001] and "16" in png and png[-1] is False       # no workflow copy in every frame
    exr = _inner(_load("BS Output - Frames (EXR 32-bit)"), "SequenceIO_SaveEXR")[0]["widgets_values"]
    assert exr[1:3] == ["frame.####", 1001] and "float" in exr and "srgb_to_linear" in exr and "zip" in exr
    for name in ("BS Output - Frames (PNG 16-bit)", "BS Output - Frames (EXR 32-bit)"):
        wf = _load(name)
        assert _inner(wf, "SaveVideo")[0]["widgets_values"][1:3] == ["mp4", "h264"]     # the preview that comes with the frames
        assert [o["name"] for o in wf["nodes"][0]["outputs"]] == ["folder", "video"]


@pytest.mark.parametrize("path", (sorted(glob.glob(os.path.join(WORKFLOWS, "h3_video_*.json"))) if WORKFLOWS else []), ids=os.path.basename)
def test_video_examples_offer_the_outputs_as_flat_zones(path):
    """The examples carry the same outputs as the sets, one zone each and no subgraph: the light video runs, the rest wait muted."""
    with open(path, encoding="utf-8") as fh:
        wf = json.load(fh)
    zones = {g["title"]: g["bounding"] for g in wf["groups"] if g["title"].startswith("OUTPUT: ")}
    assert sorted(zones) == ["OUTPUT: FRAMES (EXR 32-BIT) - MUTED", "OUTPUT: FRAMES (PNG 16-BIT) - MUTED", "OUTPUT: LIGHT VIDEO (H.264)",
                             "OUTPUT: MASTER VIDEO (PRORES) - MUTED", "OUTPUT: SOUND (FLAC) - MUTED"]

    def inside(title):
        x, y, w, h = zones[title]
        return [n for n in wf["nodes"] if x <= n["pos"][0] <= x + w and y <= n["pos"][1] <= y + h]

    def named(node):
        return node.get("widgets_values_named") or {}

    light = {n["type"]: n for n in inside("OUTPUT: LIGHT VIDEO (H.264)")}
    assert sorted(light) == ["CreateVideo", "GetNode", "SaveVideo"] and light["SaveVideo"].get("mode", 0) == 0
    assert "h264" in light["SaveVideo"]["widgets_values"] and "mp4" in light["SaveVideo"]["widgets_values"]
    master = {n["type"]: n for n in inside("OUTPUT: MASTER VIDEO (PRORES) - MUTED")}
    assert master["SaveVideo"]["mode"] == 2 and master["CreateVideo"]["mode"] == 2
    assert "prores" in master["SaveVideo"]["widgets_values"] and "mov" in master["SaveVideo"]["widgets_values"]
    assert master["CreateVideo"]["widgets_values"][1:4] == [10, "sRGB", "422"]
    png = [n for n in inside("OUTPUT: FRAMES (PNG 16-BIT) - MUTED") if n["type"] == "SequenceIO_SavePNG"]
    exr = [n for n in inside("OUTPUT: FRAMES (EXR 32-BIT) - MUTED") if n["type"] == "SequenceIO_SaveEXR"]
    assert len(png) == 1 and len(exr) == 1 and png[0]["mode"] == 2 and exr[0]["mode"] == 2
    assert png[0]["widgets_values"][1:3] == ["frame.####", 1001] and "16" in png[0]["widgets_values"]
    assert exr[0]["widgets_values"][1:3] == ["frame.####", 1001] and "float" in exr[0]["widgets_values"]
    flac = [n for n in inside("OUTPUT: SOUND (FLAC) - MUTED") if n["type"] == "SaveAudio"]
    assert len(flac) == 1 and flac[0]["mode"] == 2
    for title in zones:                                 # each zone reads the result by name
        gets = sorted(n["widgets_values"][0] for n in inside(title) if n["type"] == "GetNode")
        assert gets and all(name.endswith(("_IMAGES", "_AUDIO")) for name in gets), (title, gets)
