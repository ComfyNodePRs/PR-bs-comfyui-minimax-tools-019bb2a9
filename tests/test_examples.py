# SPDX-License-Identifier: GPL-3.0-only
"""The example workflows keep the studio's house style: named zones, Set and Get nodes between them, no subgraphs."""
import glob
import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The workflows are kept apart from the node pack: BSMT_WORKFLOWS names their folder; without it these tests are skipped.
WORKFLOWS = os.environ.get("BSMT_WORKFLOWS", "")
H3_FILES = (sorted(glob.glob(os.path.join(WORKFLOWS, "*.json"))) if WORKFLOWS else [])
LTX_FILES = (sorted(glob.glob(os.path.join(WORKFLOWS, "ltx25", "*.json"))) if WORKFLOWS else [])
AUDIO_FILES = (sorted(glob.glob(os.path.join(WORKFLOWS, "audio", "*.json"))) if WORKFLOWS else [])
FILES = H3_FILES + LTX_FILES + AUDIO_FILES              # the same house style for every family
pytestmark = pytest.mark.skipif(not FILES, reason="set BSMT_WORKFLOWS to the folder of the workflows to run these tests")
HOUSE, OFF = "#3f789e", "#444444"
HEAD = 30                                               # a node's title bar sits above its position


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _zone_of(wf):
    """Node id -> title of the one zone that holds it."""
    out = {}
    for node in wf["nodes"]:
        x, y = node["pos"][0], node["pos"][1]
        w, h = node["size"][0], node["size"][1]
        inside = [g["title"] for g in wf["groups"]
                  if g["bounding"][0] <= x and x + w <= g["bounding"][0] + g["bounding"][2]
                  and g["bounding"][1] <= y - HEAD and y + h <= g["bounding"][1] + g["bounding"][3]]
        assert len(inside) == 1, (node["type"], node.get("title"), inside)
        out[node["id"]] = inside[0]
    return out


def test_there_are_forty_three_examples():
    assert len(H3_FILES) == 43


def test_there_are_fourteen_ltx_examples():
    assert len(LTX_FILES) == 14


@pytest.mark.parametrize("path", LTX_FILES, ids=os.path.basename)
def test_ltx_examples_use_core_nodes_set_get_and_the_sigmas_curve_only(path):
    """They open on a plain ComfyUI with KJNodes and NKD Sigmas Curve: none of this pack's nodes, no other pack."""
    types = {n["type"] for n in _load(path)["nodes"]}
    assert not [t for t in types if t.startswith(("BSH3", "NKD", "MiniMax")) and t != "NKDSigmasCurve"], sorted(types)
    assert "NKDSigmasCurve" in types
    assert {"SetNode", "GetNode", "LTXVAddGuide", "LTXVCropGuides", "GetICLoRAParameters"} <= types


def test_there_are_two_audio_examples():
    assert [os.path.basename(f) for f in AUDIO_FILES] == ["ace_music_v1_flash_text_to_music.json", "fish_audio_drama3_voice_and_dialogue.json"]


def _curve_values(curve):
    """What NKD Sigmas Curve returns for a curve of straight segments: its values at steps + 1 evenly spaced points, scaled by max_sigma."""
    data, steps, top = json.loads(curve["widgets_values"][0]), curve["widgets_values"][1], curve["widgets_values"][2]
    points = sorted(data["points"])
    out = []
    for i in range(steps + 1):
        t = i / steps
        k = max(j for j in range(len(points) - 1) if points[j][0] <= t)
        (x0, y0), (x1, y1) = points[k][:2], points[k + 1][:2]
        out.append((y0 + (t - x0) / (x1 - x0) * (y1 - y0)) * top)
    out[-1] = 0.0
    return out


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_typed_sigmas_reach_the_sampler_through_nkd_sigmas_curve(path):
    """Sigmas are reshaped with NKD Sigmas Curve: every typed list goes through one, and a curve of straight segments returns the list's own values."""
    wf = _load(path)
    nodes = {n["id"]: n for n in wf["nodes"]}
    for link in wf["links"]:
        origin, target, slot = nodes[link[1]], nodes[link[3]], link[4]
        if origin["type"] != "ManualSigmas":
            continue
        assert target["type"] == "NKDSigmasCurve" and target["inputs"][slot]["name"] == "reference_sigmas", (target["type"], target.get("title"))
        if json.loads(target["widgets_values"][0]).get("interpolation") == "linear":
            typed = [float(v) for v in origin["widgets_values"][0].replace(",", " ").split()]
            assert _curve_values(target) == pytest.approx(typed, abs=1e-7)


def test_every_example_that_samples_with_sigmas_has_the_curve():
    """The two that do not: ComfyUI's own image recipe on a plain KSampler, and the one-step SeedVR2 pass. The speech example has no sigmas."""
    without = [os.path.basename(f) for f in FILES if "NKDSigmasCurve" not in {n["type"] for n in _load(f)["nodes"]}]
    assert without == ["h3_image_edit_official_template.json", "h3_image_final_refine_seedvr2.json", "fish_audio_drama3_voice_and_dialogue.json"]


def test_music_example_samples_as_the_official_template_through_the_curve():
    wf = _load(AUDIO_FILES[0])
    by = {n["type"]: n for n in wf["nodes"]}
    assert by["KSamplerSelect"]["widgets_values"] == ["ab3"] and by["SamplerCustom"]["widgets_values"][3] == 1
    curve = by["NKDSigmasCurve"]
    assert curve["widgets_values"][1:3] == [15, 1] and len(json.loads(curve["widgets_values"][0])["points"]) == 2      # the straight line: this model's simple schedule
    assert by["CheckpointLoaderSimple"]["widgets_values"] == ["ace_music_v1_flash_int8_convrot.safetensors"]


def test_speech_example_names_its_pack_and_keeps_top_k_open():
    wf = _load(AUDIO_FILES[1])
    by = {n["type"]: n for n in wf["nodes"]}
    values = by["Drama3Generate"]["widgets_values"]
    assert values[5] == 0 and values[-1] == "one take per line"          # top_k 0: a cap makes takes fall silent at pauses
    assert any(i["name"] == "voices.voice0" and i.get("link") is not None for i in by["Drama3Generate"]["inputs"])
    notes = " ".join(n["widgets_values"][0] for n in wf["nodes"] if n["type"] == "MarkdownNote")
    assert "PedroMarinhoDev/ComfyUI-Drama3" in notes and "models/diffusion_models" in notes


def _fed_by(wf, node, name):
    """The type of the node behind an input, through the zone's Set and Get pair when there is one."""
    nodes = {n["id"]: n for n in wf["nodes"]}
    link = next(i["link"] for i in node["inputs"] if i["name"] == name)
    origin = nodes[next(l[1] for l in wf["links"] if l[0] == link)]
    if origin["type"] == "GetNode":
        setter = next(n for n in wf["nodes"] if n["type"] == "SetNode" and n["widgets_values"][0] == origin["widgets_values"][0])
        origin = nodes[next(l[1] for l in wf["links"] if l[0] == setter["inputs"][0]["link"])]
    return origin["type"]


def test_speech_example_is_directed_by_the_script_node():
    """Drama 3 is the model that acts: the example carries a delivery on every line, a pause, a breath and a whisper, written by the node."""
    from bs_minimax_tools import audio_prompts as A
    from bs_minimax_tools import nodes_audio as N
    wf = _load(AUDIO_FILES[1])
    by = {n["type"]: n for n in wf["nodes"]}
    assert _fed_by(wf, by["Drama3Generate"], "text") == "BSAudioDrama3Script"
    names = [i["name"] for i in by["BSAudioDrama3Script"]["inputs"]]
    choice = {name.split(".")[-1]: value for name, value in zip(names, by["BSAudioDrama3Script"]["widgets_values"])}
    script, check = A.d3_script(N.lines_of(choice), choice["language"])
    lines = script.split("\n")
    assert len(lines) == 4 and all(line.startswith("<|speaker:0|> [") and line.endswith("[language: es]") for line in lines)
    assert "[pause]" in script and "[breathes in]" in script and "<whisper>" in script and "</whisper>" in script
    assert "\n" not in check                                           # nothing the model would misread


def test_music_example_is_written_by_the_song_node():
    from bs_minimax_tools import audio_prompts as A
    from bs_minimax_tools import nodes_audio as N
    wf = _load(AUDIO_FILES[0])
    by = {n["type"]: n for n in wf["nodes"]}
    for node in (by["AceMusicFlashGenerateABC"], by["TextEncodeAceMusicFlash"]):
        assert [_fed_by(wf, node, name) for name in ("caption", "lyrics", "duration")] == ["BSAudioAceMusicSong"] * 3
    assert _fed_by(wf, by["AceMusicFlashGenerateABC"], "plan_mode.plan") == "BSAudioAceMusicSong"
    assert _fed_by(wf, by["TextEncodeAceMusicFlash"], "plan_mode.plan") == "AceMusicFlashGenerateABC"
    song = by["BSAudioAceMusicSong"]
    values = dict(zip([i["name"] for i in song["inputs"]], song["widgets_values"]))
    sections = N.sections_of({name.split(".")[-1]: value for name, value in values.items() if name.startswith("sections")})
    caption, lyrics, plan, duration, check = A.ace_song(values["style"], values["voice"], values["own_voice"], values["instruments"], values["mood"],
                                                        values["production"], values["seconds"], values["bpm"], values["key"], values["metre"],
                                                        values["language"], sections)
    assert plan == "bpm: 84\nkeyscale: D minor\nlanguage: es\ntimesignature: 4" and duration == 60.0
    assert lyrics.startswith("[Intro - ") and "[Chorus - " in lyrics and "(" not in lyrics and "\n" not in check


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_no_subgraphs(path):
    wf = _load(path)
    assert not (wf.get("definitions") or {}).get("subgraphs")
    assert not [n["type"] for n in wf["nodes"] if re.fullmatch(r"[0-9a-f]{8}-[0-9a-f-]{27}", n["type"])]


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_zones_have_a_name_in_capitals_and_the_house_colour(path):
    wf = _load(path)
    titles = [g["title"] for g in wf["groups"]]
    assert len(titles) >= 4 and len(set(titles)) == len(titles)
    for g in wf["groups"]:
        assert g["title"] == g["title"].upper() and len(g["title"]) >= 4, g["title"]
        assert g["color"] == (OFF if g["title"].endswith("- MUTED") else HOUSE), g["title"]
    for a in wf["groups"]:                              # zones sit side by side, never one over another
        for b in wf["groups"]:
            if a is b:
                continue
            ax, ay, aw, ah = a["bounding"]
            bx, by, bw, bh = b["bounding"]
            assert min(ax + aw, bx + bw) - max(ax, bx) <= 0 or min(ay + ah, by + bh) - max(ay, by) <= 0, (a["title"], b["title"])


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_every_node_is_in_one_zone_and_nothing_is_wired_across_zones(path):
    wf = _load(path)
    zone = _zone_of(wf)
    for link in wf["links"]:
        _, origin, _, target, _, _ = link
        assert zone[origin] == zone[target], (zone[origin], zone[target], link)
    for g in wf["groups"]:
        if g["title"].endswith("- MUTED"):              # a zone that waits is muted as a whole, apart from what it reads and its note
            modes = {n.get("mode", 0) for n in wf["nodes"] if zone[n["id"]] == g["title"] and n["type"] not in ("GetNode", "MarkdownNote")}
            assert modes == {2}, g["title"]


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_set_and_get_nodes_pair_up_by_name_and_type(path):
    wf = _load(path)
    zone = _zone_of(wf)
    sets = [n for n in wf["nodes"] if n["type"] == "SetNode"]
    gets = [n for n in wf["nodes"] if n["type"] == "GetNode"]
    assert sets and gets
    made = {}
    for s in sets:
        name = s["widgets_values"][0]
        assert name not in made, name
        assert name == name.upper() and re.fullmatch(r"[A-Z0-9_]+", name), name
        assert s["title"] == "Set_" + name and s["properties"]["previousName"] == name
        assert s["inputs"][0]["link"] is not None and s["inputs"][0]["type"] == s["outputs"][0]["type"] != "*"
        made[name] = s
    read = set()
    for q in gets:
        name = q["widgets_values"][0]
        assert name in made, name
        assert q["title"] == "Get_" + name and not q["inputs"]
        assert q["outputs"][0]["type"] == made[name]["inputs"][0]["type"]
        assert q["outputs"][0]["links"], name           # a Get that nothing reads is clutter
        assert zone[q["id"]] != zone[made[name]["id"]], name    # inside a zone the wire is direct
        assert (q.get("color"), q.get("bgcolor")) == (made[name].get("color"), made[name].get("bgcolor"))
        read.add(name)
    assert read == set(made), sorted(set(made) - read)  # and a Set that nothing reads, too
    by_zone = {}
    for q in gets:
        key = (zone[q["id"]], q["widgets_values"][0])
        assert key not in by_zone, key                  # one Get of each name in a zone
        by_zone[key] = q


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_nodes_do_not_overlap(path):
    """No node sits on top of another. NKD Sigmas Curve is counted with its curve editor: a frontend without its pack
    measures it 146 high, while the editor takes about 390, and the nodes under it end up hidden."""
    wf = _load(path)
    for n in wf["nodes"]:
        if n["type"] == "NKDSigmasCurve":
            assert n["size"][1] >= 420, ("NKD Sigmas Curve needs room for its curve editor", n.get("title"), n["size"])
    boxes = [(n["pos"][0], n["pos"][1] - HEAD, n["size"][0], n["size"][1] + HEAD, n.get("title") or n["type"]) for n in wf["nodes"]]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]) <= 2 or min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]) <= 2, (a[4], b[4])


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_notes_sit_in_the_zone_they_explain(path):
    wf = _load(path)
    zone = _zone_of(wf)
    notes = [n for n in wf["nodes"] if n["type"] == "MarkdownNote"]
    assert notes
    for n in notes:
        assert n["widgets_values"][0].startswith("## "), n.get("title")
        assert zone[n["id"]]


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_every_example_opens_with_a_read_me_zone(path):
    """The first thing on the canvas says what the workflow is for and how to use it."""
    wf = _load(path)
    zone = _zone_of(wf)
    assert "READ ME" in [g["title"] for g in wf["groups"]]
    notes = [n for n in wf["nodes"] if n["type"] == "MarkdownNote" and zone[n["id"]] == "READ ME"]
    assert notes and all(len(n["widgets_values"][0]) > 200 for n in notes)


def test_head_replace_example_keeps_the_recipe_it_was_built_from():
    """Ref2VA with the Pika Flex and Character Swap LoRAs at 1.0, the clip as reference and as guide until 0.25, lcm on a 6-step curve."""
    wf = _load(os.path.join(WORKFLOWS, "h3_video_head_replace_swap_lora.json"))
    nodes = {n["id"]: n for n in wf["nodes"]}

    def one(kind):
        found = [n for n in wf["nodes"] if n["type"] == kind and n.get("mode", 0) == 0]
        assert len(found) == 1, kind
        return found[0]

    def source(node, name):
        """The node behind an input, through a Get and its Set when the wire crosses zones."""
        link = next(i["link"] for i in node["inputs"] if i["name"] == name)
        origin = nodes[next(l[1] for l in wf["links"] if l[0] == link)]
        if origin["type"] == "GetNode":
            setter = next(n for n in wf["nodes"] if n["type"] == "SetNode" and n["widgets_values"][0] == origin["widgets_values"][0])
            origin = nodes[next(l[1] for l in wf["links"] if l[0] == setter["inputs"][0]["link"])]
        return origin

    loras = [n for n in wf["nodes"] if n["type"] == "LoraLoaderModelOnly"]
    swap = next(n for n in loras if "character_swap" in n["widgets_values"][0])
    pika = source(swap, "model")
    assert pika["widgets_values"] == ["pika_h3_flex_ref2va_v1_bf16.safetensors", 1] and swap["widgets_values"][1] == 1
    assert source(pika, "model")["type"] == "ModelAttentionBackend"
    assert source(one("BasicGuider"), "model") is swap
    cond, guides = one("MiniMaxH3ReferenceToVideo"), one("NKDMiniMaxGuides")
    prompt = cond["widgets_values"][0]                                  # typed on the node that encodes it: no text node in front
    assert prompt.startswith("body_swap: subject_definitions:") and "summary:" in prompt and "detailed_description:" in prompt
    clip = source(cond, "ref_videos.ref_video_0")
    assert clip["type"] == "GetVideoComponents" and source(cond, "ref_video_audios.ref_video_audio_0") is clip
    assert source(guides, "guides.guide_1") is clip                     # the same clip, as reference and as guide
    assert source(cond, "ref_images.ref_image_0")["type"] == "LoadImage" and cond["widgets_values"][-1] == "max"
    values = guides["widgets_values"]
    assert values[0] is True and values[1] == 0 and values[13] == 0.25 and guides["properties"]["nkdSchema"] == 1
    assert one("KSamplerSelect")["widgets_values"] == ["lcm"]
    curve = one("NKDSigmasCurve")
    assert curve["widgets_values"][1:3] == [6, 1] and json.loads(curve["widgets_values"][0])["tension"] == 2.7
    assert source(curve, "reference_sigmas")["type"] == "ManualSigmas"
    assert one("ComfyMathExpression")["widgets_values"][0].count("% 17") == 2
    notes = " ".join(n["widgets_values"][0] for n in wf["nodes"] if n["type"] == "MarkdownNote")
    assert "BFS Character Swap License" in notes and "Alissonerdx/Minimax-H3-ComfyUI" in notes


def test_final_refine_runs_seedvr2_at_the_pictures_own_size():
    """SeedVR2 only adds detail: the still goes in and comes out at its own size, with nothing that enlarges it; the model sees a blurred copy
    and the colour comes from the unblurred one."""
    wf = _load(os.path.join(WORKFLOWS, "h3_image_final_refine_seedvr2.json"))
    zone = _zone_of(wf)
    by_type = {}
    for node in wf["nodes"]:
        by_type.setdefault(node["type"], []).append(node)
    assert not [t for t in by_type if "Upscale" in t or "Scale" in t or "Resize" in t]          # no enlargement of any kind, by model or by filter
    (picture,) = by_type["LoadImage"]
    assert zone[picture["id"]] == "PICTURE INPUT"
    assert {n["type"] for n in wf["nodes"] if zone[n["id"]] == "PICTURE INPUT"} <= {"LoadImage", "SetNode", "MarkdownNote"}
    (refine,) = by_type["BSSeedVR2Refine"]
    assert refine.get("mode", 0) == 0 and refine["widgets_values"][:4] == [1.5, 1, 1, "wavelet"]
    core = [g["title"] for g in wf["groups"] if g["title"].startswith("OPTIONAL") and g["title"].endswith("- MUTED")]
    assert len(core) == 1
    in_core = {n["type"] for n in wf["nodes"] if zone[n["id"]] == core[0]}
    assert {"ImageBlur", "SeedVR2Preprocess", "VAEEncodeTiled", "SeedVR2Conditioning", "KSampler", "VAEDecodeTiled", "SeedVR2PostProcessing", "SaveImage"} <= in_core
    (sampler,) = by_type["KSampler"]
    assert sampler["widgets_values"][2:] == [1, 1, "euler", "simple", 1]          # one step, CFG 1, euler, simple, denoise 1
    (post,) = by_type["SeedVR2PostProcessing"]
    assert post["widgets_values"] == ["wavelet"]



def test_references_go_through_one_multireference_node():
    """One node takes every reference of a workflow: no chains of single reference nodes, no separate label map behind them."""
    users = 0
    for path in H3_FILES:
        types = [n["type"] for n in _load(path)["nodes"]]
        assert "BSH3Reference" not in types and "BSH3ImageReference" not in types, os.path.basename(path)
        multi = [t for t in types if t in ("BSH3MultiReference", "BSH3ImageMultiReference")]
        assert len(multi) <= 1, os.path.basename(path)
        users += len(multi)
        for node in _load(path)["nodes"]:
            if node["type"] in ("BSH3MultiReference", "BSH3ImageMultiReference"):
                linked = [i["name"] for i in node["inputs"] if i.get("link") is not None]
                assert linked and linked[0] == "pictures.picture_1", (os.path.basename(path), linked)
    assert users == 11


OLDER_PROMPT_NODES = ("BSH3BasePrompt", "BSH3ReferencePrompt", "BSH3Shot", "BSH3DialogueLine", "BSH3TaskPrompt", "BSH3ImageTaskPrompt")


def test_no_example_uses_the_older_prompt_nodes():
    """The examples teach the short way: H3 Prompt, the task nodes with their own fields, or the text typed on the node that uses it."""
    for path in H3_FILES:
        types = [n["type"] for n in _load(path)["nodes"]]
        assert not [t for t in types if t in OLDER_PROMPT_NODES], os.path.basename(path)


def test_a_prompt_is_never_held_in_a_text_node_of_its_own_for_one_reader():
    """A plain text node only earns its place when several stages read the same prompt (the master pipeline)."""
    holders = {os.path.basename(p): [n["type"] for n in _load(p)["nodes"]].count("PrimitiveStringMultiline") for p in H3_FILES}
    assert {k: v for k, v in holders.items() if v} == {"h3_video_master_pipeline.json": 1}


def test_task_nodes_keep_their_task_and_its_fields():
    """The task menu and the fields of the chosen task are saved with the workflow, by name."""
    seen = 0
    for path in H3_FILES:
        for node in _load(path)["nodes"]:
            if node["type"] in ("BSH3Task", "BSH3ImageTask"):
                seen += 1
                names = [i["name"] for i in node["inputs"]]
                assert "task" in names, os.path.basename(path)
                assert [n for n in names if n.startswith("task.")], (os.path.basename(path), names)
    assert seen >= 7


def test_long_take_example_wires_the_windows_from_its_encode_node():
    wf = _load(os.path.join(WORKFLOWS, "h3_video_long_take_context_windows.json"))
    by_type = {}
    for node in wf["nodes"]:
        by_type.setdefault(node["type"], []).append(node)
    encode, windows = by_type["BSH3LongTakeEncode"][0], by_type["MiniMaxH3ContextWindows"][0]
    width, height, length, window, overlap = encode["widgets_values"][:5]
    assert (window, overlap) == (209, 39)
    prompt = encode["widgets_values"][-1]
    assert prompt.count("\n") >= 9 and "<Subject 1>" in prompt and "\nsound:" in prompt
    # the window length and the overlap are typed once, on the encode node, and reach the core node by wire
    linked = {i["name"] for i in windows["inputs"] if i.get("link") is not None}
    assert {"model", "context_length", "context_overlap"} <= linked
    values = windows["widgets_values"]
    assert values[2:] == ["pyramid", True, True, 4, 39]                 # fuse, freenoise, split_conds_to_windows, sequential_steps, carry_frames
    sizes = {n["title"]: n["widgets_values"][0] for n in by_type["PrimitiveInt"]}
    assert sorted(sizes.values()) == [719, 1152, 2048]

    # what it would send: four windows of 209 frames, each with its own six-section prompt
    from bs_minimax_tools import h3_grammar as G, h3_windows as W
    specs = [G.RefSpec("image", role="appearance", subject=1, subject_desc="a pilot"), G.RefSpec("image", role="object", subject=2, subject_desc="a jet"),
             G.RefSpec("image", role="object", subject=3, subject_desc="another jet"), G.RefSpec("image", role="environment")]
    plan = W.plan(719, window, overlap)
    prompts, check, ok = W.window_prompts(prompt, plan, specs=specs)
    assert ok and plan.exact and len(set(prompts)) == 4
    told = [p.split("detailed_description:")[1].split("overall_soundscape:")[0] for p in prompts]      # the sound line is the same in every window
    assert "Inside the cockpit" in told[0] and "Inside the cockpit" not in told[3] and "engine nozzles" in told[3] and "engine nozzles" not in told[0]
    assert all(len(p) < G.MAX_PROMPT_CHARS for p in prompts)

