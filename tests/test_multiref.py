# SPDX-License-Identifier: GPL-3.0-only
"""H3 MultiReference and H3 Image MultiReference: every reference on one node, with one optional text."""
import pytest
import torch

from bs_minimax_tools import h3_grammar as G
from bs_minimax_tools import h3i_grammar as IG
from bs_minimax_tools import multiref as M
from bs_minimax_tools import nodes as all_nodes
from bs_minimax_tools import nodes_image, nodes_refs


def img(count=1):
    return torch.zeros((count, 64, 64, 3))


def aud():
    return {"waveform": torch.zeros((1, 1, 8000)), "sample_rate": 8000}


# ----------------------------------------------------------------------------- H3 video
def test_connecting_pictures_is_enough():
    entries, sockets, notes = M.video_entries({"picture_1": img(), "picture_2": img()})
    specs = nodes_refs.specs_of(entries)
    assert [s.kind for s in specs] == ["image", "image"] and [s.role for s in specs] == ["appearance", "appearance"]
    assert sockets == ["picture_1", "picture_2"] and notes == []
    text = M.video_label_map(entries, sockets, notes)
    assert "picture_1" in text and "<Picture 1>" in text and "<Picture 2>" in text


def test_nine_pictures_three_videos_three_audios_on_one_node():
    pictures = {name: img() for name in M.PICTURES}
    videos = {name: img(24) for name in M.VIDEOS}
    audios = {name: aud() for name in M.AUDIOS}
    entries, sockets, _ = M.video_entries(pictures, videos, None, audios)
    assert G.label_counts(nodes_refs.specs_of(entries)) == (9, 3, 3)
    images, vids, vid_audios, auds = nodes_refs.wire_references(entries)
    assert list(images) == ["ref_image_%d" % i for i in range(9)] and len(vids) == 3 and not vid_audios and len(auds) == 3
    assert len(M.PICTURES) == G.MAX_IMAGES and len(M.VIDEOS) == G.MAX_VIDEOS and len(M.AUDIOS) == G.MAX_AUDIOS


def test_sockets_are_numbered_like_the_labels():
    entries, sockets, _ = M.video_entries({"picture_2": img(), "picture_1": img()}, {"video_1": img(24)}, {"video_1_sound": aud()}, {"audio_1": aud()})
    lines = M.video_label_map(entries, sockets).splitlines()
    assert lines[0].split()[:3] == ["picture_1", "<Picture", "1>"] and lines[1].split()[0] == "picture_2"
    assert lines[2].split()[0] == "video_1" and "<Video 1>" in lines[2]
    assert lines[3].split()[0] == "video_1_sound" and "<Audio 1>" in lines[3]      # a video's own sound takes the first <Audio>
    assert lines[4].split()[0] == "audio_1" and "<Audio 2>" in lines[4]


def test_a_described_picture_becomes_a_subject_and_the_voice_finds_it():
    text = "picture 1: a woman in her forties, with short silver hair\nPicture_2 = environment\naudio 1: voice of Subject 1"
    entries, sockets, notes = M.video_entries({"picture_1": img(), "picture_2": img()}, None, None, {"audio_1": aud()}, text)
    specs = nodes_refs.specs_of(entries)
    assert (specs[0].role, specs[0].subject, specs[0].subject_desc) == ("appearance", 1, "a woman in her forties, with short silver hair")
    assert (specs[1].role, specs[1].subject) == ("environment", 0)
    assert (specs[2].role, specs[2].subject) == ("voice timbre", 1)
    definitions = G.subject_definitions(specs)
    assert "<Subject 1> is a woman in her forties, with short silver hair depicted in <Picture 1>." in definitions
    assert "<Audio 1> is the voice-timbre reference for <Subject 1> (S1)." in definitions and not notes


def test_described_pictures_count_subjects_in_socket_order():
    text = "picture 1: the sailor\npicture 2: Subject 5, the dog\npicture 3: object, the brass lamp\nvideo 1: motion of Subject 1"
    entries, _, _ = M.video_entries({"picture_1": img(), "picture_2": img(), "picture_3": img()}, {"video_1": img(24)}, None, None, text)
    specs = nodes_refs.specs_of(entries)
    assert [s.subject for s in specs] == [1, 5, 2, 1] and specs[2].role == "object" and specs[3].role == "motion"


def test_roles_retention_and_short_words():
    text = ("picture 1: first frame\npicture 2: style, weak reference\nvideo 1: source\nvideo 2: acting, Subject 2\n"
            "audio 1: exact speech\naudio 2: music\naudio 3: sfx")
    entries, _, _ = M.video_entries({"picture_1": img(), "picture_2": img()}, {"video_1": img(24), "video_2": img(24)}, None,
                                    {"audio_1": aud(), "audio_2": aud(), "audio_3": aud()}, text)
    specs = nodes_refs.specs_of(entries)
    assert [s.role for s in specs] == ["first frame", "style", "source video", "performance", "exact speech", "music", "sound effects"]
    assert specs[1].retention == "weak_reference" and specs[3].subject == 2


def test_a_batch_of_pictures_takes_one_label_each():
    entries, sockets, _ = M.video_entries({"picture_1": img(3)}, None, None, None, "picture 1: the sailor")
    assert sockets == ["picture_1 [1/3]", "picture_1 [2/3]", "picture_1 [3/3]"]
    assert [s.subject for s in nodes_refs.specs_of(entries)] == [1, 1, 1]


def test_video_sound_follows_the_soundtrack_setting():
    kept, _, _ = M.video_entries(None, {"video_1": img(24)}, {"video_1_sound": aud()}, None, "", "reference only")
    spec = nodes_refs.specs_of(kept)[0]
    assert spec.has_audio and spec.audio_retention == "reference"
    dropped, _, _ = M.video_entries(None, {"video_1": img(24)}, {"video_1_sound": aud()}, None, "", "do not send")
    assert not nodes_refs.specs_of(dropped)[0].has_audio and dropped[0]["audio"] is None


def test_video_mistakes_are_explained():
    with pytest.raises(ValueError, match="connect at least one"):
        M.video_entries()
    with pytest.raises(ValueError, match="video_1_sound is the soundtrack of video_1"):
        M.video_entries({"picture_1": img()}, None, {"video_1_sound": aud()})
    with pytest.raises(ValueError, match="line 2 of the description is not understood"):
        M.video_entries({"picture_1": img()}, None, None, None, "picture 1: the sailor\nthe second one is the harbour")
    with pytest.raises(ValueError, match="described twice"):
        M.video_entries({"picture_1": img()}, None, None, None, "picture 1: a\nimage 1: b")
    _, _, notes = M.video_entries({"picture_1": img()}, None, None, None, "picture 4: style\n# a comment\n")
    assert notes == ["note: picture 4 is described but nothing is connected to it."]


def test_the_result_feeds_the_encode_node_like_a_chain_does():
    chain = nodes_refs.make_entries("appearance", 1, "the sailor", "auto", "", "reuse 1:1 (fully_copy)", image=img())
    chain += nodes_refs.make_entries("voice timbre", 1, "", "auto", "", "reuse 1:1 (fully_copy)", audio=aud())
    multi, _, _ = M.video_entries({"picture_1": img()}, None, None, {"audio_1": aud()}, "picture 1: the sailor\naudio 1: voice of Subject 1")
    assert G.subject_definitions(nodes_refs.specs_of(multi)) == G.subject_definitions(nodes_refs.specs_of(chain))
    assert G.retention_analysis(nodes_refs.specs_of(multi)) == G.retention_analysis(nodes_refs.specs_of(chain))


# ----------------------------------------------------------------------------- H3-Image
def test_image_first_picture_is_the_one_being_edited():
    entries, sockets, notes = M.image_entries({"picture_1": img(), "picture_2": img()})
    refs = nodes_image.refs_of(entries)
    assert (refs[0].role, refs[0].subject_index) == ("edit base", 1) and not refs[1].subject and refs[1].picture == 2
    assert list(nodes_image.images_of(entries)) == ["image_1", "image_2"] and sockets == ["picture_1", "picture_2"] and not notes
    text = M.image_label_map(entries, sockets)
    assert "no Subject" in text and text.endswith("<Picture 1> is the picture being edited.")


def test_image_lines_match_the_chain_of_single_nodes():
    chain = nodes_image.make_entries("edit base", "the woman", "auto", "", "", "", "full", False, image=img())
    chain += nodes_image.make_entries("garment", "the camel wool coat", "auto", "", "", "", "full", False, image=img(), previous=chain)
    multi, _, _ = M.image_entries({"picture_1": img(), "picture_2": img()}, "picture 1: the woman\npicture 2: garment, the camel wool coat")
    assert [IG.definition(r) for r in nodes_image.refs_of(multi)] == [IG.definition(r) for r in nodes_image.refs_of(chain)]
    assert [IG.relationship(r) for r in nodes_image.refs_of(multi)] == [IG.relationship(r) for r in nodes_image.refs_of(chain)]


def test_image_extras_light_and_relations():
    text = "picture 1: base\npicture 2: clothes, light, the coat | keeps: cut and colour | changes: it is worn open\npicture 3: lighting, weak reference | to: the whole scene"
    entries, _, _ = M.image_entries({"picture_1": img(), "picture_2": img(), "picture_3": img()}, text)
    refs = nodes_image.refs_of(entries)
    assert [r.role for r in refs] == ["edit base", "garment", "lighting"] and [e["light"] for e in entries] == [False, True, False]
    assert (refs[1].keeps, refs[1].changes) == ("cut and colour", "it is worn open")
    assert (refs[2].relation, refs[2].applies_to) == ("weak reference", "the whole scene")


def test_image_second_line_adds_a_subject_from_the_same_picture():
    chain = nodes_image.make_entries("edit base", "the woman", "auto", "", "", "", "full", False, image=img())
    chain += nodes_image.make_entries("object", "the dog next to her", "auto", "", "", "", "full", True, previous=chain)
    multi, sockets, _ = M.image_entries({"picture_1": img(), "picture_2": img()}, "picture 1: the woman\npicture 1: object, the dog next to her\npicture 2: style")
    refs = nodes_image.refs_of(multi)
    assert [(r.picture, r.subject_index, r.role) for r in refs] == [(1, 1, "edit base"), (1, 2, "object"), (2, 3, "style")]
    assert [IG.definition(r) for r in refs[:2]] == [IG.definition(r) for r in nodes_image.refs_of(chain)]
    assert sockets == ["picture_1", "picture_1 (same)", "picture_2"] and list(nodes_image.images_of(multi)) == ["image_1", "image_2"]
    with pytest.raises(ValueError, match="already has a line"):
        M.image_entries({"picture_1": img()}, "picture 1: the woman\npicture 1: object")


def test_image_mistakes_are_explained():
    with pytest.raises(ValueError, match="connect at least one picture"):
        M.image_entries()
    with pytest.raises(ValueError, match="takes pictures only"):
        M.image_entries({"picture_1": img()}, "audio 1: voice")
    with pytest.raises(ValueError, match="after '\\|' write"):
        M.image_entries({"picture_1": img()}, "picture 1: the woman | whatever")
    assert len(M.IMAGE_PICTURES) == 16


# ----------------------------------------------------------------------------- the nodes themselves (only inside ComfyUI)
def test_the_two_nodes_exist_inside_comfyui_only():
    assert set(all_nodes.MULTI_NODES) in (set(), {"BSH3MultiReference", "BSH3ImageMultiReference"})
    for name in all_nodes.MULTI_NODES:
        assert all_nodes.NODE_DISPLAY_NAME_MAPPINGS[name].endswith("BS MultiReference")
