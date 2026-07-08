"""Tests for scripts/generate_codex_metadata.py."""

from __future__ import annotations

import json

import pytest

import generate_codex_metadata as gcm


# --- parse_frontmatter ---


def _write(tmp_path, text):
    p = tmp_path / "SKILL.md"
    p.write_text(text)
    return p


def test_parse_frontmatter_no_frontmatter(tmp_path):
    assert gcm.parse_frontmatter(_write(tmp_path, "just body, no fence\n")) == {}


def test_parse_frontmatter_unterminated(tmp_path):
    assert gcm.parse_frontmatter(_write(tmp_path, "---\nname: foo\n")) == {}


def test_parse_frontmatter_simple_scalars(tmp_path):
    text = "---\nname: my-skill\ndisplay_name: My Skill\n---\nbody\n"
    assert gcm.parse_frontmatter(_write(tmp_path, text)) == {
        "name": "my-skill",
        "display_name": "My Skill",
    }


def test_parse_frontmatter_strips_quotes(tmp_path):
    text = "---\nname: \"quoted\"\nother: 'single'\n---\n"
    meta = gcm.parse_frontmatter(_write(tmp_path, text))
    assert meta["name"] == "quoted"
    assert meta["other"] == "single"


def test_parse_frontmatter_booleans(tmp_path):
    text = "---\nallow_implicit_invocation: true\ndisabled: False\n---\n"
    meta = gcm.parse_frontmatter(_write(tmp_path, text))
    assert meta["allow_implicit_invocation"] is True
    assert meta["disabled"] is False


def test_parse_frontmatter_skips_blank_and_keyless_lines(tmp_path):
    text = "---\nname: foo\n\nnot a key value line\ndisplay_name: Foo\n---\n"
    meta = gcm.parse_frontmatter(_write(tmp_path, text))
    assert meta == {"name": "foo", "display_name": "Foo"}


def test_parse_frontmatter_block_scalar(tmp_path):
    text = (
        "---\n"
        "name: foo\n"
        "description: |\n"
        "  line one\n"
        "  line two\n"
        "display_name: Foo\n"
        "---\n"
    )
    meta = gcm.parse_frontmatter(_write(tmp_path, text))
    assert meta["description"] == "line one\nline two"
    assert meta["display_name"] == "Foo"


# --- title_from_name ---


@pytest.mark.parametrize(
    "name,expected",
    [
        ("asset-gen", "Asset Gen"),
        ("my_cool_skill", "My Cool Skill"),
        ("single", "Single"),
        ("mixed-sep_name", "Mixed Sep Name"),
        ("--leading", "Leading"),
        ("", ""),
    ],
)
def test_title_from_name(name, expected):
    assert gcm.title_from_name(name) == expected


# --- write_openai_yaml ---


def _mk_skill(tmp_path, frontmatter):
    skill = tmp_path / "myskill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(frontmatter)
    return skill


def _read_yaml(skill):
    return (skill / "agents" / "openai.yaml").read_text()


def test_write_openai_yaml_no_skill_md(tmp_path):
    skill = tmp_path / "empty"
    skill.mkdir()
    gcm.write_openai_yaml(skill)
    assert not (skill / "agents").exists()


def test_write_openai_yaml_basic(tmp_path):
    skill = _mk_skill(
        tmp_path,
        "---\nname: cool-skill\ndescription: Does cool things\n---\n",
    )
    gcm.write_openai_yaml(skill)
    out = _read_yaml(skill)
    assert 'display_name: "Cool Skill"' in out
    assert 'short_description: "Does cool things"' in out
    assert 'default_prompt: "Use $cool-skill when this skill is relevant."' in out
    assert "policy:" not in out


def test_write_openai_yaml_falls_back_to_dir_name(tmp_path):
    skill = _mk_skill(tmp_path, "---\ndescription: x\n---\n")
    gcm.write_openai_yaml(skill)
    out = _read_yaml(skill)
    # name defaults to the directory name "myskill"
    assert 'default_prompt: "Use $myskill when this skill is relevant."' in out


def test_write_openai_yaml_truncates_long_description(tmp_path):
    long_desc = "word " * 60  # >120 chars once collapsed
    skill = _mk_skill(tmp_path, f"---\nname: s\ndescription: {long_desc}\n---\n")
    gcm.write_openai_yaml(skill)
    out = _read_yaml(skill)
    short = json.loads(out.splitlines()[2].split("short_description:", 1)[1].strip())
    assert short.endswith("...")
    assert len(short) == 120


def test_write_openai_yaml_collapses_description_whitespace(tmp_path):
    skill = _mk_skill(tmp_path, "---\nname: s\ndescription:  a   b\tc \n---\n")
    gcm.write_openai_yaml(skill)
    out = _read_yaml(skill)
    assert 'short_description: "a b c"' in out


def test_write_openai_yaml_implicit_invocation_true(tmp_path):
    skill = _mk_skill(
        tmp_path,
        "---\nname: s\ndescription: d\nallow_implicit_invocation: true\n---\n",
    )
    gcm.write_openai_yaml(skill)
    out = _read_yaml(skill)
    assert "policy:" in out
    assert "allow_implicit_invocation: true" in out


def test_write_openai_yaml_implicit_invocation_false(tmp_path):
    skill = _mk_skill(
        tmp_path,
        "---\nname: s\ndescription: d\nallow_implicit_invocation: false\n---\n",
    )
    gcm.write_openai_yaml(skill)
    out = _read_yaml(skill)
    assert "allow_implicit_invocation: false" in out


def test_write_openai_yaml_is_valid_content(tmp_path):
    skill = _mk_skill(tmp_path, "---\nname: s\ndescription: d\n---\n")
    gcm.write_openai_yaml(skill)
    out = _read_yaml(skill)
    assert out.startswith("interface:\n")
    assert out.endswith("\n")


# --- main ---


def test_main_wrong_args_returns_2(capsys):
    assert gcm.main(["prog"]) == 2
    assert "usage:" in capsys.readouterr().err


def test_main_processes_skill_dirs_sorted(tmp_path):
    for name in ("beta", "alpha"):
        d = tmp_path / name
        d.mkdir()
        (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: d\n---\n")
    # a non-directory entry should be ignored
    (tmp_path / "loose.txt").write_text("ignore me")

    assert gcm.main(["prog", str(tmp_path)]) == 0
    assert (tmp_path / "alpha" / "agents" / "openai.yaml").exists()
    assert (tmp_path / "beta" / "agents" / "openai.yaml").exists()
