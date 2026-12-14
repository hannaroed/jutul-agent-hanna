"""Guards that keep an agent from changing what eval runs depend on.

On 5 Dec 2026 an agent overwrote and then deleted one of Makker's built-in skills
with its file tools; every later run loaded one skill fewer, unnoticed for a day.
"""

from __future__ import annotations

import json

import pytest

from makker.agent import builder
from makker.agent.builder import READONLY_ROOTS_ENV, build_backend
from makker.eval.solver import EXPECTED_SKILLS_ENV, SkillsChanged, _check_skills
from makker.paths import PACKAGE_ROOT


def _shell(tmp_path):
    return build_backend(workspace=tmp_path).default


def test_file_tools_refuse_makker_own_files(tmp_path):
    shell = _shell(tmp_path)
    skill = next(PACKAGE_ROOT.rglob("SKILL.md"))
    before = skill.read_bytes()
    assert shell.write(str(skill), "overwritten").error
    assert shell.delete(str(skill)).error
    assert skill.read_bytes() == before


def test_file_tools_refuse_extra_roots(tmp_path, monkeypatch):
    protected = tmp_path / "repo"
    protected.mkdir()
    (protected / "answers.json").write_text("{}")
    monkeypatch.setenv(READONLY_ROOTS_ENV, str(protected))
    shell = _shell(tmp_path / "ws")
    assert shell.write(str(protected / "new.txt"), "x").error
    assert shell.delete(str(protected / "answers.json")).error
    assert (protected / "answers.json").exists()


def test_workspace_stays_writable(tmp_path):
    shell = _shell(tmp_path)
    assert not shell.write(str(tmp_path / "script.jl"), "println(1)").error


def test_readonly_roots_include_package_root():
    assert PACKAGE_ROOT.resolve() in builder._readonly_roots(None)


def test_skill_check(tmp_path, monkeypatch):
    expected = {"a": "1", "b": "2"}
    path = tmp_path / "expected.json"
    path.write_text(json.dumps(expected))
    monkeypatch.setenv(EXPECTED_SKILLS_ENV, str(path))
    _check_skills(expected)
    with pytest.raises(SkillsChanged, match="missing \\['b'\\]"):
        _check_skills({"a": "1"})
    with pytest.raises(SkillsChanged, match="changed \\['a'\\]"):
        _check_skills({"a": "9", "b": "2"})


def test_skill_check_off_without_env(monkeypatch):
    monkeypatch.delenv(EXPECTED_SKILLS_ENV, raising=False)
    _check_skills({})
