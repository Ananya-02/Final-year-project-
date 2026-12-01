import subprocess

import pytest

from is_mlph_v3 import frozen


def run(root, *args):
    subprocess.run([frozen.find_git(), "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    for name in ("docs_v3", "configs_v3", "is_mlph_v3", "scripts_v3", "is_mlph"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.py").write_text("x = 1\n")
    run(tmp_path, "init", "-q")
    run(tmp_path, "add", ".")
    run(tmp_path, "commit", "-q", "-m", "code")
    return tmp_path


def freeze(repo, commit=True):
    (repo / "docs_v3" / "FROZEN.md").write_text("design\n")
    (repo / "configs_v3" / "frozen.json").write_text('{"models": {}}')
    if commit:
        run(repo, "add", ".")
        run(repo, "commit", "-q", "-m", "freeze")


def test_training_and_validation_are_always_allowed(repo):
    frozen.guard(["train", "val"], repo)


def test_test_images_need_the_files(repo):
    with pytest.raises(SystemExit):
        frozen.guard(["val", "new_test"], repo)


def test_files_that_are_not_committed_are_not_enough(repo):
    freeze(repo, commit=False)
    with pytest.raises(SystemExit):
        frozen.guard(["external_test"], repo)


def test_a_committed_design_is_accepted(repo):
    freeze(repo)
    assert frozen.require_frozen(repo) == {"models": {}}
    frozen.guard(["new_test"], repo)


@pytest.mark.parametrize("name", ["configs_v3/frozen.json", "docs_v3/FROZEN.md", "is_mlph_v3/a.py",
                                  "scripts_v3/a.py", "is_mlph/a.py"])
def test_any_later_change_is_refused(repo, name):
    freeze(repo)
    (repo / name).write_text("{}\n# changed")
    with pytest.raises(SystemExit):
        frozen.guard(["new_test"], repo)


def test_a_new_code_file_or_a_staged_change_is_refused(repo):
    freeze(repo)
    (repo / "is_mlph_v3" / "new.py").write_text("x = 2\n")
    with pytest.raises(SystemExit):
        frozen.require_frozen(repo)
    run(repo, "add", ".")
    with pytest.raises(SystemExit):
        frozen.require_frozen(repo)


def test_a_folder_without_git_is_refused(tmp_path):
    for name in frozen.NEEDED:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("{}")
    with pytest.raises(SystemExit):
        frozen.require_frozen(tmp_path)
