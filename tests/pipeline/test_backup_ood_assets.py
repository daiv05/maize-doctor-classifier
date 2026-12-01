import zipfile

import pytest

from scripts.pipeline.backup_ood_assets import pack, restore, write_manifest


def _tree(root):
    (root / "data" / "gate_negatives" / "suelo").mkdir(parents=True)
    (root / "data" / "gate_negatives" / "suelo" / "a.jpg").write_bytes(b"a")
    (root / "outputs" / "run").mkdir(parents=True)
    (root / "outputs" / "run" / "best.pth").write_bytes(b"pesos")
    return {"negativos": ["data/gate_negatives"], "modelos": ["outputs/run/best.pth"]}


def test_restore_recreates_every_packed_file_and_verifies_it(tmp_path):
    source, destination, backup = tmp_path / "src", tmp_path / "dst", tmp_path / "zip"
    groups = _tree(source)
    manifest = write_manifest(source, groups, tmp_path / "manifest.csv")

    pack(source, groups, backup)
    problems = restore(backup, destination, manifest)

    assert problems == []
    assert (destination / "outputs" / "run" / "best.pth").read_bytes() == b"pesos"


def test_restore_reports_files_that_do_not_match_the_manifest(tmp_path):
    source, destination, backup = tmp_path / "src", tmp_path / "dst", tmp_path / "zip"
    groups = _tree(source)
    manifest = write_manifest(source, groups, tmp_path / "manifest.csv")
    (source / "outputs" / "run" / "best.pth").write_bytes(b"otros")

    pack(source, groups, backup)

    assert restore(backup, destination, manifest) == ["outputs/run/best.pth"]


def test_restore_refuses_entries_that_leave_the_destination(tmp_path):
    backup = tmp_path / "zip"
    backup.mkdir()
    with zipfile.ZipFile(backup / "malo.zip", "w") as archive:
        archive.writestr("../fuera.txt", "x")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("path,sha256\n", encoding="utf-8")

    with pytest.raises(ValueError, match="fuera del destino"):
        restore(backup, tmp_path / "dst", manifest)

    assert not (tmp_path / "fuera.txt").exists()


def test_pack_fails_when_a_listed_path_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        pack(tmp_path, {"modelos": ["no/existe.pth"]}, tmp_path / "zip")
