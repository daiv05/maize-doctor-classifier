import hashlib

from scripts.pipeline.download_gate_negatives import read_manifest, verify


def test_verify_reports_missing_and_altered_images(tmp_path):
    manifest_path = tmp_path / "manifest.csv"
    digest = hashlib.sha256(b"ok").hexdigest()
    manifest_path.write_text(
        f"category,file,sha256\nsuelo,a.jpg,{digest}\nsuelo,b.jpg,{digest}\nsuelo,c.jpg,{digest}\n",
        encoding="utf-8",
    )
    (tmp_path / "suelo").mkdir()
    (tmp_path / "suelo" / "a.jpg").write_bytes(b"ok")
    (tmp_path / "suelo" / "b.jpg").write_bytes(b"otro")

    problems = verify(tmp_path, read_manifest(manifest_path))

    assert problems == ["suelo/b.jpg", "suelo/c.jpg"]
