from harness_rua.settings import setting


def test_current_overrides_legacy(monkeypatch):
    monkeypatch.delenv("HARNESS_RUA_SKILLS", raising=False)
    monkeypatch.setenv("RUA_SKILLS", "0")
    assert setting("SKILLS") == "0"
    monkeypatch.setenv("HARNESS_RUA_SKILLS", "1")
    assert setting("SKILLS") == "1"
