"""Windows host guidance in the system prompt must match what the launched Git Bash does.

On Windows the OS always sets ``TEMP``/``TMP``, so the scratch boot hook never points
``TMPDIR`` at the scratch dir, and ``$TMPDIR`` may be an MSYS path (``/tmp``) that native
Python does not treat as absolute. ``cmd.exe`` skips the current directory for bare command
names when ``NoDefaultCurrentDirectoryInExePath`` is set. POSIX output is unchanged.
"""

import pytest

import agent.prompt_builder as _pb


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    path = tmp_path / "cache" / "scratch"
    path.mkdir(parents=True)
    monkeypatch.setattr(_pb, "get_scratch_dir", lambda *a, **k: path)
    return path


@pytest.mark.platforms("windows")
def test_windows_prompt_does_not_claim_tmpdir_is_scratch(scratch):
    host, hint = _pb._local_host_hints()

    assert f"Scratch directory: {scratch} (write temporary files" in host
    assert "TMPDIR points here" not in host
    assert "which Hermes points at its own scratch dir" not in hint
    assert "use the absolute 'Scratch directory' printed above" in hint
    assert 'cygpath -m "$TMPDIR"' in hint
    assert "NoDefaultCurrentDirectoryInExePath" in hint
    assert ".\\name.cmd" in hint


@pytest.mark.platforms("posix")  # Linux (incl. real WSL) or macOS; WSL keeps the POSIX line
def test_posix_scratch_line_is_unchanged(scratch):
    (host,) = _pb._local_host_hints()

    assert f"Scratch directory: {scratch} (TMPDIR points here; write temporary files" in host
