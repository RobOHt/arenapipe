from arenapipe.cli import main


def test_check_reports_costs_and_problems(make_rig, tmp_path, capsys):
    for f in make_rig(cameras=9, frames=60, gop=20).iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    (tmp_path / "4.mp4").write_bytes(b"")
    assert main(["check", str(tmp_path), "--width", "128", "--height", "72"]) == 0
    out = capsys.readouterr().out
    assert "9 cameras, 256x144 h264, 60 moments at 25 fps" in out
    assert "Keyframes about every 20 frames, at the same moments in every camera." in out
    assert "4: can't be opened" in out


def test_check_says_when_there_is_nothing_to_read(tmp_path, capsys):
    assert main(["check", str(tmp_path)]) == 1
    assert "no camera files" in capsys.readouterr().err
