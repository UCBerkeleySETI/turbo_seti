"""plotSETI must not delete files of the user, unless asked with -e."""
import pytest

from turbo_seti.find_event import run_pipelines


@pytest.mark.parametrize('erase', [False, True])
def test_erase_old_files(tmp_path, monkeypatch, erase):
    (tmp_path / 'picture.png').write_text('x')
    (tmp_path / 'list_of_targets.txt').write_text('x')
    monkeypatch.setattr(run_pipelines, 'make_lists', lambda *args: 0)  # stop after the clean-up
    run_pipelines.main([str(tmp_path), '-o', str(tmp_path)] + (['-e'] if erase else []))
    assert (tmp_path / 'picture.png').exists() is not erase
    assert (tmp_path / 'list_of_targets.txt').exists()
