import pytest

from pcr import make_retimer, parse


def test_windows_of_the_methods():
    assert (make_retimer('fw11@3').w_close, make_retimer('fw11@3').w_open) == (11, 11)
    assert (make_retimer('pcr@3').w_close, make_retimer('pcr@3').w_open) == (7, 11)          # LIBERO bench values
    assert (make_retimer('pcr@2', windows=(4, 4)).w_close, make_retimer('fw11@2', windows=(4, 4)).w_close) == (4, 11)
    assert make_retimer('native', native_rows=10).U == 10 and make_retimer('uniform@3').U == 9


@pytest.mark.parametrize('bad', ['fw11', 'fw12@2', 'native@2', 'uniform@1', 'tve@3', 'tve@0.5/3'])
def test_wrong_names_are_refused(bad):
    with pytest.raises(ValueError):
        make_retimer(bad)


def test_parse():
    assert parse('pcr@2.5') == ('pcr', 2.5) and parse('native') == ('native', 1.0)
    assert parse('tve@2/3') == ('tve', (2.0, 3.0)) and parse('tve@a/b.json:0.01') == ('tve', ('a/b.json', 0.01))
