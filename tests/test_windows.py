import pytest

from accent_id.audio import make_windows

SR = 100  # 1 s = 100 samples keeps the arithmetic readable
W = dict(sr=SR, length_s=6.0, hop_s=3.0, min_last_s=2.0)


def test_empty_input():
    assert make_windows(0, **W) == []


def test_shorter_than_one_window():
    assert make_windows(250, **W) == [(0, 250)]


def test_exactly_one_window():
    assert make_windows(600, **W) == [(0, 600)]


def test_exact_multiple_of_hop():
    assert make_windows(1200, **W) == [(0, 600), (300, 900), (600, 1200)]


def test_short_remainder_is_dropped():
    # full windows end at 900; 1 s left < min_last_s
    assert make_windows(1000, **W) == [(0, 600), (300, 900)]
    assert make_windows(750, **W) == [(0, 600)]


def test_long_remainder_gets_an_end_aligned_window():
    # full windows end at 900; 2 s left >= min_last_s
    assert make_windows(1100, **W) == [(0, 600), (300, 900), (500, 1100)]
    assert make_windows(850, **W) == [(0, 600), (250, 850)]


def test_all_windows_full_length_and_tail_bounded():
    for n in range(601, 4000, 37):
        wins = make_windows(n, **W)
        assert all(e - s == 600 for s, e in wins)
        assert all(0 <= s < e <= n for s, e in wins)
        assert n - max(e for _, e in wins) < 2.0 * SR


def test_bad_parameters():
    with pytest.raises(ValueError):
        make_windows(1000, sr=SR, length_s=0, hop_s=3, min_last_s=1)
