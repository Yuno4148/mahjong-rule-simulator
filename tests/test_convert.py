from riichienv import convert


class TestConvert:
    def test_tid_to_mpsz(self):
        # 1m -> 0
        assert convert.tid_to_mpsz(0, red_fives=True) == "1m"
        # 5m Red -> 16
        assert convert.tid_to_mpsz(16, red_fives=True) == "0m"
        # 5m Non-red -> 17
        assert convert.tid_to_mpsz(17, red_fives=True) == "5m"
        # 9m -> 32
        assert convert.tid_to_mpsz(32, red_fives=True) == "9m"

        # 1z (East) -> 108
        assert convert.tid_to_mpsz(108, red_fives=True) == "1z"
        # 5z (White) -> 108 + 16 = 124
        assert convert.tid_to_mpsz(124, red_fives=True) == "5z"

    def test_tid_to_mjai(self):
        # 1m -> 1m
        assert convert.tid_to_mjai(0, red_fives=True) == "1m"
        # 5m Red -> 5mr
        assert convert.tid_to_mjai(16, red_fives=True) == "5mr"
        # 5m Non-red -> 5m
        assert convert.tid_to_mjai(17, red_fives=True) == "5m"

        # 1z -> E
        assert convert.tid_to_mjai(108, red_fives=True) == "E"
        # 2z -> S
        assert convert.tid_to_mjai(112, red_fives=True) == "S"
        # 5z -> P
        assert convert.tid_to_mjai(124, red_fives=True) == "P"
        # 6z -> F
        assert convert.tid_to_mjai(128, red_fives=True) == "F"
        # 7z -> C
        assert convert.tid_to_mjai(132, red_fives=True) == "C"

    def test_mpsz_to_tid(self):
        assert convert.mpsz_to_tid("1m") == 0
        assert convert.mpsz_to_tid("0m") == 16
        assert convert.mpsz_to_tid("5m") == 17  # Canonical non-red
        assert convert.mpsz_to_tid("1z") == 108
        assert convert.mpsz_to_tid("5z") == 124

    def test_mjai_to_tid(self):
        assert convert.mjai_to_tid("1m") == 0
        assert convert.mjai_to_tid("5mr") == 16
        assert convert.mjai_to_tid("5m") == 17
        assert convert.mjai_to_tid("E") == 108
        assert convert.mjai_to_tid("P") == 124
        assert convert.mjai_to_tid("C") == 132

    def test_conversions_cross(self):
        # mjai -> mpsz
        assert convert.mjai_to_mpsz("E") == "1z"
        assert convert.mjai_to_mpsz("5mr") == "0m"

        # mpsz -> mjai
        assert convert.mpsz_to_mjai("1z") == "E"
        assert convert.mpsz_to_mjai("0p") == "5pr"

    def test_lists(self):
        tids = [0, 16, 124]
        assert convert.tid_to_mpsz_list(tids, red_fives=True) == ["1m", "0m", "5z"]
        assert convert.tid_to_mjai_list(tids, red_fives=True) == ["1m", "5mr", "P"]


class TestRedFivesSetting:
    def test_no_red_fives_are_ordinary_fives(self):
        for tid, mpsz, mjai in [(16, "5m", "5m"), (52, "5p", "5p"), (88, "5s", "5s")]:
            assert convert.tid_to_mpsz(tid, red_fives=False) == mpsz
            assert convert.tid_to_mjai(tid, red_fives=False) == mjai
            assert not convert.is_red_five(tid, red_fives=False)
            assert convert.is_red_five(tid, red_fives=True)
        assert convert.tid_to_mjai_list([16, 52, 88], red_fives=False) == ["5m", "5p", "5s"]

    def test_tile_type_is_never_red(self):
        assert convert.t34_to_mjai(4) == "5m"
        assert convert.t34_to_mjai(13) == "5p"
        assert convert.t34_to_mjai(27) == "E"
