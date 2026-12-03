import csv
import io

import pytest

from scripts.yr_perf_1_2.measurement import summarize, validate_suite


def samples(case="P0", event="1.0", device="1.2", verified="4194304"):
    return list(csv.DictReader(io.StringIO(
        "case,sample,workset_bytes,logical_bytes,event_ms,main_ms,device_ms,capture_ms,verified_words,expected_words\n"
        f"{case},0,16777216,0,{event},1.1,{device},0,{verified},4194304\n"
    )))


def test_rejects_incomplete_readback():
    with pytest.raises(ValueError, match="readback"):
        summarize(samples(verified="4194303"))


@pytest.mark.parametrize("event", ["nan", "inf", "0", "-1"])
def test_rejects_invalid_event(event):
    with pytest.raises(ValueError, match="event"):
        summarize(samples(event=event))


def test_main_scope_is_explicit_for_independent_streams():
    row, = summarize(samples(case="P3"))
    assert row["event_scope"] == "main_stream_only"
    assert row["device_ms_p50"] == pytest.approx(1.2)


def test_bandwidth_is_logical_and_counts_both_sides_of_copy():
    data = samples(case="copy")
    data[0]["logical_bytes"] = "33554432"
    row, = summarize(data)
    assert row["logical_gb_s_p50"] == pytest.approx(33.554432)
    assert "dram_gb_s_p50" not in row


def test_rejects_duplicate_samples():
    data = samples()
    with pytest.raises(ValueError, match="duplicate"):
        summarize(data + data)


def test_suite_rejects_unknown_case_or_incomplete_roster():
    invalid = [{"process": 1, **samples(case="unknown")[0]}]
    with pytest.raises(ValueError, match="invalid suite"):
        validate_suite(invalid, "timing")
    incomplete = [{"process": 1, **samples()[0]}]
    with pytest.raises(ValueError, match="incorrect suite roster"):
        validate_suite(incomplete, "timing")
