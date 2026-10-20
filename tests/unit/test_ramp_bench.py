from benchmarks.ramp_bench import summarize


def test_summarize_only_counts_the_settled_part_of_a_step():
    frames = [{"t": t, "outcome": o, "ms": ms} for t, o, ms in
              [(1, "kept", 999), (6, "sent", 10), (7, "sent", 2), (8, "failed", None), (12, "sent", 5)]]
    samples = [{"t": t, "waiting": w, "prefetch_backlog": 0, "active_mb": 1, "peak_rss_mb": 1, "stream_fps": f,
                "frames_kept": k, "frames_dropped": d, "rss_mb": k, "ask_fallbacks": d, "frames_reprepared": k}
               for t, w, f, k, d in [(2, 9, 10.0, 0, 0), (6, 3, 5.0, 10, 2), (8, 4, 2.5, 14, 6), (11, 1, 1.0, 99, 99)]]
    row = summarize(2, 0, 10, frames, [], samples, settle=5)
    assert row["sent_per_s"] == 3 / 5 and row["failed"] == 1 and row["frame_ms_p99"] == 10
    assert row["kept_per_s"] == 2 and row["dropped_per_s"] == 2
    assert row["max_waiting"] == 4 and row["stream_fps"] == 2.5
    assert row["rss_mb_end"] == 14 and row["ask_fallbacks"] == 4 and row["reprepared"] == 4
