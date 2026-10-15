from benchmarks.ramp_bench import summarize


def test_summarize_only_counts_the_settled_part_of_a_step():
    frames = [{"t": t, "outcome": o, "ms": ms} for t, o, ms in
              [(1, "kept", 999), (6, "kept", 10), (7, "busy", 2), (8, "failed", 30000), (12, "kept", 5)]]
    samples = [{"t": t, "waiting": w, "prefetch_backlog": 0, "active_mb": 1, "peak_rss_mb": 1, "stream_fps": f}
               for t, w, f in [(2, 9, 10.0), (7, 3, 5.0), (9, 4, 2.5)]]
    row = summarize(2, 0, 10, frames, [], samples, settle=5)
    assert row["kept_per_s"] == 1 / 5 and row["busy_per_s"] == 1 / 5 and row["failed"] == 1
    assert row["max_waiting"] == 4 and row["stream_fps"] == 2.5
