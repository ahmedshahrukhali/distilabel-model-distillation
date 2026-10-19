from src.distill import DistilabelPipeline, DistillationExample


def test_distilabel_filtering_and_arbitrage():
    pipe = DistilabelPipeline(min_judge_score=4.0)
    samples = [
        DistillationExample("Query 1", "Good answer", 4.7, "trace 1"),
        DistillationExample("Query 2", "Weak answer", 2.5, "trace 2"),
    ]
    kept = pipe.filter_synthetic_corpus(samples)
    assert len(kept) == 1
    assert kept[0].judge_score == 4.7

    metrics = pipe.compute_arbitrage_metrics(
        teacher_cost_per_1m_tokens=15.0,
        student_cost_per_1m_tokens=0.80,
        teacher_latency_ms=3200.0,
        student_latency_ms=650.0,
        teacher_accuracy=0.91,
        student_accuracy=0.895,
    )
    assert metrics["cost_reduction_pct"] > 90.0
    assert metrics["latency_speedup_x"] > 4.5
    assert metrics["accuracy_retention_pct"] > 98.0
