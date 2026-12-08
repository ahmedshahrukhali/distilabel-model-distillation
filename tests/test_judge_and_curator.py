"""Unit tests for Prometheus-2 judge, deterministic verifier, deduplication, and contamination guard."""

from src.curator import DatasetCurator, jaccard_similarity
from src.judge import DeterministicVerifier, PrometheusJudgeEngine, parse_prometheus_result
from src.models import SeedPrompt, SFTExample, TeacherTrajectory


def _sample_prompt() -> SeedPrompt:
    return SeedPrompt(
        prompt_id="test_fin_01",
        domain="financial_compliance",
        difficulty="medium",
        instruction="Verify leverage covenant in JSON.",
        context="Maple Corp FY2025: Debt $42.0M, Adjusted EBITDA $12.0M. Max Leverage 3.25x.",
        required_schema_keys=["verdict", "computed_ratio", "threshold"],
        must_include_facts=["BREACH", "3.5", "3.25"],
        forbidden_claims=["COMPLIANT"],
        reference_answer='{"verdict": "BREACH", "computed_ratio": 3.5, "threshold": 3.25}',
    )


def test_parse_prometheus_result():
    feedback, score = parse_prometheus_result(
        "[FEEDBACK] Grounded in exact FY2025 numbers and valid JSON. [RESULT] 4.8"
    )
    assert score == 4.8
    assert "FY2025" in feedback

    _, missing_score = parse_prometheus_result("No result tag here")
    assert missing_score is None


def test_deterministic_verifier_catches_invalid_json_and_hallucination():
    prompt = _sample_prompt()
    verifier = DeterministicVerifier()

    # 1. Clean response passes
    good = TeacherTrajectory(
        trajectory_id="t_good",
        prompt_id=prompt.prompt_id,
        domain=prompt.domain,
        model_id="gpt-4o",
        provider="mock",
        response='{"verdict": "BREACH", "computed_ratio": 3.5, "threshold": 3.25}',
        reasoning_trace="Computed 42.0 / 12.0 = 3.5x which exceeds 3.25x maximum leverage.",
    )
    det_good = verifier.verify(prompt, good)
    assert det_good.passed_precheck is True
    assert det_good.fact_coverage == 1.0

    # 2. Forbidden hallucination fails
    bad_halluc = good.model_copy(
        update={
            "trajectory_id": "t_bad",
            "response": '{"verdict": "COMPLIANT", "computed_ratio": 2.9, "threshold": 3.25}',
        }
    )
    det_bad = verifier.verify(prompt, bad_halluc)
    assert det_bad.passed_precheck is False
    assert "COMPLIANT" in det_bad.forbidden_hits

    # 3. Non-JSON fails
    bad_json = good.model_copy(update={"trajectory_id": "t_text", "response": "It is a breach."})
    det_json = verifier.verify(prompt, bad_json)
    assert det_json.json_parseable is False
    assert "invalid_json" in det_json.rejection_reasons


def test_prometheus_judge_and_dpo_preference_pair():
    prompt = _sample_prompt()
    judge = PrometheusJudgeEngine()

    good = TeacherTrajectory(
        trajectory_id="t1",
        prompt_id=prompt.prompt_id,
        domain=prompt.domain,
        model_id="frontier-teacher-70b",
        provider="mock",
        response='{"verdict": "BREACH", "computed_ratio": 3.5, "threshold": 3.25}',
        reasoning_trace="Step 1: Extracted Debt=$42.0M and EBITDA=$12.0M. Step 2: Ratio 3.5x > 3.25x -> BREACH.",
    )
    weak = TeacherTrajectory(
        trajectory_id="t2",
        prompt_id=prompt.prompt_id,
        domain=prompt.domain,
        model_id="frontier-teacher-70b",
        provider="mock",
        response='{"verdict": "COMPLIANT", "computed_ratio": 3.0}',
        reasoning_trace="Looks fine.",
    )

    ev_good = judge.evaluate(prompt, good)
    ev_weak = judge.evaluate(prompt, weak)
    assert ev_good.passed is True
    assert ev_weak.passed is False
    assert ev_weak.hallucination_flag is True
    assert ev_good.deepeval_metrics["schema_adherence"] == 1.0

    pair = judge.build_preference_pair(prompt, good, ev_good, weak, ev_weak, min_margin=0.5)
    assert pair is not None
    assert pair.chosen == good.response
    assert pair.rejected == weak.response
    assert pair.margin >= 1.0
    assert pair.position_consistent is True


def test_deduplication_and_contamination_guard():
    curator = DatasetCurator(near_dedup_threshold=0.80, contamination_ngram=6)

    ex1 = SFTExample(
        prompt_id="p1",
        domain="sql_analytics",
        teacher_model="gpt-4o",
        judge_score=4.9,
        messages=[
            {"role": "user", "content": "Compute total delivered order revenue grouped by seller state."},
            {"role": "assistant", "content": '{"sql": "SELECT seller_state, SUM(price) FROM orders;"}'},
        ],
    )
    # Exact duplicate with lower score
    ex2 = ex1.model_copy(update={"prompt_id": "p2", "judge_score": 4.2})
    # Near duplicate (one word tweaked)
    ex3 = SFTExample(
        prompt_id="p3",
        domain="sql_analytics",
        teacher_model="gpt-4o",
        judge_score=4.5,
        messages=[
            {"role": "user", "content": "Compute total delivered order revenue grouped by seller state!"},
            {"role": "assistant", "content": '{"sql": "SELECT seller_state, SUM(price) FROM orders;"}'},
        ],
    )
    # Distinct example
    ex4 = SFTExample(
        prompt_id="p4",
        domain="financial_compliance",
        teacher_model="gpt-4o",
        judge_score=4.7,
        messages=[
            {"role": "user", "content": "Verify DSCR covenant ratio from FY2025 balance sheet schedule."},
            {"role": "assistant", "content": '{"verdict": "BREACH", "computed_ratio": 1.1}'},
        ],
    )

    kept, stats = curator.deduplicate_sft([ex2, ex1, ex3, ex4])
    assert stats.exact_duplicates_removed == 1
    assert stats.near_duplicates_removed == 1
    assert stats.retained_count == 2
    assert {e.prompt_id for e in kept} == {"p1", "p4"}
    assert jaccard_similarity("a b c d e", "a b c d e", ngram_size=3) == 1.0

    # Contamination probe: inject an eval prompt whose context overlaps ex4
    eval_probe = SeedPrompt(
        prompt_id="eval_leak",
        domain="financial_compliance",
        instruction="Check covenant",
        context="Verify DSCR covenant ratio from FY2025 balance sheet schedule.",
        reference_answer="{}",
    )
    report = curator.audit_contamination(kept, [eval_probe])
    assert report.clean is False
    assert "p4" in report.contaminated_prompt_ids
    assert report.contamination_rate_pct == 50.0
