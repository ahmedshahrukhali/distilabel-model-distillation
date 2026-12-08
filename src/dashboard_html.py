"""Interactive HTML/Tailwind/Chart.js dashboard for the Distillation & Synthetic Data Workbench."""

from __future__ import annotations


def render_dashboard_html() -> str:
    """Return self-contained interactive web UI backed by FastAPI REST endpoints."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Distilabel Model Distillation Workbench</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen font-sans">
  <header class="border-b border-slate-800 bg-slate-900/80 backdrop-blur sticky top-0 z-10">
    <div class="max-w-7xl mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4">
      <div>
        <h1 class="text-xl font-bold tracking-tight text-white">
          Distilabel Model Distillation Workbench
        </h1>
        <p class="text-xs text-slate-400">
          Synthetic Trajectory Curation &bull; Prometheus-2 LLM-as-a-Judge &bull; QLoRA SFT/DPO &bull; Cost/Latency Arbitrage
        </p>
      </div>
      <div class="flex items-center gap-3 text-xs">
        <span id="healthBadge" class="px-2.5 py-1 rounded-full bg-emerald-950 text-emerald-300 border border-emerald-700/60">
          API Ready
        </span>
        <a href="/docs" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700">
          OpenAPI Docs
        </a>
      </div>
    </div>
  </header>

  <main class="max-w-7xl mx-auto px-6 py-6 space-y-6">
    <!-- Controls Card -->
    <section class="bg-slate-900 border border-slate-800 rounded-xl p-5">
      <h2 class="text-sm font-semibold uppercase tracking-wider text-slate-400 mb-4">
        Launch Distillation Pipeline Run
      </h2>
      <div class="grid grid-cols-1 md:grid-cols-5 gap-4">
        <div>
          <label class="block text-xs text-slate-400 mb-1">Teacher Model</label>
          <select id="teacherModel" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm">
            <option value="frontier-teacher-70b">frontier-teacher-70b ($8.50/1M)</option>
            <option value="claude-3-5-sonnet">claude-3-5-sonnet ($7.20/1M)</option>
            <option value="gpt-4o">gpt-4o ($5.13/1M)</option>
            <option value="gemini-2.5-pro">gemini-2.5-pro ($4.31/1M)</option>
          </select>
        </div>
        <div>
          <label class="block text-xs text-slate-400 mb-1">Student Model (7B/8B)</label>
          <select id="studentModel" class="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm">
            <option value="qwen2.5-7b-instruct">qwen2.5-7b-instruct ($0.29/1M)</option>
            <option value="llama-3.1-8b-instruct">llama-3.1-8b-instruct ($0.31/1M)</option>
            <option value="mistral-7b-instruct-v0.3">mistral-7b-instruct-v0.3 ($0.26/1M)</option>
          </select>
        </div>
        <div>
          <label class="block text-xs text-slate-400 mb-1">Min Judge Score (1-5)</label>
          <input id="minScore" type="number" step="0.1" min="1.0" max="5.0" value="4.0"
            class="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm" />
        </div>
        <div>
          <label class="block text-xs text-slate-400 mb-1">Daily Prod Requests</label>
          <input id="dailyRequests" type="number" step="5000" min="1000" value="50000"
            class="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm" />
        </div>
        <div class="flex items-end">
          <button id="runBtn" onclick="executeRun()"
            class="w-full bg-indigo-600 hover:bg-indigo-500 text-white font-semibold py-2 px-4 rounded-lg text-sm transition">
            Run Distillation DAG
          </button>
        </div>
      </div>
    </section>

    <!-- KPI Row -->
    <section class="grid grid-cols-2 md:grid-cols-5 gap-4">
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-4">
        <div class="text-xs text-slate-400">Cost Reduction</div>
        <div id="kpiCost" class="text-2xl font-bold text-emerald-400 mt-1">--</div>
        <div id="kpiSavings" class="text-xs text-slate-500 mt-0.5">Monthly savings</div>
      </div>
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-4">
        <div class="text-xs text-slate-400">Latency Speedup</div>
        <div id="kpiSpeedup" class="text-2xl font-bold text-sky-400 mt-1">--</div>
        <div id="kpiLatency" class="text-xs text-slate-500 mt-0.5">p50 teacher vs student</div>
      </div>
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-4">
        <div class="text-xs text-slate-400">Accuracy Retention</div>
        <div id="kpiRetention" class="text-2xl font-bold text-violet-400 mt-1">--</div>
        <div id="kpiLift" class="text-xs text-slate-500 mt-0.5">Distillation lift</div>
      </div>
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-4">
        <div class="text-xs text-slate-400">Curated SFT / DPO</div>
        <div id="kpiCorpus" class="text-2xl font-bold text-amber-400 mt-1">--</div>
        <div id="kpiContam" class="text-xs text-slate-500 mt-0.5">Contamination check</div>
      </div>
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-4">
        <div class="text-xs text-slate-400">GPU Payback Period</div>
        <div id="kpiPayback" class="text-2xl font-bold text-teal-400 mt-1">--</div>
        <div id="kpiVram" class="text-xs text-slate-500 mt-0.5">QLoRA VRAM budget</div>
      </div>
    </section>

    <!-- Charts Row -->
    <section class="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-5">
        <h3 class="text-sm font-semibold text-slate-200 mb-3">Prometheus-2 Judge Score Distribution</h3>
        <canvas id="scoreChart" height="160"></canvas>
      </div>
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-5">
        <h3 class="text-sm font-semibold text-slate-200 mb-3">Held-Out Benchmark: Teacher vs. Baseline vs. Distilled</h3>
        <canvas id="benchChart" height="160"></canvas>
      </div>
    </section>

    <!-- Export & Trajectory Inspector -->
    <section class="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 class="text-sm font-semibold text-slate-200">Judge Evaluation &amp; DPO Preference Inspector</h3>
          <p id="runMeta" class="text-xs text-slate-400 mt-0.5">Click "Run Distillation DAG" to execute the pipeline.</p>
        </div>
        <div id="exportBtns" class="hidden flex flex-wrap gap-2 text-xs">
          <a id="dlSft" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700" download>SFT JSONL</a>
          <a id="dlDpo" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700" download>DPO JSONL</a>
          <a id="dlRecipe" class="px-3 py-1.5 rounded-lg bg-indigo-900/70 hover:bg-indigo-800 border border-indigo-700" download>QLoRA TRL Script</a>
          <a id="dlDistilabel" class="px-3 py-1.5 rounded-lg bg-emerald-900/70 hover:bg-emerald-800 border border-emerald-700" download>Distilabel Script</a>
        </div>
      </div>

      <div class="overflow-x-auto">
        <table class="w-full text-left text-xs border-collapse">
          <thead>
            <tr class="border-b border-slate-800 text-slate-400">
              <th class="py-2 pr-4">Prompt ID</th>
              <th class="py-2 pr-4">Score</th>
              <th class="py-2 pr-4">Status</th>
              <th class="py-2 pr-4">Faithfulness</th>
              <th class="py-2 pr-4">Schema</th>
              <th class="py-2">Judge Critique</th>
            </tr>
          </thead>
          <tbody id="evalTableBody" class="divide-y divide-slate-800/70"></tbody>
        </table>
      </div>
    </section>
  </main>

  <script>
    let scoreChart = null;
    let benchChart = null;

    async function executeRun() {
      const btn = document.getElementById("runBtn");
      btn.disabled = true;
      btn.textContent = "Running DAG...";
      try {
        const resp = await fetch("/api/v1/runs", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            provider: "mock",
            teacher_model: document.getElementById("teacherModel").value,
            student_model: document.getElementById("studentModel").value,
            min_judge_score: parseFloat(document.getElementById("minScore").value || "4.0"),
            daily_requests: parseInt(document.getElementById("dailyRequests").value || "50000", 10),
          }),
        });
        const data = await resp.json();
        renderRun(data);
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Distillation DAG";
      }
    }

    function renderRun(d) {
      const arb = d.arbitrage_report;
      document.getElementById("kpiCost").textContent = `${arb.cost_reduction_pct}%`;
      document.getElementById("kpiSavings").textContent = `$${arb.monthly_savings_usd.toLocaleString()}/mo saved`;
      document.getElementById("kpiSpeedup").textContent = `${arb.latency_speedup_x}x`;
      document.getElementById("kpiLatency").textContent = `${arb.teacher_latency_ms}ms -> ${arb.student_latency_ms}ms`;
      document.getElementById("kpiRetention").textContent = `${arb.accuracy_retention_pct}%`;
      const lift = arb.distillation_accuracy_lift_pts ?? 0;
      document.getElementById("kpiLift").textContent = `+${lift} pts vs zero-shot 7B`;
      document.getElementById("kpiCorpus").textContent = `${d.sft_dataset_size} / ${d.dpo_pairs_count}`;
      document.getElementById("kpiContam").textContent = d.contamination_report.clean
        ? "0% eval contamination"
        : "Contamination detected!";
      document.getElementById("kpiPayback").textContent = `${arb.payback_days} days`;
      document.getElementById("kpiVram").textContent = `${d.qlora_recipe.estimated_vram_gb} GB (${d.qlora_recipe.recommended_gpu})`;

      document.getElementById("runMeta").textContent =
        `Run ${d.run_id} | Passed ${d.passed_count}/${d.teacher_trajectories_count} | SHA-256 ${d.provenance_sha256.slice(0, 14)}...`;

      const exp = document.getElementById("exportBtns");
      exp.classList.remove("hidden");
      document.getElementById("dlSft").href = `/api/v1/runs/${d.run_id}/export/sft_jsonl`;
      document.getElementById("dlDpo").href = `/api/v1/runs/${d.run_id}/export/dpo_jsonl`;
      document.getElementById("dlRecipe").href = `/api/v1/runs/${d.run_id}/export/qlora_script`;
      document.getElementById("dlDistilabel").href = `/api/v1/runs/${d.run_id}/export/distilabel_script`;

      // Score Histogram
      const histLabels = Object.keys(d.score_histogram);
      const histVals = Object.values(d.score_histogram);
      if (scoreChart) scoreChart.destroy();
      scoreChart = new Chart(document.getElementById("scoreChart"), {
        type: "bar",
        data: {
          labels: histLabels,
          datasets: [{
            label: "Teacher Trajectories",
            data: histVals,
            backgroundColor: ["#ef4444", "#f97316", "#eab308", "#22c55e", "#10b981"],
            borderRadius: 6,
          }],
        },
        options: {
          plugins: {legend: {display: false}},
          scales: {
            y: {beginAtZero: true, ticks: {color: "#94a3b8"}},
            x: {ticks: {color: "#94a3b8"}},
          },
        },
      });

      // Benchmark Comparison Chart
      const ec = d.eval_comparison;
      const bLabels = ["Pass Rate (%)", "Schema Valid (%)", "Fact Coverage (%)"];
      if (benchChart) benchChart.destroy();
      benchChart = new Chart(document.getElementById("benchChart"), {
        type: "bar",
        data: {
          labels: bLabels,
          datasets: [
            {
              label: "Frontier Teacher",
              data: [ec.frontier_teacher.pass_rate_pct, ec.frontier_teacher.schema_validity_pct, ec.frontier_teacher.avg_fact_coverage_pct],
              backgroundColor: "#6366f1",
              borderRadius: 5,
            },
            {
              label: "Baseline Student (0-shot)",
              data: [ec.baseline_student.pass_rate_pct, ec.baseline_student.schema_validity_pct, ec.baseline_student.avg_fact_coverage_pct],
              backgroundColor: "#64748b",
              borderRadius: 5,
            },
            {
              label: "Distilled Student (QLoRA)",
              data: [ec.distilled_student.pass_rate_pct, ec.distilled_student.schema_validity_pct, ec.distilled_student.avg_fact_coverage_pct],
              backgroundColor: "#10b981",
              borderRadius: 5,
            },
          ],
        },
        options: {
          scales: {
            y: {beginAtZero: true, max: 100, ticks: {color: "#94a3b8"}},
            x: {ticks: {color: "#94a3b8"}},
          },
          plugins: {legend: {labels: {color: "#cbd5e1"}}},
        },
      });

      // Populate Table
      const tbody = document.getElementById("evalTableBody");
      tbody.innerHTML = d.evaluations.map(ev => {
        const badge = ev.passed
          ? '<span class="px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-800">PASS</span>'
          : `<span class="px-2 py-0.5 rounded bg-rose-950 text-rose-300 border border-rose-800">${ev.rejection_reason || "REJECT"}</span>`;
        return `<tr>
          <td class="py-2 pr-4 font-mono text-slate-300">${ev.prompt_id}</td>
          <td class="py-2 pr-4 font-semibold text-white">${ev.weighted_score.toFixed(2)}</td>
          <td class="py-2 pr-4">${badge}</td>
          <td class="py-2 pr-4 text-slate-300">${ev.scores_by_criterion.faithfulness.toFixed(2)}</td>
          <td class="py-2 pr-4 text-slate-300">${ev.format_valid ? "Valid" : "Invalid"}</td>
          <td class="py-2 text-slate-400">${ev.critique}</td>
        </tr>`;
      }).join("");
    }

    // Auto-run initial demo snapshot on page load
    window.addEventListener("DOMContentLoaded", executeRun);
  </script>
</body>
</html>
"""
