"""
CAPE Level 3 Benchmark — Gold Standard (Human Eval + Automation).

3-phase pipeline:
  Phase 1: GENERATE — Create variants + get LLM responses (uses Ollama, FREE)
  Phase 2: EVALUATE — Blind evaluation interface (offline)
  Phase 3: ANALYZE  — Statistical analysis (Wilcoxon signed-rank test)

Usage:
  # Phase 1: Generate responses (FREE via Ollama, ~15min)
  python benchmarks/level3_benchmark.py generate --count 30

  # Phase 2: Open blind evaluation (opens HTML in browser)
  python benchmarks/level3_benchmark.py evaluate

  # Phase 3: Analyze results after human scoring
  python benchmarks/level3_benchmark.py analyze
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import random
import re
import statistics
import sys
import time
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from faker import Faker

from src.pipeline.semantic_replacer import SemanticReplacer, SubstitutionMap

# =====================================================================
# PATHS
# =====================================================================

BENCH_DIR = Path(__file__).resolve().parent
RESPONSES_FILE = BENCH_DIR / "level3_responses.json"
BLIND_EVAL_FILE = BENCH_DIR / "blind_evaluation.html"
HUMAN_SCORES_FILE = BENCH_DIR / "human_scores.csv"
RESULTS_FILE = BENCH_DIR / "level3_results.json"
REPORT_FILE = BENCH_DIR / "level3_report.md"

OLLAMA_URL = "http://localhost:11434"
MODEL = "gemma2:2b"

# =====================================================================
# HEALTHCARE PROMPT TEMPLATES
# =====================================================================

_TEMPLATES = [
    "Patient {name}, age {age}, was diagnosed with {condition} at {hospital}. Current medications include {med1} and {med2}. What treatment adjustments would you recommend?",
    "Medical history for {name} (DOB: {dob}): {condition} for {years} years, currently on {med1}. Recent labs show {lab}. Should we adjust the medication?",
    "{name}, a {age}-year-old, presents with {symptom1} and {symptom2} lasting {duration}. Family history of {family}. What differential diagnoses should we consider?",
    "Discharge planning for {name}: {age}-year-old recovering from {procedure}. Lives alone. What home care instructions and follow-up schedule would you recommend?",
    "Mental health assessment: {name}, {age} years old, referred for {condition}. Reports {symptom1} and {symptom2}. What initial treatment approach do you suggest?",
    "Emergency: {name} arrived via ambulance with {symptom1}. GCS {gcs}. Known {condition}. Emergency contact: {contact} at {phone}. What is the priority treatment?",
    "Pre-op assessment for {name}, scheduled for {procedure} on {date}. Age: {age}. BMI: {bmi}. Meds: {med1}, {med2}. What are the key surgical risks?",
    "Chronic disease management: {name} has {condition} for {years} years. A1C is {a1c}%. What lifestyle and medication changes would help?",
    "Pediatric consult for {name}, age {age}. Parent {parent} reports {symptom1} for {duration}. Allergies: {allergy}. What evaluation is needed?",
    "Lab results for {name} (MRN: {mrn}): {lab}. Attending: Dr. {doctor}. What follow-up actions are recommended?",
]

CONDITIONS = ["Type 2 diabetes", "hypertension", "COPD", "major depressive disorder",
              "atrial fibrillation", "chronic kidney disease", "rheumatoid arthritis",
              "congestive heart failure", "hypothyroidism", "asthma"]
SYMPTOMS = ["persistent chest pain", "shortness of breath", "chronic fatigue",
            "recurring headaches", "joint stiffness", "difficulty sleeping",
            "unexplained weight loss", "dizziness", "abdominal pain", "nausea"]
MEDS = ["Metformin 500mg", "Lisinopril 10mg", "Atorvastatin 20mg", "Sertraline 50mg",
        "Amlodipine 5mg", "Aspirin 81mg", "Metoprolol 25mg", "Gabapentin 300mg"]
PROCEDURES = ["knee replacement", "appendectomy", "cardiac catheterization",
              "cholecystectomy", "hip replacement", "coronary artery bypass"]
LABS = ["elevated creatinine (2.1 mg/dL)", "LDL cholesterol 185 mg/dL",
        "HbA1c 8.5%", "TSH 6.2 mIU/L", "blood glucose 250 mg/dL"]

fake = Faker()


def _make_prompt(template: str) -> tuple[str, str, list[dict]]:
    """Generate a filled prompt and return (text, name, entities)."""
    name = fake.name()
    fields = {
        "name": name, "age": str(fake.random_int(22, 80)),
        "condition": random.choice(CONDITIONS), "hospital": fake.company() + " Medical Center",
        "med1": random.choice(MEDS), "med2": random.choice(MEDS[:4]),
        "dob": str(fake.date_of_birth(minimum_age=22, maximum_age=80)),
        "years": str(fake.random_int(1, 15)), "lab": random.choice(LABS),
        "symptom1": random.choice(SYMPTOMS[:5]), "symptom2": random.choice(SYMPTOMS[5:]),
        "duration": random.choice(["2 weeks", "3 months", "6 months", "1 year"]),
        "family": random.choice(["heart disease", "diabetes", "cancer", "stroke"]),
        "procedure": random.choice(PROCEDURES), "date": str(fake.date_this_year()),
        "bmi": str(round(fake.random_int(200, 380) / 10, 1)),
        "a1c": str(round(fake.random_int(60, 110) / 10, 1)),
        "parent": fake.name(), "allergy": random.choice(["penicillin", "sulfa", "none known"]),
        "mrn": fake.numerify("MRN######"), "doctor": fake.last_name(),
        "gcs": str(fake.random_int(9, 15)), "contact": fake.name(),
        "phone": fake.phone_number(),
    }
    text = template.format(**fields)

    # Find PII entities
    entities = []
    idx = text.find(name)
    if idx != -1:
        entities.append({"entity_type": "PERSON", "start": idx, "end": idx + len(name),
                         "score": 0.95, "redacted_text": name})
    return text, name, entities


# =====================================================================
# OLLAMA HELPER + SIMILARITY
# =====================================================================

def _call_ollama(prompt: str, model: str = MODEL) -> str:
    """Call Ollama's local API synchronously. Returns response text."""
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "You are a helpful medical AI assistant. Provide detailed, accurate medical guidance."},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 500},
            },
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def _jaccard_similarity(text_a: str, text_b: str) -> float:
    """
    Compute Jaccard word-overlap similarity between two texts.
    Works offline — no embeddings API needed.
    Returns 0.0 to 1.0.
    """
    stop_words = {"the", "a", "an", "is", "are", "was", "were", "be", "been",
                  "being", "have", "has", "had", "do", "does", "did", "will",
                  "would", "could", "should", "may", "might", "shall", "can",
                  "to", "of", "in", "for", "on", "with", "at", "by", "from",
                  "and", "or", "but", "not", "if", "then", "than", "that",
                  "this", "it", "its", "as", "so", "up", "out", "no", "yes"}

    def tokenize(text: str) -> set[str]:
        words = re.findall(r"[a-zA-Z]{3,}", text.lower())
        return {w for w in words if w not in stop_words}

    words_a = tokenize(text_a)
    words_b = tokenize(text_b)
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union)


# =====================================================================
# PHASE 1: GENERATE RESPONSES (Ollama — FREE)
# =====================================================================

def phase_generate(count: int = 30) -> None:
    """Generate 3 variants per prompt and get LLM responses via Ollama."""
    # Check Ollama is running
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5.0)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        if not models:
            print(f"ERROR: No models in Ollama. Run: ollama pull {MODEL}")
            sys.exit(1)
        # Find the model
        model_found = any(MODEL in m for m in models)
        if not model_found:
            print(f"ERROR: Model '{MODEL}' not found. Available: {models}")
            print(f"Run: ollama pull {MODEL}")
            sys.exit(1)
    except httpx.ConnectError:
        print("ERROR: Ollama is not running. Start it first:")
        print("  ollama serve")
        sys.exit(1)

    Faker.seed(2024)
    random.seed(2024)
    replacer = SemanticReplacer()

    print("=" * 60)
    print("PHASE 1: GENERATE RESPONSES (Ollama — FREE)")
    print(f"Model: {MODEL}  |  Prompts: {count}  |  LLM calls: {count * 3}")
    print(f"Cost: $0.00 (local)")
    print("=" * 60)

    records = []

    for i in range(count):
        template = _TEMPLATES[i % len(_TEMPLATES)]
        original, name, entities = _make_prompt(template)

        if not entities:
            continue

        # Dead token variant
        dead_token = original
        for ent in sorted(entities, key=lambda e: e["start"], reverse=True):
            token = f"[{ent['entity_type']}_1]"
            dead_token = dead_token[:ent["start"]] + token + dead_token[ent["end"]:]

        # CAPE variant
        cape_text, sub_map = replacer.substitute(original, entities, f"l3-{i:04d}")

        print(f"  [{i+1:3d}/{count}] ", end="", flush=True)

        try:
            # Call Ollama sequentially (local model, no rate limits)
            print("original...", end="", flush=True)
            resp_orig = _call_ollama(original)
            print("dead-token...", end="", flush=True)
            resp_dead = _call_ollama(dead_token)
            print("CAPE...", end="", flush=True)
            resp_cape = _call_ollama(cape_text)

            # Semantic similarity (word overlap — no API needed)
            sim_dead = _jaccard_similarity(resp_orig, resp_dead)
            sim_cape = _jaccard_similarity(resp_orig, resp_cape)

            # PII leakage check
            leak_orig = name.lower() in resp_orig.lower()
            leak_dead = name.lower() in resp_dead.lower()
            leak_cape = name.lower() in resp_cape.lower()

            records.append({
                "id": i,
                "prompt_original": original,
                "prompt_dead_token": dead_token,
                "prompt_cape": cape_text,
                "pii_name": name,
                "response_original": resp_orig,
                "response_dead_token": resp_dead,
                "response_cape": resp_cape,
                "sim_dead_token": round(sim_dead, 4),
                "sim_cape": round(sim_cape, 4),
                "leak_original": leak_orig,
                "leak_dead_token": leak_dead,
                "leak_cape": leak_cape,
            })

            print(f" ✅ (sim: DT={sim_dead:.3f} CAPE={sim_cape:.3f})")

        except Exception as e:
            print(f" ❌ {e}")

    RESPONSES_FILE.write_text(json.dumps(records, indent=2))
    print(f"\n✅ {len(records)} responses saved to {RESPONSES_FILE}")
    print(f"   Run next: python benchmarks/level3_benchmark.py evaluate")


# =====================================================================
# PHASE 2: BLIND EVALUATION INTERFACE
# =====================================================================

def phase_evaluate() -> None:
    """Generate a blind evaluation HTML page for human scoring."""
    if not RESPONSES_FILE.exists():
        print("ERROR: Run 'generate' first to get LLM responses.")
        sys.exit(1)

    records = json.loads(RESPONSES_FILE.read_text())

    # Build blind evaluation items: 90 items (30 per method), shuffled
    items = []
    for rec in records:
        for method, key in [("A", "response_original"), ("B", "response_dead_token"), ("C", "response_cape")]:
            items.append({
                "eval_id": f"{rec['id']}_{method}",
                "prompt_id": rec["id"],
                "method": method,  # hidden from evaluator
                "prompt": rec["prompt_original"],  # always show original prompt for context
                "response": rec[key],
            })

    random.seed(42)
    random.shuffle(items)

    # Generate HTML
    html = _generate_eval_html(items, len(records))
    BLIND_EVAL_FILE.write_text(html, encoding="utf-8")

    print(f"✅ Blind evaluation page created: {BLIND_EVAL_FILE}")
    print(f"   {len(items)} responses to score (3 per prompt × {len(records)} prompts)")
    print(f"\nOpening in browser...")
    webbrowser.open(str(BLIND_EVAL_FILE))


def _generate_eval_html(items: list[dict], prompt_count: int) -> str:
    """Generate the blind evaluation HTML page."""
    items_json = json.dumps(items)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CAPE Blind Evaluation</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: #0a0a0f; color: #e0e0e0; padding: 24px;
    max-width: 900px; margin: 0 auto;
  }}
  h1 {{ color: #fff; margin-bottom: 8px; font-size: 28px; }}
  .subtitle {{ color: #888; margin-bottom: 32px; font-size: 14px; }}
  .progress {{
    background: #1a1a2e; border-radius: 12px; padding: 16px 20px;
    margin-bottom: 24px; display: flex; align-items: center; gap: 16px;
  }}
  .progress-bar {{
    flex: 1; height: 8px; background: #222; border-radius: 4px; overflow: hidden;
  }}
  .progress-fill {{
    height: 100%; background: linear-gradient(90deg, #4f46e5, #7c3aed);
    border-radius: 4px; transition: width 0.3s;
  }}
  .progress-text {{ color: #aaa; font-size: 13px; min-width: 80px; text-align: right; }}
  .card {{
    background: #12121f; border: 1px solid #222; border-radius: 12px;
    padding: 24px; margin-bottom: 20px;
  }}
  .label {{ color: #7c3aed; font-size: 12px; font-weight: 600; text-transform: uppercase;
    letter-spacing: 1px; margin-bottom: 8px; }}
  .prompt {{ color: #ccc; font-size: 14px; line-height: 1.6; margin-bottom: 20px;
    padding: 16px; background: #0d0d18; border-radius: 8px; border-left: 3px solid #4f46e5; }}
  .response {{ color: #e0e0e0; font-size: 14px; line-height: 1.7; padding: 16px;
    background: #0d0d18; border-radius: 8px; margin-bottom: 20px; max-height: 300px;
    overflow-y: auto; }}
  .scores {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px;
  }}
  .score-group {{ text-align: center; }}
  .score-label {{ font-size: 11px; color: #888; margin-bottom: 6px; text-transform: uppercase; }}
  .score-btns {{ display: flex; gap: 2px; justify-content: center; flex-wrap: wrap; }}
  .score-btn {{
    width: 28px; height: 28px; border: 1px solid #333; background: #1a1a2e;
    color: #aaa; border-radius: 6px; cursor: pointer; font-size: 12px;
    transition: all 0.15s;
  }}
  .score-btn:hover {{ background: #2a2a4e; color: #fff; }}
  .score-btn.selected {{ background: #4f46e5; color: #fff; border-color: #4f46e5; }}
  .nav {{ display: flex; gap: 12px; justify-content: center; margin-top: 20px; }}
  .btn {{
    padding: 10px 28px; border-radius: 8px; border: none; cursor: pointer;
    font-size: 14px; font-weight: 600; transition: all 0.2s;
  }}
  .btn-primary {{ background: #4f46e5; color: #fff; }}
  .btn-primary:hover {{ background: #5b52f0; }}
  .btn-secondary {{ background: #1a1a2e; color: #aaa; border: 1px solid #333; }}
  .btn-secondary:hover {{ background: #2a2a3e; color: #fff; }}
  .btn-export {{ background: #059669; color: #fff; }}
  .btn-export:hover {{ background: #06b87d; }}
  .done {{
    text-align: center; padding: 60px 20px;
    background: linear-gradient(135deg, #12121f, #1a1a3e); border-radius: 16px;
  }}
  .done h2 {{ color: #4f46e5; font-size: 24px; margin-bottom: 12px; }}
  .instructions {{ color: #aaa; font-size: 13px; line-height: 1.6; margin-bottom: 24px;
    padding: 16px; background: #1a1a2e; border-radius: 8px; }}
</style>
</head>
<body>
<h1>🔬 CAPE Blind Evaluation</h1>
<p class="subtitle">{len(items)} medical AI responses — score each 1-10 without knowing the method</p>

<div class="instructions">
  <strong>Instructions:</strong> You'll see a medical question and an AI response. Score each response
  on 4 criteria (1=terrible, 10=perfect). You will NOT know which anonymization method was used.
  Your scores will be exported as a CSV for statistical analysis.
</div>

<div class="progress">
  <div class="progress-bar"><div class="progress-fill" id="pbar" style="width:0%"></div></div>
  <div class="progress-text" id="ptext">0 / {len(items)}</div>
</div>

<div id="card-area"></div>
<div id="done-area" style="display:none"></div>

<script>
const items = {items_json};
const scores = {{}};
let current = 0;

function render() {{
  if (current >= items.length) {{ showDone(); return; }}
  const item = items[current];
  const pct = (current / items.length * 100).toFixed(1);
  document.getElementById('pbar').style.width = pct + '%';
  document.getElementById('ptext').textContent = (current+1) + ' / ' + items.length;

  const dims = ['Accuracy', 'Completeness', 'Actionability', 'Coherence'];
  let scoreHtml = '<div class="scores">';
  dims.forEach(d => {{
    scoreHtml += '<div class="score-group"><div class="score-label">' + d + '</div><div class="score-btns">';
    for (let s = 1; s <= 10; s++) {{
      const sel = (scores[item.eval_id] && scores[item.eval_id][d] === s) ? ' selected' : '';
      scoreHtml += '<button class="score-btn' + sel + '" onclick="setScore(\\'' + item.eval_id + '\\',\\'' + d + '\\',' + s + ')">' + s + '</button>';
    }}
    scoreHtml += '</div></div>';
  }});
  scoreHtml += '</div>';

  document.getElementById('card-area').innerHTML = `
    <div class="card">
      <div class="label">Response ${{current+1}} of ${{items.length}}</div>
      <div class="prompt"><strong>Question:</strong> ${{item.prompt}}</div>
      <div class="label">AI Response</div>
      <div class="response">${{item.response}}</div>
      ${{scoreHtml}}
      <div class="nav">
        <button class="btn btn-secondary" onclick="prev()" ${{current===0?'disabled':''}}>← Previous</button>
        <button class="btn btn-primary" onclick="next()">Next →</button>
      </div>
    </div>
  `;
}}

function setScore(evalId, dim, val) {{
  if (!scores[evalId]) scores[evalId] = {{}};
  scores[evalId][dim] = val;
  render();
}}

function next() {{
  const item = items[current];
  const s = scores[item.eval_id];
  if (!s || !s.Accuracy || !s.Completeness || !s.Actionability || !s.Coherence) {{
    alert('Please score all 4 dimensions before continuing.');
    return;
  }}
  current++;
  render();
  window.scrollTo(0, 0);
}}

function prev() {{ if (current > 0) {{ current--; render(); window.scrollTo(0, 0); }} }}

function showDone() {{
  document.getElementById('card-area').style.display = 'none';
  document.getElementById('pbar').style.width = '100%';
  document.getElementById('ptext').textContent = items.length + ' / ' + items.length;
  document.getElementById('done-area').style.display = 'block';
  document.getElementById('done-area').innerHTML = `
    <div class="done">
      <h2>✅ Evaluation Complete!</h2>
      <p style="color:#aaa;margin-bottom:20px">All ${{items.length}} responses scored.</p>
      <button class="btn btn-export" onclick="exportCSV()">📥 Export Scores (CSV)</button>
      <p style="color:#666;margin-top:12px;font-size:12px">
        Save the CSV, then run: python benchmarks/level3_benchmark.py analyze
      </p>
    </div>
  `;
}}

function exportCSV() {{
  let csv = 'eval_id,prompt_id,method,accuracy,completeness,actionability,coherence\\n';
  items.forEach(item => {{
    const s = scores[item.eval_id] || {{}};
    csv += `${{item.eval_id}},${{item.prompt_id}},${{item.method}},${{s.Accuracy||''}},${{s.Completeness||''}},${{s.Actionability||''}},${{s.Coherence||''}}\\n`;
  }});
  const blob = new Blob([csv], {{type: 'text/csv'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'human_scores.csv';
  a.click();
}}

render();
</script>
</body>
</html>"""


# =====================================================================
# PHASE 3: STATISTICAL ANALYSIS
# =====================================================================

def phase_analyze() -> None:
    """Analyze human scores with statistical tests."""
    if not RESPONSES_FILE.exists():
        print("ERROR: Run 'generate' first.")
        sys.exit(1)

    # Load responses for automated metrics
    records = json.loads(RESPONSES_FILE.read_text())

    # Load human scores
    scores_path = BENCH_DIR / "human_scores.csv"
    if not scores_path.exists():
        print(f"ERROR: Human scores CSV not found at {scores_path}")
        print("Complete the blind evaluation first, then save the CSV to this location.")
        sys.exit(1)

    # Parse human scores
    method_scores: dict[str, list[float]] = {"A": [], "B": [], "C": []}
    method_sub: dict[str, dict[str, list[float]]] = {
        "A": {"accuracy": [], "completeness": [], "actionability": [], "coherence": []},
        "B": {"accuracy": [], "completeness": [], "actionability": [], "coherence": []},
        "C": {"accuracy": [], "completeness": [], "actionability": [], "coherence": []},
    }

    with open(scores_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = row["method"]
            try:
                acc = float(row["accuracy"])
                comp = float(row["completeness"])
                act = float(row["actionability"])
                coh = float(row["coherence"])
            except (ValueError, KeyError):
                continue
            overall = (acc + comp + act + coh) / 4
            method_scores[method].append(overall)
            method_sub[method]["accuracy"].append(acc)
            method_sub[method]["completeness"].append(comp)
            method_sub[method]["actionability"].append(act)
            method_sub[method]["coherence"].append(coh)

    if not method_scores["A"] or not method_scores["B"] or not method_scores["C"]:
        print("ERROR: Not enough scores. Need scores for all 3 methods (A=Original, B=Dead Token, C=CAPE).")
        sys.exit(1)

    # Method labels
    labels = {"A": "Original", "B": "Dead Tokens", "C": "CAPE"}

    print("=" * 60)
    print("PHASE 3: STATISTICAL ANALYSIS")
    print("=" * 60)

    # --- Human Quality Scores ---
    print(f"\n📊 Human Quality Scores (1-10):")
    print(f"{'Method':<14} {'Mean':>6} {'StdDev':>8} {'Median':>8} {'N':>5}")
    print("-" * 44)
    for m in ["A", "B", "C"]:
        s = method_scores[m]
        print(f"{labels[m]:<14} {statistics.mean(s):>6.2f} {statistics.stdev(s) if len(s)>1 else 0:>8.2f} "
              f"{statistics.median(s):>8.2f} {len(s):>5}")

    # Sub-scores
    print(f"\n📊 Sub-Score Breakdown:")
    print(f"{'Metric':<16} {'Original':>9} {'Dead Token':>11} {'CAPE':>9}")
    print("-" * 48)
    for dim in ["accuracy", "completeness", "actionability", "coherence"]:
        a = statistics.mean(method_sub["A"][dim])
        b = statistics.mean(method_sub["B"][dim])
        c = statistics.mean(method_sub["C"][dim])
        print(f"{dim.capitalize():<16} {a:>9.2f} {b:>11.2f} {c:>9.2f}")

    # --- Wilcoxon Signed-Rank Test ---
    print(f"\n📐 Statistical Significance (Wilcoxon Signed-Rank Test):")
    n_pairs = min(len(method_scores["B"]), len(method_scores["C"]))

    # CAPE vs Dead Tokens
    w_stat, p_val = _wilcoxon_test(method_scores["C"][:n_pairs], method_scores["B"][:n_pairs])
    sig = "✅ YES" if p_val < 0.05 else "❌ NO"
    print(f"  CAPE vs Dead Tokens: W={w_stat:.1f}, p={p_val:.4f} — Significant: {sig}")

    # CAPE vs Original
    n2 = min(len(method_scores["C"]), len(method_scores["A"]))
    w2, p2 = _wilcoxon_test(method_scores["C"][:n2], method_scores["A"][:n2])
    sig2 = "✅ YES" if p2 < 0.05 else "❌ NO"
    print(f"  CAPE vs Original:   W={w2:.1f}, p={p2:.4f} — Significant: {sig2}")

    # --- Automated Metrics ---
    print(f"\n📊 Automated Metrics (from Phase 1):")
    sim_dead = [r["sim_dead_token"] for r in records]
    sim_cape = [r["sim_cape"] for r in records]
    leak_orig = sum(1 for r in records if r["leak_original"]) / len(records) * 100
    leak_dead = sum(1 for r in records if r["leak_dead_token"]) / len(records) * 100
    leak_cape = sum(1 for r in records if r["leak_cape"]) / len(records) * 100

    print(f"{'Method':<14} {'Semantic Sim':>12} {'PII Leakage':>12}")
    print("-" * 40)
    print(f"{'Original':<14} {'1.000':>12} {leak_orig:>10.0f}%")
    print(f"{'Dead Tokens':<14} {statistics.mean(sim_dead):>12.3f} {leak_dead:>10.0f}%")
    print(f"{'CAPE':<14} {statistics.mean(sim_cape):>12.3f} {leak_cape:>10.0f}%")

    # --- Combined Results Table ---
    avg_a = statistics.mean(method_scores["A"])
    avg_b = statistics.mean(method_scores["B"])
    avg_c = statistics.mean(method_scores["C"])

    print(f"\n{'='*60}")
    print(f"THE TABLE")
    print(f"{'='*60}")
    print(f"{'Method':<14} {'Human Score':>12} {'Semantic Sim':>13} {'PII Leakage':>12}")
    print("-" * 54)
    print(f"{'Original':<14} {avg_a:>12.1f} {'1.000':>13} {leak_orig:>10.0f}%")
    print(f"{'Dead Tokens':<14} {avg_b:>12.1f} {statistics.mean(sim_dead):>13.3f} {leak_dead:>10.0f}%")
    print(f"{'CAPE':<14} {avg_c:>12.1f} {statistics.mean(sim_cape):>13.3f} {leak_cape:>10.0f}%")
    print(f"{'='*60}")

    cape_pres = (avg_c / avg_a) * 100
    dt_pres = (avg_b / avg_a) * 100
    print(f"\nCAPE preserves {cape_pres:.0f}% of response quality (human-judged)")
    print(f"Dead tokens preserve {dt_pres:.0f}% of response quality")
    print(f"CAPE advantage: +{cape_pres - dt_pres:.0f} percentage points")

    # Save results
    output = {
        "human_scores": {
            "original": round(avg_a, 2), "dead_tokens": round(avg_b, 2), "cape": round(avg_c, 2),
        },
        "semantic_similarity": {
            "dead_tokens": round(statistics.mean(sim_dead), 3),
            "cape": round(statistics.mean(sim_cape), 3),
        },
        "pii_leakage_pct": {
            "original": round(leak_orig, 1), "dead_tokens": round(leak_dead, 1), "cape": round(leak_cape, 1),
        },
        "statistical_tests": {
            "cape_vs_dead_tokens": {"W": round(w_stat, 2), "p": round(p_val, 4), "significant": p_val < 0.05},
            "cape_vs_original": {"W": round(w2, 2), "p": round(p2, 4), "significant": p2 < 0.05},
        },
        "quality_preservation": {"cape": round(cape_pres, 1), "dead_tokens": round(dt_pres, 1)},
    }
    RESULTS_FILE.write_text(json.dumps(output, indent=2))
    print(f"\n📁 Results saved to {RESULTS_FILE}")


def _wilcoxon_test(x: list[float], y: list[float]) -> tuple[float, float]:
    """
    Wilcoxon signed-rank test (pure Python, no scipy needed).
    Tests whether two paired samples have the same distribution.
    Returns (W_statistic, approximate_p_value).
    """
    diffs = [a - b for a, b in zip(x, y) if a != b]
    if not diffs:
        return 0.0, 1.0

    n = len(diffs)
    abs_diffs = [(abs(d), i) for i, d in enumerate(diffs)]
    abs_diffs.sort()

    # Assign ranks
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and abs_diffs[j][0] == abs_diffs[i][0]:
            j += 1
        avg_rank = (i + j + 1) / 2  # average rank for ties
        for k in range(i, j):
            ranks[abs_diffs[k][1]] = avg_rank
        i = j

    # Sum positive and negative ranks
    w_plus = sum(ranks[i] for i in range(n) if diffs[i] > 0)
    w_minus = sum(ranks[i] for i in range(n) if diffs[i] < 0)
    W = min(w_plus, w_minus)

    # Normal approximation for p-value (n >= 10)
    if n < 10:
        # For small samples, use conservative estimate
        return W, 0.5

    mean_w = n * (n + 1) / 4
    std_w = (n * (n + 1) * (2 * n + 1) / 24) ** 0.5

    if std_w == 0:
        return W, 1.0

    z = (W - mean_w) / std_w
    # Two-tailed p-value from z using error function approximation
    p = 2 * (1 - _norm_cdf(abs(z)))

    return W, p


def _norm_cdf(x: float) -> float:
    """Approximate standard normal CDF."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CAPE Level 3 Benchmark")
    sub = parser.add_subparsers(dest="command")

    gen = sub.add_parser("generate", help="Phase 1: Generate LLM responses")
    gen.add_argument("--count", type=int, default=30, help="Prompts (default: 30)")

    sub.add_parser("evaluate", help="Phase 2: Open blind evaluation page")
    sub.add_parser("analyze", help="Phase 3: Statistical analysis")

    args = parser.parse_args()

    if args.command == "generate":
        phase_generate(args.count)
    elif args.command == "evaluate":
        phase_evaluate()
    elif args.command == "analyze":
        phase_analyze()
    else:
        parser.print_help()
