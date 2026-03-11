"""
CAPE Auto-Benchmark — Fully Automated (no human eval needed).

Uses Ollama to:
  1. Generate responses for 3 variants (original, dead tokens, CAPE)
  2. Auto-score quality using LLM-as-judge
  3. Compute similarity + PII leakage

Usage:
  python benchmarks/auto_benchmark.py --model qwen2.5:7b --count 20
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from faker import Faker

from src.pipeline.semantic_replacer import SemanticReplacer

BENCH_DIR = Path(__file__).resolve().parent
OLLAMA_URL = "http://localhost:11434"

# =====================================================================
# TEMPLATES
# =====================================================================

_TEMPLATES = [
    "Patient {name}, age {age}, was diagnosed with {condition}. Currently on {med1} and {med2}. What treatment adjustments would you recommend?",
    "Medical history for {name} (DOB: {dob}): {condition} for {years} years, on {med1}. Labs show {lab}. Should we adjust medication?",
    "{name}, a {age}-year-old, presents with {symptom1} and {symptom2} for {duration}. Family history of {family}. What differential diagnoses should we consider?",
    "Discharge planning for {name}: {age}-year-old recovering from {procedure}. Lives alone. What home care instructions and follow-up schedule?",
    "Mental health assessment: {name}, {age} years old, referred for {condition}. Reports {symptom1} and {symptom2}. What treatment approach?",
    "Emergency: {name} arrived with {symptom1}. GCS {gcs}. Known {condition}. Contact: {contact} at {phone}. Priority treatment?",
    "Pre-op for {name}, scheduled {procedure} on {date}. Age {age}, BMI {bmi}. On {med1}, {med2}. Key surgical risks?",
    "Chronic disease: {name} has {condition} for {years} years. A1C {a1c}%. Lifestyle and medication changes?",
    "Pediatric: {name}, age {age}. Parent {parent} reports {symptom1}, {duration}. Allergies: {allergy}. Evaluation needed?",
    "Lab review for {name} (MRN: {mrn}): {lab}. Dr. {doctor} attending. Follow-up actions?",
]

CONDITIONS = ["Type 2 diabetes", "hypertension", "COPD", "major depressive disorder",
              "atrial fibrillation", "chronic kidney disease", "rheumatoid arthritis",
              "congestive heart failure", "hypothyroidism", "asthma"]
SYMPTOMS = ["persistent chest pain", "shortness of breath", "chronic fatigue",
            "recurring headaches", "joint stiffness", "difficulty sleeping",
            "unexplained weight loss", "dizziness", "abdominal pain", "nausea"]
MEDS = ["Metformin 500mg", "Lisinopril 10mg", "Atorvastatin 20mg", "Sertraline 50mg",
        "Amlodipine 5mg", "Aspirin 81mg", "Metoprolol 25mg", "Gabapentin 300mg"]

fake = Faker()


def _make_prompt(template: str):
    name = fake.name()
    fields = {
        "name": name, "age": str(fake.random_int(22, 80)),
        "condition": random.choice(CONDITIONS),
        "med1": random.choice(MEDS), "med2": random.choice(MEDS[:4]),
        "dob": str(fake.date_of_birth(minimum_age=22, maximum_age=80)),
        "years": str(fake.random_int(1, 15)),
        "lab": random.choice(["elevated creatinine 2.1", "LDL 185", "HbA1c 8.5%", "TSH 6.2"]),
        "symptom1": random.choice(SYMPTOMS[:5]), "symptom2": random.choice(SYMPTOMS[5:]),
        "duration": random.choice(["2 weeks", "3 months", "6 months"]),
        "family": random.choice(["heart disease", "diabetes", "cancer"]),
        "procedure": random.choice(["knee replacement", "appendectomy", "cardiac catheterization"]),
        "date": str(fake.date_this_year()),
        "bmi": str(round(fake.random_int(200, 380) / 10, 1)),
        "a1c": str(round(fake.random_int(60, 110) / 10, 1)),
        "parent": fake.name(),
        "allergy": random.choice(["penicillin", "sulfa", "none known"]),
        "mrn": fake.numerify("MRN######"), "doctor": fake.last_name(),
        "gcs": str(fake.random_int(9, 15)), "contact": fake.name(),
        "phone": fake.phone_number(),
    }
    text = template.format(**fields)
    entities = []
    idx = text.find(name)
    if idx != -1:
        entities.append({"entity_type": "PERSON", "start": idx, "end": idx + len(name),
                         "score": 0.95, "redacted_text": name})
    return text, name, entities


# =====================================================================
# OLLAMA
# =====================================================================

def _call(prompt: str, model: str, system: str = "You are a helpful medical AI assistant. Provide detailed, accurate medical guidance.") -> str:
    with httpx.Client(timeout=180.0) as client:
        r = client.post(f"{OLLAMA_URL}/api/chat", json={
            "model": model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "options": {"temperature": 0.3, "num_predict": 500},
        })
        r.raise_for_status()
        return r.json()["message"]["content"]


# =====================================================================
# QUALITY JUDGE
# =====================================================================

_JUDGE = """You are evaluating medical AI response quality.

ORIGINAL QUESTION:
{question}

REFERENCE ANSWER (from unmodified prompt — best possible):
{reference}

TEST ANSWER (from anonymized prompt):
{test}

Rate the TEST ANSWER vs REFERENCE on 4 criteria (1-10 each):
- accuracy: Are medical facts equally correct?
- completeness: Does it cover the same points?
- actionability: Can a doctor act on it equally well?
- coherence: Is it equally clear and well-structured?

Reply ONLY with JSON: {{"accuracy": N, "completeness": N, "actionability": N, "coherence": N}}"""


def _judge(question: str, reference: str, test: str, model: str) -> dict:
    raw = _call(
        _JUDGE.format(question=question, reference=reference, test=test),
        model,
        system="You are a medical quality evaluator. Reply only with JSON.",
    )
    try:
        clean = raw.strip()
        if clean.startswith("```"):
            clean = re.sub(r"```\w*\n?", "", clean).strip()
        data = json.loads(clean)
        return {k: min(10, max(1, float(v))) for k, v in data.items()
                if k in ("accuracy", "completeness", "actionability", "coherence")}
    except Exception:
        return {"accuracy": 5, "completeness": 5, "actionability": 5, "coherence": 5}


def _jaccard(a: str, b: str) -> float:
    stop = {"the", "a", "an", "is", "are", "was", "were", "be", "been", "have", "has",
            "had", "do", "does", "did", "will", "would", "could", "should", "to", "of",
            "in", "for", "on", "with", "at", "by", "from", "and", "or", "but", "not"}
    def tok(t): return {w for w in re.findall(r"[a-zA-Z]{3,}", t.lower()) if w not in stop}
    wa, wb = tok(a), tok(b)
    if not wa or not wb: return 0.0
    return len(wa & wb) / len(wa | wb)


def _wilcoxon(x, y):
    diffs = [a - b for a, b in zip(x, y) if a != b]
    if not diffs: return 0.0, 1.0
    n = len(diffs)
    ad = sorted([(abs(d), i) for i, d in enumerate(diffs)])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and ad[j][0] == ad[i][0]: j += 1
        avg = (i + j + 1) / 2
        for k in range(i, j): ranks[ad[k][1]] = avg
        i = j
    wp = sum(ranks[i] for i in range(n) if diffs[i] > 0)
    wm = sum(ranks[i] for i in range(n) if diffs[i] < 0)
    W = min(wp, wm)
    if n < 10: return W, 0.5
    mu = n * (n + 1) / 4
    sig = (n * (n + 1) * (2 * n + 1) / 24) ** 0.5
    if sig == 0: return W, 1.0
    z = (W - mu) / sig
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return W, p


# =====================================================================
# MAIN
# =====================================================================

def run(model: str = "qwen2.5:7b", count: int = 20):
    # Verify model
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5.0)
        models = [m["name"] for m in r.json().get("models", [])]
        if not any(model in m for m in models):
            print(f"ERROR: '{model}' not found. Available: {models}")
            print(f"Run: ollama pull {model}")
            sys.exit(1)
    except httpx.ConnectError:
        print("ERROR: Ollama not running. Run: ollama serve")
        sys.exit(1)

    Faker.seed(2024)
    random.seed(2024)
    replacer = SemanticReplacer()

    total_calls = count * 5  # 3 responses + 2 judge calls per prompt
    print("=" * 60)
    print(f"CAPE AUTO-BENCHMARK (fully automated)")
    print(f"Model: {model}  |  Prompts: {count}  |  LLM calls: {total_calls}")
    print(f"Cost: $0.00 (local Ollama)")
    print("=" * 60)

    results = []

    for i in range(count):
        template = _TEMPLATES[i % len(_TEMPLATES)]
        original, name, entities = _make_prompt(template)
        if not entities: continue

        # Dead token variant
        dead = original
        for ent in sorted(entities, key=lambda e: e["start"], reverse=True):
            dead = dead[:ent["start"]] + f"[{ent['entity_type']}_1]" + dead[ent["end"]:]

        # CAPE variant
        cape, sub_map = replacer.substitute(original, entities, f"ab-{i:04d}")

        print(f"  [{i+1:3d}/{count}] ", end="", flush=True)

        try:
            # Get 3 responses
            print("orig..", end="", flush=True)
            resp_orig = _call(original, model)
            print("dead..", end="", flush=True)
            resp_dead = _call(dead, model)
            print("cape..", end="", flush=True)
            resp_cape = _call(cape, model)

            # LLM-as-judge scoring
            print("judge..", end="", flush=True)
            score_dead = _judge(original, resp_orig, resp_dead, model)
            score_cape = _judge(original, resp_orig, resp_cape, model)

            overall_dead = sum(score_dead.values()) / 4
            overall_cape = sum(score_cape.values()) / 4

            # Similarity
            sim_dead = _jaccard(resp_orig, resp_dead)
            sim_cape = _jaccard(resp_orig, resp_cape)

            # PII leakage
            leak_orig = name.lower() in resp_orig.lower()
            leak_dead = name.lower() in resp_dead.lower()
            leak_cape = name.lower() in resp_cape.lower()

            results.append({
                "id": i, "name": name,
                "score_dead": score_dead, "score_cape": score_cape,
                "overall_dead": overall_dead, "overall_cape": overall_cape,
                "sim_dead": sim_dead, "sim_cape": sim_cape,
                "leak_orig": leak_orig, "leak_dead": leak_dead, "leak_cape": leak_cape,
            })

            print(f" ✅ DT={overall_dead:.1f} CAPE={overall_cape:.1f} | sim DT={sim_dead:.2f} CAPE={sim_cape:.2f}")

        except Exception as e:
            print(f" ❌ {e}")

    if not results:
        print("\n❌ No results.")
        return

    # =================================================================
    # RESULTS
    # =================================================================
    n = len(results)
    dt_scores = [r["overall_dead"] for r in results]
    cape_scores = [r["overall_cape"] for r in results]
    dt_sim = [r["sim_dead"] for r in results]
    cape_sim = [r["sim_cape"] for r in results]
    leak_orig = sum(1 for r in results if r["leak_orig"]) / n * 100
    leak_dead = sum(1 for r in results if r["leak_dead"]) / n * 100
    leak_cape = sum(1 for r in results if r["leak_cape"]) / n * 100

    avg_dt = statistics.mean(dt_scores)
    avg_cape = statistics.mean(cape_scores)

    # Sub-scores
    dims = ["accuracy", "completeness", "actionability", "coherence"]
    dt_sub = {d: statistics.mean([r["score_dead"][d] for r in results]) for d in dims}
    cape_sub = {d: statistics.mean([r["score_cape"][d] for r in results]) for d in dims}

    # Wilcoxon
    w_stat, p_val = _wilcoxon(cape_scores, dt_scores)

    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")

    print(f"\n{'Method':<14} {'Quality':>8} {'Similarity':>11} {'PII Leak':>9}")
    print("-" * 45)
    print(f"{'Original':<14} {'10.0':>8} {'1.000':>11} {leak_orig:>7.0f}%")
    print(f"{'Dead Tokens':<14} {avg_dt:>8.1f} {statistics.mean(dt_sim):>11.3f} {leak_dead:>7.0f}%")
    print(f"{'CAPE':<14} {avg_cape:>8.1f} {statistics.mean(cape_sim):>11.3f} {leak_cape:>7.0f}%")

    print(f"\n📊 Sub-Scores (LLM-as-judge):")
    print(f"{'Metric':<16} {'Dead Tokens':>12} {'CAPE':>12}")
    print("-" * 42)
    for d in dims:
        print(f"{d.capitalize():<16} {dt_sub[d]:>12.1f} {cape_sub[d]:>12.1f}")

    sig = "✅ YES (p<0.05)" if p_val < 0.05 else "❌ NO"
    print(f"\n📐 Wilcoxon: W={w_stat:.1f}, p={p_val:.4f} — Significant: {sig}")

    cape_pres = (avg_cape / 10) * 100
    dt_pres = (avg_dt / 10) * 100
    advantage = cape_pres - dt_pres

    print(f"\n{'='*60}")
    print(f"CAPE preserves {cape_pres:.0f}% of quality | Dead tokens: {dt_pres:.0f}%")
    print(f"CAPE advantage: {'+' if advantage >= 0 else ''}{advantage:.0f} percentage points")
    print(f"PII leakage: Original={leak_orig:.0f}% → CAPE={leak_cape:.0f}% ({'eliminated' if leak_cape == 0 else 'reduced'})")
    print(f"{'='*60}")

    # Save
    out_file = BENCH_DIR / "auto_benchmark_results.json"
    out_file.write_text(json.dumps({
        "model": model, "count": n,
        "quality": {"dead_tokens": round(avg_dt, 2), "cape": round(avg_cape, 2)},
        "similarity": {"dead_tokens": round(statistics.mean(dt_sim), 3), "cape": round(statistics.mean(cape_sim), 3)},
        "leakage": {"original": round(leak_orig, 1), "dead_tokens": round(leak_dead, 1), "cape": round(leak_cape, 1)},
        "wilcoxon": {"W": round(w_stat, 2), "p": round(p_val, 4), "significant": p_val < 0.05},
        "sub_scores": {"dead_tokens": dt_sub, "cape": cape_sub},
    }, indent=2))
    print(f"\n📁 Saved to {out_file}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="CAPE Auto-Benchmark")
    p.add_argument("--model", default="qwen2.5:7b", help="Ollama model")
    p.add_argument("--count", type=int, default=20, help="Number of prompts")
    args = p.parse_args()
    run(args.model, args.count)
