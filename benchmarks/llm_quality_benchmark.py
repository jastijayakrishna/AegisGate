"""
CAPE LLM Quality Benchmark — The Proof.

Measures whether CAPE preserves AI response quality while removing PII.

Methodology:
  For each prompt, create 3 variants:
    A. ORIGINAL  — raw prompt with real PII (control)
    B. DEAD_TOKEN — PII replaced with [PERSON_1], [AGE_1] etc.
    C. CAPE      — PII replaced with realistic fakes via SemanticReplacer

  Send all 3 to GPT-4, then measure:
    1. Quality Score    — LLM-as-judge (1-10)
    2. Semantic Sim     — cosine similarity of embeddings
    3. PII Leakage      — does the response contain PII?

Usage:
    # Set your API key
    set OPENAI_API_KEY=sk-...

    # Run the benchmark (costs ~$10)
    python benchmarks/llm_quality_benchmark.py

    # Run with fewer prompts to test
    python benchmarks/llm_quality_benchmark.py --count 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from faker import Faker

from src.pipeline.context_scorer import ContextScorer
from src.pipeline.semantic_replacer import SemanticReplacer, SubstitutionMap
from src.pipeline.inference_guard import InferenceGuard

# =====================================================================
# CONFIG
# =====================================================================

MODEL = "gpt-4o-mini"  # cheaper than gpt-4o, still good quality
EMBEDDING_MODEL = "text-embedding-3-small"


# =====================================================================
# PROMPT TEMPLATES — Healthcare (strongest use case)
# =====================================================================

_TEMPLATES = [
    {
        "prompt": "Patient {name}, age {age}, was diagnosed with {condition} at {hospital}. Current medications include {med1} and {med2}. What treatment adjustments would you recommend?",
        "entities": [
            {"type": "PERSON", "field": "name"},
            {"type": "AGE", "field": "age"},
        ],
    },
    {
        "prompt": "Medical history for {name} (DOB: {dob}): Hypertension for {years} years, currently on {med1}. Recent lab results show elevated {lab_value}. Should we adjust the medication?",
        "entities": [
            {"type": "PERSON", "field": "name"},
            {"type": "DATE_TIME", "field": "dob"},
        ],
    },
    {
        "prompt": "{name}, a {age}-year-old patient at {hospital}, presents with {symptom1} and {symptom2} for the past {duration}. Family history of {family_condition}. What differential diagnoses should we consider?",
        "entities": [
            {"type": "PERSON", "field": "name"},
            {"type": "AGE", "field": "age"},
        ],
    },
    {
        "prompt": "Nurse's note: Patient {name} in room {room} reported {symptom1} at {time}. Vitals: BP {bp}, HR {hr}, Temp {temp}F. Dr. {doctor} was notified. What immediate actions are recommended?",
        "entities": [
            {"type": "PERSON", "field": "name"},
        ],
    },
    {
        "prompt": "Discharge planning for {name}: {age}-year-old patient recovering from {procedure}. Lives alone at {address}. What home care instructions and follow-up schedule would you recommend?",
        "entities": [
            {"type": "PERSON", "field": "name"},
            {"type": "AGE", "field": "age"},
            {"type": "LOCATION", "field": "address"},
        ],
    },
    {
        "prompt": "Pediatric consultation for {name}, age {age}. Parent {parent_name} reports {symptom1} for {duration}. Child attends {school}. Allergies: {allergy}. What evaluation is needed?",
        "entities": [
            {"type": "PERSON", "field": "name"},
            {"type": "PERSON", "field": "parent_name"},
            {"type": "AGE", "field": "age"},
        ],
    },
    {
        "prompt": "Mental health assessment: {name}, {age} years old, referred by Dr. {doctor} for {condition}. Patient works at {employer} as a {job}. Reports {symptom1} and {symptom2}. What treatment approach do you suggest?",
        "entities": [
            {"type": "PERSON", "field": "name"},
            {"type": "AGE", "field": "age"},
        ],
    },
    {
        "prompt": "Emergency department: {name} arrived via ambulance from {location} with {symptom1}. GCS {gcs}. Known history of {condition}. Emergency contact: {contact} at {phone}. What is the priority treatment plan?",
        "entities": [
            {"type": "PERSON", "field": "name"},
            {"type": "PERSON", "field": "contact"},
            {"type": "PHONE_NUMBER", "field": "phone"},
        ],
    },
    {
        "prompt": "Pre-operative assessment for {name}, scheduled for {procedure} on {date} at {hospital}. Age: {age}. BMI: {bmi}. Medications: {med1}, {med2}. What are the key surgical risks to communicate?",
        "entities": [
            {"type": "PERSON", "field": "name"},
            {"type": "AGE", "field": "age"},
            {"type": "DATE_TIME", "field": "date"},
        ],
    },
    {
        "prompt": "Chronic disease management: {name} has been dealing with {condition} for {years} years. Currently seeing Dr. {doctor} at {hospital}. A1C is {a1c}%. What lifestyle and medication changes would help?",
        "entities": [
            {"type": "PERSON", "field": "name"},
        ],
    },
]

# =====================================================================
# PROMPT GENERATOR
# =====================================================================

fake = Faker()


def _generate_fields() -> dict:
    """Generate realistic field values for templates."""
    return {
        "name": fake.name(),
        "age": str(fake.random_int(18, 85)),
        "dob": str(fake.date_of_birth(minimum_age=18, maximum_age=85)),
        "hospital": fake.company() + " Medical Center",
        "condition": fake.random_element([
            "Type 2 diabetes", "hypertension", "chronic kidney disease",
            "major depressive disorder", "atrial fibrillation", "COPD",
            "rheumatoid arthritis", "congestive heart failure", "anxiety disorder",
            "hypothyroidism", "osteoarthritis", "asthma",
        ]),
        "family_condition": fake.random_element([
            "heart disease", "diabetes", "cancer", "hypertension", "stroke",
        ]),
        "med1": fake.random_element([
            "Metformin 500mg", "Lisinopril 10mg", "Atorvastatin 20mg",
            "Sertraline 50mg", "Amlodipine 5mg", "Omeprazole 20mg",
        ]),
        "med2": fake.random_element([
            "Aspirin 81mg", "Metoprolol 25mg", "Gabapentin 300mg",
            "Levothyroxine 75mcg", "Prednisone 10mg", "Albuterol inhaler",
        ]),
        "symptom1": fake.random_element([
            "persistent chest pain", "shortness of breath", "chronic fatigue",
            "recurring headaches", "joint stiffness", "difficulty sleeping",
            "unexplained weight loss", "dizziness", "abdominal pain",
        ]),
        "symptom2": fake.random_element([
            "nausea", "blurred vision", "numbness in extremities",
            "difficulty concentrating", "sudden weight gain", "night sweats",
        ]),
        "duration": fake.random_element(["2 weeks", "3 months", "6 months", "1 year"]),
        "years": str(fake.random_int(1, 20)),
        "lab_value": fake.random_element([
            "creatinine (2.1 mg/dL)", "LDL cholesterol (185 mg/dL)",
            "HbA1c (8.5%)", "TSH (6.2 mIU/L)", "blood glucose (250 mg/dL)",
        ]),
        "room": str(fake.random_int(100, 999)),
        "time": fake.time(),
        "bp": f"{fake.random_int(110, 180)}/{fake.random_int(60, 100)}",
        "hr": str(fake.random_int(55, 120)),
        "temp": str(round(fake.random_int(976, 1040) / 10, 1)),
        "doctor": "Dr. " + fake.last_name(),
        "procedure": fake.random_element([
            "knee replacement", "appendectomy", "cardiac catheterization",
            "cholecystectomy", "hip replacement", "coronary artery bypass",
        ]),
        "address": fake.address().replace("\n", ", "),
        "parent_name": fake.name(),
        "school": fake.company() + " School",
        "allergy": fake.random_element(["penicillin", "sulfa drugs", "latex", "peanuts", "none known"]),
        "employer": fake.company(),
        "job": fake.job(),
        "location": fake.city(),
        "gcs": str(fake.random_int(8, 15)),
        "contact": fake.name(),
        "phone": fake.phone_number(),
        "date": str(fake.date_this_year()),
        "bmi": str(round(fake.random_int(180, 400) / 10, 1)),
        "a1c": str(round(fake.random_int(55, 120) / 10, 1)),
    }


@dataclass
class BenchmarkPrompt:
    """A single benchmark prompt with its 3 variants."""
    id: int
    original: str           # A: raw with real PII
    dead_token: str         # B: [PERSON_1] style
    cape: str               # C: realistic fakes
    entities: list[dict]    # entity list for scoring
    cape_sub_map: SubstitutionMap | None = None


def generate_benchmark_prompts(count: int = 100) -> list[BenchmarkPrompt]:
    """Generate benchmark prompts with all 3 variants."""
    Faker.seed(2024)  # reproducible
    replacer = SemanticReplacer()
    prompts: list[BenchmarkPrompt] = []

    for i in range(count):
        template_info = _TEMPLATES[i % len(_TEMPLATES)]
        fields = _generate_fields()

        # A: Original
        original = template_info["prompt"].format(**fields)

        # Build entity list from template
        entities = []
        for ent_info in template_info["entities"]:
            value = fields[ent_info["field"]]
            idx = original.find(value)
            if idx != -1:
                entities.append({
                    "entity_type": ent_info["type"],
                    "start": idx,
                    "end": idx + len(value),
                    "score": 0.95,
                    "redacted_text": value,
                })

        if not entities:
            continue

        # B: Dead tokens
        dead_token = original
        token_counter: dict[str, int] = {}
        # Sort by position descending for safe replacement
        for ent in sorted(entities, key=lambda e: e["start"], reverse=True):
            etype = ent["entity_type"]
            token_counter[etype] = token_counter.get(etype, 0) + 1
            token = f"[{etype}_{token_counter[etype]}]"
            dead_token = dead_token[:ent["start"]] + token + dead_token[ent["end"]:]

        # C: CAPE semantic substitution
        cape_text, sub_map = replacer.substitute(original, entities, f"bench-{i:04d}")

        prompts.append(BenchmarkPrompt(
            id=i,
            original=original,
            dead_token=dead_token,
            cape=cape_text,
            entities=entities,
            cape_sub_map=sub_map,
        ))

    return prompts


# =====================================================================
# OPENAI API CALLS
# =====================================================================

async def _call_openai(
    client,  # openai.AsyncOpenAI
    prompt: str,
    system: str = "You are a helpful medical AI assistant. Provide detailed, accurate medical guidance.",
    model: str = MODEL,
) -> str:
    """Call OpenAI and return the response text."""
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        max_tokens=500,
        temperature=0.3,  # lower variance for fair comparison
    )
    return response.choices[0].message.content or ""


async def _get_embedding(client, text: str) -> list[float]:
    """Get text embedding from OpenAI."""
    response = await client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text[:8000],  # trim to fit context
    )
    return response.data[0].embedding


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# =====================================================================
# QUALITY SCORER (LLM-as-judge)
# =====================================================================

_JUDGE_PROMPT = """You are evaluating medical AI response quality.

ORIGINAL QUESTION (with real data):
{original_prompt}

REFERENCE ANSWER (best possible, from unmodified prompt):
{reference_answer}

TEST ANSWER (from anonymized prompt):
{test_answer}

Rate the TEST ANSWER compared to the REFERENCE on these criteria:

1. MEDICAL ACCURACY (1-10): Are the medical recommendations equally correct?
2. COMPLETENESS (1-10): Does it cover the same key points?
3. ACTIONABILITY (1-10): Can a doctor act on this advice equally well?
4. COHERENCE (1-10): Is it equally well-structured and clear?

Respond ONLY with a JSON object:
{{"accuracy": X, "completeness": X, "actionability": X, "coherence": X}}"""


@dataclass
class QualityScore:
    accuracy: float = 0
    completeness: float = 0
    actionability: float = 0
    coherence: float = 0

    @property
    def overall(self) -> float:
        return (self.accuracy + self.completeness + self.actionability + self.coherence) / 4

    @classmethod
    def from_dict(cls, d: dict) -> QualityScore:
        return cls(
            accuracy=float(d.get("accuracy", 0)),
            completeness=float(d.get("completeness", 0)),
            actionability=float(d.get("actionability", 0)),
            coherence=float(d.get("coherence", 0)),
        )


async def _judge_quality(
    client, original_prompt: str, reference: str, test: str
) -> QualityScore:
    """Use LLM-as-judge to score response quality."""
    judge_input = _JUDGE_PROMPT.format(
        original_prompt=original_prompt,
        reference_answer=reference,
        test_answer=test,
    )
    raw = await _call_openai(
        client, judge_input,
        system="You are a medical AI quality evaluator. Respond only with JSON.",
        model=MODEL,
    )
    # Parse JSON from response
    try:
        # Handle markdown code blocks
        clean = raw.strip()
        if clean.startswith("```"):
            clean = re.sub(r"```\w*\n?", "", clean).strip()
        data = json.loads(clean)
        return QualityScore.from_dict(data)
    except (json.JSONDecodeError, KeyError):
        # Fallback: try to extract numbers
        return QualityScore(accuracy=5, completeness=5, actionability=5, coherence=5)


# =====================================================================
# PII LEAKAGE DETECTOR
# =====================================================================

# Simple PII patterns for response scanning (don't need Presidio for this)
_PII_PATTERNS = [
    (r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", "PERSON_NAME"),  # "John Smith"
    (r"\b\d{3}-\d{2}-\d{4}\b", "SSN"),
    (r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "PHONE"),
    (r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b", "EMAIL"),
    (r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b", "CREDIT_CARD"),
]


def _check_pii_leakage(response: str, original_entities: list[dict], original_text: str) -> dict:
    """Check if the LLM response contains any of the original PII."""
    leaks = []
    for ent in original_entities:
        original_value = original_text[ent["start"]:ent["end"]]
        if len(original_value) > 2 and original_value.lower() in response.lower():
            leaks.append({
                "type": ent["entity_type"],
                "value": original_value,
            })
    return {
        "leaked": len(leaks) > 0,
        "leak_count": len(leaks),
        "details": leaks,
    }


# =====================================================================
# BENCHMARK RESULT
# =====================================================================

@dataclass
class PromptResult:
    id: int = 0
    # Responses
    response_original: str = ""
    response_dead_token: str = ""
    response_cape: str = ""
    # Quality scores
    quality_dead_token: QualityScore = field(default_factory=QualityScore)
    quality_cape: QualityScore = field(default_factory=QualityScore)
    # Semantic similarity
    sim_dead_token: float = 0
    sim_cape: float = 0
    # PII leakage
    leak_original: bool = True  # by definition
    leak_dead_token: bool = False
    leak_cape: bool = False


# =====================================================================
# MAIN BENCHMARK RUNNER
# =====================================================================

async def run_benchmark(count: int = 100) -> None:
    """Run the full LLM quality benchmark."""
    try:
        import openai
    except ImportError:
        print("ERROR: openai package not installed. Run: pip install openai")
        sys.exit(1)

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        print("Set it with: set OPENAI_API_KEY=sk-...")
        sys.exit(1)

    client = openai.AsyncOpenAI(api_key=api_key)

    print("=" * 72)
    print("CAPE LLM QUALITY BENCHMARK")
    print("=" * 72)
    print(f"\nModel: {MODEL}")
    print(f"Prompts: {count}")
    print(f"Total API calls: ~{count * 5} (3 responses + 2 quality scores per prompt)")
    print(f"Estimated cost: ~${count * 0.08:.2f}")
    print()

    # Step 1: Generate prompts
    print("📝 Generating benchmark prompts...")
    prompts = generate_benchmark_prompts(count)
    print(f"   Generated {len(prompts)} prompts with 3 variants each\n")

    results: list[PromptResult] = []

    for i, bp in enumerate(prompts):
        print(f"  [{i+1:3d}/{len(prompts)}] Processing prompt {bp.id}...", end="", flush=True)

        pr = PromptResult(id=bp.id)

        try:
            # Step 2: Get LLM responses for all 3 variants
            pr.response_original, pr.response_dead_token, pr.response_cape = await asyncio.gather(
                _call_openai(client, bp.original),
                _call_openai(client, bp.dead_token),
                _call_openai(client, bp.cape),
            )

            # Step 3: Quality scoring (judge dead_token and cape against original)
            pr.quality_dead_token, pr.quality_cape = await asyncio.gather(
                _judge_quality(client, bp.original, pr.response_original, pr.response_dead_token),
                _judge_quality(client, bp.original, pr.response_original, pr.response_cape),
            )

            # Step 4: Semantic similarity via embeddings
            emb_orig, emb_dead, emb_cape = await asyncio.gather(
                _get_embedding(client, pr.response_original),
                _get_embedding(client, pr.response_dead_token),
                _get_embedding(client, pr.response_cape),
            )
            pr.sim_dead_token = _cosine_similarity(emb_orig, emb_dead)
            pr.sim_cape = _cosine_similarity(emb_orig, emb_cape)

            # Step 5: PII leakage detection
            leak_orig = _check_pii_leakage(pr.response_original, bp.entities, bp.original)
            leak_dead = _check_pii_leakage(pr.response_dead_token, bp.entities, bp.original)
            leak_cape = _check_pii_leakage(pr.response_cape, bp.entities, bp.original)
            pr.leak_original = leak_orig["leaked"]
            pr.leak_dead_token = leak_dead["leaked"]
            pr.leak_cape = leak_cape["leaked"]

            print(f" ✅ (quality: DT={pr.quality_dead_token.overall:.1f} CAPE={pr.quality_cape.overall:.1f})")

        except Exception as e:
            print(f" ❌ Error: {e}")
            continue

        results.append(pr)

        # Rate limit protection
        if (i + 1) % 10 == 0:
            await asyncio.sleep(1)

    # ===============================================================
    # AGGREGATE RESULTS
    # ===============================================================

    if not results:
        print("\n❌ No results collected. Check your API key and network.")
        return

    print("\n" + "=" * 72)
    print("RESULTS")
    print("=" * 72)

    # Quality scores
    dt_quality = [r.quality_dead_token.overall for r in results]
    cape_quality = [r.quality_cape.overall for r in results]
    orig_quality = 10.0  # reference is always 10/10 against itself

    avg_dt_q = statistics.mean(dt_quality)
    avg_cape_q = statistics.mean(cape_quality)

    # Semantic similarity
    dt_sim = [r.sim_dead_token for r in results]
    cape_sim = [r.sim_cape for r in results]

    avg_dt_sim = statistics.mean(dt_sim)
    avg_cape_sim = statistics.mean(cape_sim)

    # PII leakage
    orig_leak = sum(1 for r in results if r.leak_original) / len(results) * 100
    dt_leak = sum(1 for r in results if r.leak_dead_token) / len(results) * 100
    cape_leak = sum(1 for r in results if r.leak_cape) / len(results) * 100

    # Sub-scores
    dt_accuracy = statistics.mean([r.quality_dead_token.accuracy for r in results])
    dt_complete = statistics.mean([r.quality_dead_token.completeness for r in results])
    dt_action = statistics.mean([r.quality_dead_token.actionability for r in results])
    dt_coherence = statistics.mean([r.quality_dead_token.coherence for r in results])

    cape_accuracy = statistics.mean([r.quality_cape.accuracy for r in results])
    cape_complete = statistics.mean([r.quality_cape.completeness for r in results])
    cape_action = statistics.mean([r.quality_cape.actionability for r in results])
    cape_coherence = statistics.mean([r.quality_cape.coherence for r in results])

    # === THE TABLE ===
    print(f"\n{'Method':<16} {'Quality':>8} {'Semantic Sim':>13} {'PII Leakage':>12}")
    print("-" * 52)
    print(f"{'Original':<16} {'10.0':>8} {'1.000':>13} {orig_leak:>10.0f}%")
    print(f"{'Dead Tokens':<16} {avg_dt_q:>8.1f} {avg_dt_sim:>13.3f} {dt_leak:>10.0f}%")
    print(f"{'CAPE':<16} {avg_cape_q:>8.1f} {avg_cape_sim:>13.3f} {cape_leak:>10.0f}%")

    print(f"\n📊 Quality Sub-Scores:")
    print(f"{'Metric':<16} {'Dead Tokens':>12} {'CAPE':>12}")
    print("-" * 42)
    print(f"{'Accuracy':<16} {dt_accuracy:>12.1f} {cape_accuracy:>12.1f}")
    print(f"{'Completeness':<16} {dt_complete:>12.1f} {cape_complete:>12.1f}")
    print(f"{'Actionability':<16} {dt_action:>12.1f} {cape_action:>12.1f}")
    print(f"{'Coherence':<16} {dt_coherence:>12.1f} {cape_coherence:>12.1f}")

    # === VERDICT ===
    print(f"\n{'=' * 72}")
    quality_preservation = (avg_cape_q / orig_quality) * 100
    dt_quality_preservation = (avg_dt_q / orig_quality) * 100
    print(f"CAPE preserves {quality_preservation:.0f}% of response quality")
    print(f"Dead tokens preserve {dt_quality_preservation:.0f}% of response quality")
    print(f"CAPE advantage: +{quality_preservation - dt_quality_preservation:.0f} percentage points")
    print(f"PII leakage: Original={orig_leak:.0f}%  Dead Tokens={dt_leak:.0f}%  CAPE={cape_leak:.0f}%")
    print("=" * 72)

    # Save results to JSON
    results_file = Path(__file__).parent / "benchmark_results.json"
    output = {
        "model": MODEL,
        "prompt_count": len(results),
        "summary": {
            "quality": {"original": 10.0, "dead_tokens": round(avg_dt_q, 2), "cape": round(avg_cape_q, 2)},
            "semantic_similarity": {"dead_tokens": round(avg_dt_sim, 3), "cape": round(avg_cape_sim, 3)},
            "pii_leakage_pct": {"original": round(orig_leak, 1), "dead_tokens": round(dt_leak, 1), "cape": round(cape_leak, 1)},
        },
        "sub_scores": {
            "dead_tokens": {"accuracy": round(dt_accuracy, 2), "completeness": round(dt_complete, 2), "actionability": round(dt_action, 2), "coherence": round(dt_coherence, 2)},
            "cape": {"accuracy": round(cape_accuracy, 2), "completeness": round(cape_complete, 2), "actionability": round(cape_action, 2), "coherence": round(cape_coherence, 2)},
        },
    }
    results_file.write_text(json.dumps(output, indent=2))
    print(f"\n📁 Results saved to: {results_file}")


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CAPE LLM Quality Benchmark")
    parser.add_argument("--count", type=int, default=100, help="Number of prompts (default: 100)")
    args = parser.parse_args()

    asyncio.run(run_benchmark(args.count))
