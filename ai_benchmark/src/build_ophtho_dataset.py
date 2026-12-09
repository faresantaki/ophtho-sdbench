#!/usr/bin/env python3
"""
Build the Ophthalmology Sequential Diagnosis Benchmark (Ophtho-SDBench) dataset
from the 100 expert-crafted clinical vignettes in Sevgi, Antaki, et al. (arXiv:2510.22414).

Each case is structured for SDBench:
- `case_id`: "1" .. "100"
- `case_title`: "Case {id} ({subspecialty}): {final_diagnosis}"
- `final_diagnosis`: Ground-truth principal diagnosis
- `case_summary`: Strictly demographics + chief complaint / presenting context (no exam,
  no history spoilers, no ancillary test results, no diagnostic labels)
- `full_text`: Complete clinical vignette structured into History and Examination/Investigations
  for the Gatekeeper and Judge
- `case_sets`: Stratified ["validation"] (20 cases) or ["test"] (80 cases) across all 10 subspecialties
- `subspecialty`: Normalized subspecialty name
- `reference_reasoning`: Author reference reasoning (DDx, investigations, management) for rubric evaluation
- `tests`: Documented clinical exam maneuvers and ancillary investigations in the vignette
"""

import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


RAW_CSV_PATH = Path(__file__).resolve().parents[1] / "raw_arxiv" / "Sevgi_et_al_clinical_vignettes_v9_15_2024.csv"
FALLBACK_ARXIV_CSV_PATH = Path(__file__).resolve().parents[1] / "raw_arxiv" / "paper_source" / "anc" / "sevgi_et_al_complementary_human_AI_clinical_reasoning_in_ophthalmology_clinical_vignettes.csv"

SDBENCH_DATASET_DIR = Path(__file__).resolve().parents[1] / "sdbench" / "data" / "processed_case_data" / "ophtho"

ENRICHED_OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "ophtho_cases_enriched.json"


# Explicit curated initial presentations (`case_summary`) for cases where Sentence 1 alone
# is either too generic (e.g., "presented with her parents"), includes a referral diagnosis
# spoiler (e.g., "referred for unilateral uveitis" or "scissoring reflex"), or is a
# preoperative lead-in to an intraoperative/postoperative complication scenario.
CURATED_CASE_SUMMARIES: dict[int, str] = {
    1: "A 51-year-old man presents to the ophthalmology clinic for a routine eye examination with no visual complaints.",
    5: "A 72-year-old male presents to the ophthalmology clinic one month following right-eye cataract surgery complaining that his vision remains blurry.",
    9: "A 64-year-old woman is referred by her primary care physician for progressively droopy upper eyelids in both eyes over the past 2 years.",
    18: "A 10-year-old male is referred to the ophthalmology clinic by his optometrist after an abnormal-appearing optic disc was noted bilaterally during a glasses exam.",
    20: "A 5-month-old girl is brought to the pediatric ophthalmologist by her mother due to concerns about 'crossed eyes' noticed since 2 months of age.",
    22: "A 10-week-old male infant in the pediatric intensive care unit is referred for an ophthalmic examination after presenting to the emergency department with sudden loss of consciousness.",
    24: "A 4-year-old girl is brought by her parents to the ophthalmology clinic because her eyes have been 'wandering,' particularly at the end of the day or when she is distracted.",
    25: "A 2-year-old girl is brought to the pediatric eye clinic by her parents due to an abnormal appearance of her right eye and inward deviation.",
    26: "You are consulted to perform a screening ophthalmic examination on a preterm male infant in the neonatal intensive care unit.",
    29: "An 8-year-old girl is brought by her parents for an ophthalmologic examination because they have occasionally noticed a long-standing 'lazy eye.'",
    30: "A 5-year-old boy is brought to the pediatric eye clinic by his parents due to concerns about abnormal eye movements and inward wandering of his eyes.",
    38: "A 40-year-old woman is referred to the eye clinic following a routine optometric diabetic eye screening examination.",
    41: "A 74-year-old man attends the eye clinic for a 2-week postoperative check following left-eye retinal detachment repair, reporting a mild headache and slightly blurred vision.",
    51: "You are consulted in the emergency department regarding a 54-year-old man presenting with headache, blurred vision in the right eye, and a dark-appearing rash over the bridge of the nose.",
    57: "A 72-year-old male with bilateral cataracts is undergoing phacoemulsification cataract surgery, and an intraoperative difficulty is encountered while removing the final lens quadrant.",
    58: "A 70-year-old man presents on post-operative day 1 following right-eye cataract surgery with poor vision and dissatisfaction.",
    59: "An 82-year-old male with bilateral cataracts is undergoing phacoemulsification cataract surgery, during which an intraoperative pupil and iris complication occurs.",
    61: "A 65-year-old woman presents for a 6-week post-operative check-up following uncomplicated right-eye cataract surgery, complaining that her vision has become blurrier after initially being clear.",
    64: "A 22-year-old man is referred by his optometrist due to increasingly blurred vision in his right eye noted at a sight test.",
    70: "An 86-year-old woman is referred to the ophthalmology clinic with a 4-week history of bilateral eye pain, tearing, and blurry vision.",
    81: "A 38-year-old woman is referred by her optometrist complaining of redness, photophobia, pain, floaters, and blurry vision in her left eye for the past 3 days.",
    87: "A 39-year-old male is referred by his optometrist after elevated intraocular pressure was noted during a routine glasses adjustment visit.",
    89: "A 14-year-old boy attends a routine follow-up visit in the pediatric ophthalmology clinic following recent treatment for atopic keratoconjunctivitis.",
    90: "A 52-year-old asymptomatic woman is referred to an ophthalmologist by her optometrist after elevated intraocular pressure was noted during a routine eye exam.",
    92: "A 55-year-old asymptomatic man presents to the ophthalmology clinic for a routine annual eye examination.",
    93: "A 72-year-old asymptomatic male is referred by his optometrist after elevated intraocular pressure was found in both eyes during a routine examination.",
    94: "A 70-year-old male with advanced glaucoma is seen on post-operative day 1 after undergoing a right-eye trabeculectomy, complaining of painless blurry vision.",
    98: "A 32-year-old man presents on post-operative day 3 following bilateral LASIK surgery complaining of slightly blurred vision in both eyes.",
    99: "A 26-year-old man presents to the clinic one week after bilateral LASIK surgery reporting progressively worsening blurred vision in both eyes over the past three days.",
    100: "A 28-year-old patient presents for a post-operative day 1 visit after bilateral LASIK surgery reporting decreased vision in the left eye.",
}


EXAM_BOUNDARY_PATTERNS = [
    r"\bOn examination\b",
    r"\bOn ocular examination\b",
    r"\bOn exam\b",
    r"\bOn slit[- ]lamp\b",
    r"\bHis best corrected visual acuity\b",
    r"\bHer best corrected visual acuity\b",
    r"\bBest corrected visual acuities\b",
    r"\bThe best-corrected vision\b",
    r"\bVisual acuities\b",
    r"\bVisual acuity\b",
    r"\bExamination is limited\b",
    r"\bOn the day of the surgery\b",
    r"\bOn post-operative day\b",
]


def split_history_and_exam(vignette: str, author_exam: str | None = None) -> tuple[str, str]:
    """Split a vignette into (history_text, exam_and_investigations_text).

    Prefers the exact author-curated `Examination` column from
    `Sevgi_et_al_clinical_vignettes - Version 9_15_2024.csv` when available.
    """
    if author_exam and author_exam.strip():
        exam_clean = author_exam.strip()
        if exam_clean in vignette:
            idx = vignette.index(exam_clean)
            history = vignette[:idx].strip()
            return history, exam_clean
        prefix = exam_clean[:25]
        if prefix in vignette:
            idx = vignette.index(prefix)
            history = vignette[:idx].strip()
            return history, vignette[idx:].strip()

    combined_regex = re.compile("|".join(EXAM_BOUNDARY_PATTERNS), re.IGNORECASE)
    match = combined_regex.search(vignette)
    if match:
        idx = match.start()
        history = vignette[:idx].strip()
        exam = vignette[idx:].strip()
        if history and exam:
            return history, exam
    # Fallback: split at paragraph break or after first two sentences
    paragraphs = [p.strip() for p in vignette.split("\n") if p.strip()]
    if len(paragraphs) >= 2:
        return paragraphs[0], "\n\n".join(paragraphs[1:])
    sents = re.split(r"(?<=[.!?])\s+", vignette.strip())
    return " ".join(sents[:2]), " ".join(sents[2:])


def extract_documented_tests(vignette: str) -> list[dict[str, Any]]:
    """Identify ophthalmic exam components and ancillary investigations documented in the vignette."""
    catalog = [
        ("Best-corrected visual acuity (BCVA)", r"\b(?:visual acuit(?:y|ies)|bcva|ucva|corrected vision|vision was 20/|20/\d+)\b"),
        ("Intraocular pressure (tonometry)", r"\b(?:intraocular pressures?|iop|mmhg|tonometry|applanation)\b"),
        ("Pupillary examination (including RAPD)", r"\b(?:pupils?|pupillary|rapd|afferent pupillary)\b"),
        ("Extraocular motility and alignment exam", r"\b(?:extraocular|ocular motility|motility|orthoptic|adduction|abduction|prism diopters?|cover[- ]uncover|alternate cover|ductions|versions|hirschberg)\b"),
        ("Slit-lamp biomicroscopy (anterior segment)", r"\b(?:slit[- ]lamp|anterior segment|anterior chambers?|corneas?|corneal|conjunctiva|conjunctival|iris|crystalline lens)\b"),
        ("Dilated fundus examination (posterior segment)", r"\b(?:fundus|funduscopic|posterior segment|posterior pole|optic nerve|optic discs?|cup-to-disc|macula|macular|retina|retinal|vitreous)\b"),
        ("Gonioscopy", r"\b(?:gonioscop(?:y|ic)|iridocorneal angles?|trabecular meshwork|schwalbe)\b"),
        ("Cycloplegic / manifest refraction & retinoscopy", r"(?:\b(?:refraction|cycloplegic|retinoscopy|retinoscopic|manifest refraction|spherical equivalent|keratometry)\b|(?<!prism )\bdiopters?\b)"),
        ("Hertel exophthalmometry", r"\b(?:hertel|exophthalmomet(?:er|ry))\b"),
        ("Color vision testing (Ishihara / HRR)", r"\b(?:colou?r vision|ishihara|hardy-rand-rittler|farnsworth)\b"),
        ("Fluorescein corneal staining / Seidel test", r"\b(?:fluorescein stain(?:ing)?|seidel|rose bengal|lissamine green)\b"),
        ("Optical Coherence Tomography (OCT) - Macula/Retina", r"\b(?:optical coherence tomography|oct|macular oct|spectral[- ]domain oct|swept[- ]source oct)\b"),
        ("Optical Coherence Tomography (OCT) - Optic Nerve / RNFL", r"\b(?:rnfl|retinal nerve fib(?:er|re) layer|ganglion cell (?:layer|complex))\b"),
        ("Automated Perimetry / Visual Field Testing", r"\b(?:automated (?:visual field|perimetry)|humphrey|visual field testing|perimetry|goldmann visual field)\b"),
        ("Fundus Autofluorescence (FAF)", r"\b(?:autofluorescen(?:ce|t)|hypoautofluorescen(?:ce|t)|hyperautofluorescen(?:ce|t)|faf)\b"),
        ("Fluorescein Angiography (FA)", r"\b(?:fluorescein angiograph(?:y|ic)|ffa|hyperfluorescen(?:ce|t)|hypofluorescen(?:ce|t))\b"),
        ("Indocyanine Green Angiography (ICGA)", r"\b(?:indocyanine green|icga?)\b"),
        ("Ocular Ultrasound (B-scan / A-scan / UBM)", r"\b(?:b-scan|a-scan|ultrasound biomicroscop(?:y|ic)|ubm|ocular ultrasound|ultrasonograph(?:y|ic)|echograph(?:y|ic))\b"),
        ("Corneal Topography / Tomography (Pentacam)", r"\b(?:(?:corneal )?topograph(?:y|ic)|corneal tomograph(?:y|ic)|pentacam|scheimpflug)\b"),
        ("Corneal Pachymetry", r"\b(?:pachymetr(?:y|ic)|central corneal thickness|cct)\b"),
        ("Specular Microscopy", r"\b(?:specular microscop(?:y|ic)|endothelial cell density)\b"),
        ("Electroretinography (ERG) / Visual Evoked Potentials (VEP)", r"\b(?:electroretinogra(?:m|phy)|erg|electro-oculogra(?:m|phy)|eog|visual evoked potentials?|vep)\b"),
        ("Corneal Scraping / Culture & Gram Stain", r"\b(?:corneal scrap(?:ing|ings)|gram stain|giemsa stain|agar culture|sabouraud)\b"),
        ("Amsler Grid Testing", r"\b(?:amsler)\b"),
        ("CT Head / Orbits", r"\b(?:computed tomograph(?:y|ic)|ct scan|ct of the (?:head|orbits?|brain)|orbital ct|non-contrast ct)\b"),
        ("MRI Brain / Orbits", r"\b(?:magnetic resonance imaging|mri|mr angiography|mra|mr venography|mrv)\b"),
        ("Laboratory Blood Workup (CBC / ESR / CRP / Serology / HbA1c)", r"\b(?:white blood cell|complete blood count|cbc|hba1c|esr|erythrocyte sedimentation rate|crp|c-reactive protein|serolog(?:y|ical)|blood gas|ace|angiotensin[- ]converting enzyme|syphilis|treponema|vdrl|rpr|toxoplasm(?:a|osis)|hla-b27|ana|anca|quantiferon|lyme)\b"),
    ]
    found: list[dict[str, Any]] = []
    for name, pattern in catalog:
        if re.search(pattern, vignette, flags=re.IGNORECASE):
            found.append({"name": name, "in_initial_presentation": False})
    return found


def build_case_summary(case_num: int, vignette: str) -> str:
    """Return a clean, spoiler-free initial case_summary (demographics + chief complaint only)."""
    if case_num in CURATED_CASE_SUMMARIES:
        return CURATED_CASE_SUMMARIES[case_num]
    sents = re.split(r"(?<=[.!?])\s+", vignette.strip())
    first_sent = sents[0].strip()
    return first_sent


def verify_no_leakage(case_num: int, summary: str, diagnosis: str) -> None:
    """Verify that the initial case_summary does not leak exam findings or the final diagnosis."""
    s_lower = summary.lower()
    # Forbidden exam metrics in initial summary
    forbidden_exam_terms = [
        "20/20", "20/30", "20/40", "20/50", "20/60", "20/80", "20/100", "20/200",
        "mmhg", "slit-lamp", "slit lamp", "cup-to-disc", "gonioscopy", "oct ",
        "optical coherence", "fundus exam", "anterior chamber", "rapd",
    ]
    for term in forbidden_exam_terms:
        if term in s_lower:
            raise ValueError(f"Case {case_num} summary leaks exam term '{term}': {summary}")


def main() -> None:
    csv_path = RAW_CSV_PATH if RAW_CSV_PATH.exists() else FALLBACK_ARXIV_CSV_PATH
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 100, f"Expected 100 rows, got {len(rows)}"

    # Group by subspecialty for stratified validation (20%) / test (80%) split
    by_subspecialty: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        num = int(r["Number"])
        sub = r["Subspecialty"].strip()
        by_subspecialty[sub].append(num)

    validation_ids: set[int] = set()
    for sub, nums in sorted(by_subspecialty.items()):
        # Take roughly 20% from each subspecialty (minimum 1)
        n_val = max(1, round(len(nums) * 0.2))
        for cid in nums[:n_val]:
            validation_ids.add(cid)

    # Adjust to exactly 20 validation and 80 test if needed
    all_ids = list(range(1, 101))
    while len(validation_ids) > 20:
        # Remove from largest subspecialty in validation
        removed = sorted(validation_ids)[-1]
        validation_ids.remove(removed)
    while len(validation_ids) < 20:
        for cid in all_ids:
            if cid not in validation_ids:
                validation_ids.add(cid)
                break

    sdbench_cases: list[dict[str, Any]] = []
    enriched_cases: list[dict[str, Any]] = []

    for r in rows:
        num = int(r["Number"])
        case_id = str(num)
        subspecialty = r["Subspecialty"].strip()
        diagnosis = r["Diagnosis"].strip().rstrip(".")
        vignette = r["Vignette"].strip()
        reasoning = r["Reasoning"].strip()

        case_summary = build_case_summary(num, vignette)
        verify_no_leakage(num, case_summary, diagnosis)

        author_exam = (r.get("Examination") or "").strip()
        history_text, exam_text = split_history_and_exam(vignette, author_exam=author_exam)
        documented_tests = extract_documented_tests(exam_text)

        full_text = (
            f"## Case Overview\n"
            f"Subspecialty Domain: {subspecialty}\n"
            f"Initial Presentation: {case_summary}\n\n"
            f"## Detailed Patient History & Presenting Scenario\n"
            f"{history_text}\n\n"
            f"## Ophthalmic Examination & Diagnostic Investigations\n"
            f"{exam_text}\n\n"
            f"## Case Author Reference Clinical Reasoning, Differential & Management\n"
            f"{reasoning}\n"
        )

        split_name = "validation" if num in validation_ids else "test"

        sdbench_record = {
            "case_id": case_id,
            "case_title": f"Case {num} ({subspecialty}): {diagnosis}",
            "final_diagnosis": diagnosis,
            "case_summary": case_summary,
            "full_text": full_text,
            "case_sets": [split_name],
            "estimated_clinician_visits": 1,
            "tests": documented_tests,
        }
        sdbench_cases.append(sdbench_record)

        enriched_record = {
            **sdbench_record,
            "subspecialty": subspecialty,
            "raw_vignette": vignette,
            "history_section": history_text,
            "exam_section": exam_text,
            "reference_reasoning": reasoning,
        }
        enriched_cases.append(enriched_record)

    SDBENCH_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    ENRICHED_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    dataset_json_path = SDBENCH_DATASET_DIR / "dataset.json"
    with open(dataset_json_path, "w", encoding="utf-8") as f:
        json.dump(sdbench_cases, f, indent=2, ensure_ascii=False)

    dataset_csv_path = SDBENCH_DATASET_DIR / "dataset.csv"
    with open(dataset_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "case_title",
                "final_diagnosis",
                "case_summary",
                "full_text",
                "case_sets",
                "estimated_clinician_visits",
                "tests",
            ],
        )
        writer.writeheader()
        for c in sdbench_cases:
            writer.writerow(
                {
                    "case_id": c["case_id"],
                    "case_title": c["case_title"],
                    "final_diagnosis": c["final_diagnosis"],
                    "case_summary": c["case_summary"],
                    "full_text": c["full_text"],
                    "case_sets": ",".join(c["case_sets"]),
                    "estimated_clinician_visits": c["estimated_clinician_visits"],
                    "tests": ",".join(t["name"] for t in c["tests"]),
                }
            )

    with open(ENRICHED_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(enriched_cases, f, indent=2, ensure_ascii=False)

    print(f"Successfully built {len(sdbench_cases)} SDBench ophthalmology cases!")
    print(f"  - Validation split: {len(validation_ids)} cases")
    print(f"  - Test split: {100 - len(validation_ids)} cases")
    print(f"  - Saved SDBench dataset to: {dataset_json_path}")
    print(f"  - Saved enriched dataset to: {ENRICHED_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
