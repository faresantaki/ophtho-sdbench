"""
Ophthalmology-Tailored CPT & Clinical Exam Costing Module for SDBench (100% CMS Medicare Perspective).

Implements domain-accurate ophthalmic healthcare costing from a single, uniform US national payer perspective:
the **2024 CMS Medicare Physician Fee Schedule (MPFS) National Non-Facility Payment Rate** (Conversion Factor
$33.2875) and the **2024 CMS Clinical Laboratory Fee Schedule (CLFS) National Payment Rate**.

1. Base Physician Outpatient Visit (`CPT 99204`):
   - Office or other outpatient visit for the evaluation and management of a new patient,
     moderate level of medical decision making (45–59 minutes): **$167.10** (5.02 Non-Facility RVUs).
   - Covers all routine bedside history and ophthalmic examination maneuvers at **$0.00** marginal cost
     (`99204-BUNDLED`):
     - Visual acuity (BCVA, pinhole, Snellen, Allen cards)
     - Intraocular pressure (tonometry / applanation)
     - Pupillary exam (size, reactivity, RAPD / swinging flashlight test)
     - Extraocular motility, versions/ductions, cover-uncover / prism alignment
     - Confrontational visual fields, Amsler grid, color vision (Ishihara / HRR)
     - External ocular / eyelid exam (MRD, levator function, Hertel exophthalmometry)
     - Slit-lamp biomicroscopy of the anterior segment (including fluorescein staining, Seidel test, TBUT)
     - Dilated fundus examination (posterior segment biomicroscopy / indirect ophthalmoscopy)
     - Routine vital signs (BP, HR, temperature) and intraoperative microscope inspection

2. Billable Ophthalmic Ancillary Procedures, Ocular Imaging, Systemic Labs, & Neuroimaging:
   - Grounded 100% in 2024 CMS Medicare MPFS Global Non-Facility & CLFS National Payment Rates.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

from sdbench.config import CostingConfig
from sdbench.costing.cost_types import CostEstimate

# 2024 CMS Medicare Physician Fee Schedule (MPFS) National Non-Facility Rate for CPT 99204
CMS_CPT_99204_VISIT_COST_USD: float = 167.10

# Complete Ophthalmology + Systemic Workup 2024 CMS Medicare Fee Schedule (MPFS & CLFS)
# Format: (cpt_code, procedure_name, medicare_national_rate_usd, setting, keyword_patterns)
OPHTHO_CPT_SCHEDULE: list[tuple[str, str, float, str, list[str]]] = [
    # --- Bundled Basic Ophthalmic Examination Components ($0 marginal charge; included in CPT 99204 visit) ---
    (
        "99204-BUNDLED",
        "Routine Ophthalmic Exam Component (Bundled in CPT 99204 Visit: VA, IOP, Pupils, EOM, Slit-Lamp, Fundus)",
        0.0,
        "Outpatient Clinic",
        [
            r"\bvisual acuity\b",
            r"\bbcva\b",
            r"\bsnellen\b",
            r"\bpinhole\b",
            r"\ballen card",
            r"\bintraocular pressure\b",
            r"\biop\b",
            r"\btonometry\b",
            r"\bapplanation\b",
            r"\bpupil",
            r"\brapd\b",
            r"\bswinging flashlight\b",
            r"\bafferent pupillary\b",
            r"\bextraocular\b",
            r"\bmotility\b",
            r"\beye movement",
            r"\bocular movement",
            r"\beom\b",
            r"\bcover[- ]uncover\b",
            r"\balternate cover\b",
            r"\bprism\b",
            r"\bstrabismus exam\b",
            r"\bhirschberg\b",
            r"\bduane\b",
            r"\bversions\b",
            r"\bductions\b",
            r"\bslit[- ]lamp\b",
            r"\bvan herick\b",
            r"\btransillumination\b",
            r"\bretroillumination\b",
            r"\bscleral depression\b",
            r"\banterior segment exam",
            r"\bcorneal exam",
            r"\bcapsul.*exam",
            r"\blens exam",
            r"\bfluorescein stain",
            r"\bseidel\b",
            r"\btear break[- ]?up\b",
            r"\btbut\b",
            r"\bschirmer\b",
            r"\bdilated fundus\b",
            r"\bfundus exam",
            r"\bfund[uo]scop",
            r"\bophthalmoscopy\b",
            r"\bposterior segment exam",
            r"\boptic nerve exam",
            r"\bred reflex\b",
            r"\bconfrontation(al)? visual field",
            r"\bamsler grid\b",
            r"\bcolor vision\b",
            r"\bcolour vision\b",
            r"\bishihara\b",
            r"\bhrr\b",
            r"\bhertel\b",
            r"\bexophthalmomet",
            r"\blevator function\b",
            r"\bmrd\b",
            r"\beyelid exam",
            r"\bexternal exam",
            r"\badnexal exam",
            r"\bglobe palpation\b",
            r"\bpalpation\b",
            r"\bsinus tenderness\b",
            r"\bphysical exam",
            r"\bskin (exam|inspection)",
            r"\bvital signs\b",
            r"\bblood pressure\b",
            r"\btemperature\b",
            r"\bneurologic(al)? exam",
            r"\bcranial nerve exam",
            r"\bintraoperative.*(view|exam|inspection)\b",
        ],
    ),
    # --- Billable Specialized Ophthalmic Clinic Procedures (2024 CMS MPFS Non-Facility Global) ---
    (
        "92020",
        "Gonioscopy (Separate Diagnostic Procedure)",
        25.63,
        "Outpatient",
        [r"\bgonioscop"],
    ),
    (
        "92015",
        "Determination of Refractive State / Cycloplegic Refraction / Retinoscopy",
        19.64,
        "Outpatient",
        [r"\brefraction\b", r"\bretinoscopy\b", r"\bcycloplegic\b", r"\bmanifest refraction\b", r"\bcorrective lenses\b"],
    ),
    (
        "92060",
        "Sensorimotor Examination with Multiple Measurements of Ocular Deviation (Orthoptic Assessment)",
        63.25,
        "Outpatient",
        [r"\bsensorimotor\b", r"\borthoptic\b", r"\bhess chart\b", r"\bparks[- ]bielschowsky\b"],
    ),
    (
        "76514",
        "Corneal Pachymetry, Unilateral or Bilateral (Determination of Corneal Thickness)",
        12.32,
        "Outpatient",
        [r"\bpachymetry\b", r"\bcentral corneal thickness\b", r"\bcct\b"],
    ),
    (
        "92145",
        "Corneal Hysteresis Determination, Unilateral or Bilateral",
        15.65,
        "Outpatient",
        [r"\bcorneal hysteresis\b"],
    ),
    # --- Ophthalmic Anterior & Posterior Segment Imaging (2024 CMS MPFS Non-Facility Global) ---
    (
        "92025",
        "Computerized Corneal Topography / Tomography, Unilateral or Bilateral",
        37.28,
        "Outpatient",
        [r"\btopography\b", r"\bcorneal tomograph", r"\bpentacam\b", r"\bkeratometry\b", r"\bscheimpflug\b"],
    ),
    (
        "92286",
        "Anterior Segment Imaging; Specular Endothelial Microscopy and Endothelial Cell Analysis",
        38.28,
        "Outpatient",
        [r"\bspecular microscop", r"\bendothelial cell count\b", r"\bendothelial cell density\b"],
    ),
    (
        "92285",
        "External Ocular Photography with Interpretation and Report",
        22.64,
        "Outpatient",
        [r"\banterior segment photograph", r"\bexternal.*photograph", r"\bslit[- ]lamp photograph"],
    ),
    (
        "92132",
        "Computerized Ophthalmic Diagnostic Imaging (OCT), Anterior Segment, with Interpretation and Report",
        32.95,
        "Outpatient",
        [r"\banterior segment oct\b", r"\bas[- ]oct\b", r"\bcorneal oct\b", r"\banterior segment optical coherence\b"],
    ),
    (
        "92133",
        "Computerized Ophthalmic Diagnostic Imaging (OCT), Posterior Segment, Optic Nerve",
        38.61,
        "Outpatient",
        [r"\boct.*(optic nerve|rnfl|disc|nerve fiber)\b", r"\brnfl.*oct\b", r"\bretinal nerve fiber layer.*oct\b"],
    ),
    (
        "92134",
        "Computerized Ophthalmic Diagnostic Imaging (OCT), Posterior Segment, Retina/Macula",
        40.28,
        "Outpatient",
        [r"\boct\b", r"\boptical coherence tomography\b", r"\bmacular oct\b", r"\bretinal oct\b", r"\boct[- ]angiography\b", r"\bocta\b"],
    ),
    (
        "92083",
        "Visual Field Examination, Extended (Automated Humphrey Perimetry / Goldmann Perimetry)",
        61.25,
        "Outpatient",
        [
            r"(?<!confrontation )(?<!confrontational )\bvisual field",
            r"\bperimetry\b",
            r"\bhumphrey\b",
            r"\bhvf\b",
            r"\bgoldmann perimet",
            r"\bgoldmann visual field",
            r"\b24[- ]2\b",
            r"\b10[- ]2\b",
            r"\b30[- ]2\b",
        ],
    ),
    (
        "92250",
        "Fundus Photography with Interpretation and Report (Color Fundus / Autofluorescence)",
        36.28,
        "Outpatient",
        [r"\bfundus photo", r"\bcolor fundus", r"\bautofluorescence\b", r"\bfaf\b", r"\binfrared reflectance\b", r"\bretinal photograph"],
    ),
    (
        "92235",
        "Fluorescein Angiography (FA) with Interpretation and Report, Unilateral or Bilateral",
        131.82,
        "Outpatient",
        [r"\bfluorescein angiograph", r"\bfa\b", r"\bffa\b", r"\bfundus fluorescein\b"],
    ),
    (
        "92240",
        "Indocyanine-Green Angiography (ICGA) with Interpretation and Report, Unilateral or Bilateral",
        163.44,
        "Outpatient",
        [r"\bindocyanine green", r"\bicga\b", r"\bicg angiograph"],
    ),
    (
        "76512",
        "Ophthalmic Ultrasound, Diagnostic; B-Scan (with or without Quantitative A-Scan)",
        53.26,
        "Outpatient",
        [r"\bb[- ]scan\b", r"\bocular ultrasound\b", r"\bophthalmic ultrasound\b", r"\ba[- ]scan\b", r"\bechography\b"],
    ),
    (
        "76513",
        "Ophthalmic Ultrasound, Diagnostic; Anterior Segment Immersion B-Scan (UBM)",
        84.55,
        "Outpatient",
        [r"\bubm\b", r"\bultrasound biomicroscop"],
    ),
    (
        "76519",
        "Ophthalmic Biometry by Ultrasound Echography, A-Scan, with Intraocular Lens Power Calculation",
        64.91,
        "Outpatient",
        [r"\bbiometry\b", r"\baxial length\b", r"\biol[- ]?master\b", r"\biol calculation\b"],
    ),
    (
        "92273",
        "Electroretinography (ERG) with Interpretation and Report; Full Field",
        131.15,
        "Outpatient",
        [r"\belectroretinogra", r"\berg\b", r"\bfferg\b", r"\bmferg\b", r"\belectrophysiolog", r"\beog\b", r"\belectro[- ]oculogra"],
    ),
    (
        "95930",
        "Visual Evoked Potential (VEP), Checkerboard or Flash Testing, Central Nervous System",
        67.24,
        "Outpatient",
        [r"\bvisual evoked potential", r"\bvep\b", r"\bver\b"],
    ),
    # --- Invasive Ophthalmic Diagnostic Procedures, Microbiology & Biopsies (2024 CMS MPFS / CLFS) ---
    (
        "87070",
        "Bacterial Culture, Corneal Scraping / Swab, Aerobic with Isolation and Presumptive Identification",
        8.61,
        "Outpatient",
        [r"\bcorneal scrap", r"\bcorneal culture", r"\bcorneal smear", r"\bconfocal microscop", r"\bacanthamoeba culture", r"\bgram stain"],
    ),
    (
        "87040",
        "Culture, Bacterial; Blood, Aerobic, with Isolation and Presumptive Identification",
        10.33,
        "Both",
        [r"\bblood culture"],
    ),
    (
        "65800",
        "Paracentesis of Anterior Chamber of Eye (AC Tap), Separate Procedure",
        144.47,
        "Outpatient",
        [r"\banterior chamber.*(tap|paracentesis)\b", r"\bac tap\b", r"\baqueous.*(tap|pcr|humor)\b"],
    ),
    (
        "67015",
        "Aspiration or Release of Vitreous, Subretinal, or Choroidal Fluid, Pars Plana Approach (Vitreous Tap)",
        549.91,
        "Both",
        [r"\bvitreous.*(tap|biopsy|aspirat|pcr|cytology)\b", r"\bdiagnostic vitrectomy\b", r"\bil[- ]?10\b.*\bil[- ]?6\b"],
    ),
    (
        "67810",
        "Incisional Biopsy of Eyelid / Conjunctival / Ocular Surface Lesion Including Histopathology",
        184.41,
        "Outpatient",
        [r"\bconjunctival biops", r"\beyelid biops", r"\biris.*biops", r"\blesion biops", r"\bincisional biops", r"\bexcisional biops", r"\borbital biops", r"\bnasal.*biops", r"\bsinus.*biops", r"\bdirect immunofluorescence\b"],
    ),
    (
        "37609",
        "Ligation or Biopsy, Temporal Artery (TAB)",
        297.26,
        "Outpatient",
        [r"\btemporal artery biops", r"\btab\b"],
    ),
    # --- Neuroimaging & Systemic Radiology (2024 CMS MPFS Global Non-Facility) ---
    (
        "70553",
        "MRI Brain (Including Brain Stem), Without Contrast, Followed by Contrast",
        314.57,
        "Both",
        [r"\bmri.*brain\b", r"\bbrain.*mri\b", r"\bmagnetic resonance.*brain\b"],
    ),
    (
        "70543",
        "MRI Orbit, Face, and/or Neck, Without Contrast, Followed by Contrast",
        326.88,
        "Both",
        [r"\bmri.*orbit", r"\borbit.*mri\b", r"\bmri.*cavernous sinus\b"],
    ),
    (
        "70544",
        "Magnetic Resonance Angiography (MRA), Head, Without Contrast",
        227.69,
        "Both",
        [r"\bmra\b", r"\bmrv\b", r"\bmagnetic resonance angiograph", r"\bmagnetic resonance venograph"],
    ),
    (
        "70480",
        "Computed Tomography (CT), Orbit, Sella, or Posterior Fossa, Without Contrast",
        151.13,
        "Both",
        [r"\bct.*orbit", r"\borbit.*ct\b", r"\bct.*face\b", r"\bct.*sinus"],
    ),
    (
        "70450",
        "Computed Tomography (CT), Head or Brain, Without Contrast",
        102.53,
        "Both",
        [r"\bct.*head\b", r"\bhead.*ct\b", r"\bct.*brain\b"],
    ),
    (
        "70496",
        "Computed Tomographic Angiography (CTA), Head, With Contrast",
        262.31,
        "Both",
        [r"\bcta\b", r"\bct angiograph", r"\bcomputed tomography angiograph", r"\bcatheter angiograph", r"\bdsa\b"],
    ),
    (
        "93880",
        "Duplex Scan of Extracranial Arteries; Complete Bilateral Study (Carotid Doppler)",
        184.75,
        "Outpatient",
        [r"\bcarotid.*(doppler|ultrasound|duplex)\b", r"\bechocardiogra", r"\btte\b", r"\bholter\b", r"\becg\b", r"\bekg\b"],
    ),
    (
        "71046",
        "Radiologic Examination, Chest; 2 Views (Chest X-Ray)",
        32.62,
        "Both",
        [r"\bchest x[- ]?ray\b", r"\bcxr\b", r"\bchest radiograph\b"],
    ),
    (
        "71260",
        "Computed Tomography (CT), Thorax, Diagnostic; With Contrast",
        192.07,
        "Both",
        [r"\bct.*chest\b", r"\bchest.*ct\b", r"\bct.*thorax\b", r"\bpet[- ]?ct\b", r"\bpet scan\b", r"\bskeletal survey\b"],
    ),
    # --- Lumbar Puncture (2024 CMS MPFS Non-Facility) ---
    (
        "62270",
        "Spinal Puncture, Lumbar, Diagnostic (Lumbar Puncture)",
        139.47,
        "Both",
        [r"\blumbar puncture\b", r"\bopening pressure\b", r"\bcsf\b", r"\bcerebrospinal fluid\b", r"\bspinal tap\b"],
    ),
    # --- Systemic Laboratory & Serology Investigations (2024 CMS Clinical Laboratory Fee Schedule [CLFS]) ---
    (
        "85025",
        "Complete Blood Count (CBC) with Automated Differential",
        7.77,
        "Both",
        [r"\bcbc\b", r"\bcomplete blood count\b", r"\bfull blood count\b", r"\bfbc\b", r"\bwhite blood cell\b", r"\bhemoglobin\b", r"\bplatelets\b"],
    ),
    (
        "85652",
        "Erythrocyte Sedimentation Rate (ESR), Automated",
        3.66,
        "Both",
        [r"\besr\b", r"\berythrocyte sedimentation rate\b", r"\bsed rate\b"],
    ),
    (
        "86140",
        "C-Reactive Protein (CRP)",
        5.18,
        "Both",
        [r"\bcrp\b", r"\bc[- ]reactive protein\b"],
    ),
    (
        "80053",
        "Comprehensive Metabolic Panel (CMP)",
        10.56,
        "Both",
        [r"\bcmp\b", r"\bbmp\b", r"\bmetabolic panel\b", r"\bcreatinine\b", r"\brenal function\b", r"\bliver function\b", r"\blft", r"\belectrolyte", r"\bblood glucose\b", r"\bfasting glucose\b", r"\barterial blood gas\b", r"\babg\b"],
    ),
    (
        "83036",
        "Hemoglobin; Glycosylated (HbA1c)",
        9.71,
        "Both",
        [r"\bhba1c\b", r"\bhemoglobin a1c\b", r"\bglycated hemoglobin\b", r"\blipid panel\b", r"\bcholesterol\b"],
    ),
    (
        "81001",
        "Urinalysis, Automated, with Microscopy",
        3.17,
        "Both",
        [r"\burinalysis\b", r"\burine\b", r"\bbeta[- ]?2[- ]?microglobulin\b"],
    ),
    (
        "84443",
        "Assay of Thyroid Stimulating Hormone (TSH)",
        16.80,
        "Both",
        [r"\btsh\b", r"\bthyroid\b", r"\bfree t4\b", r"\bfree t3\b", r"\btsi\b", r"\btrab\b", r"\banti[- ]tpo\b"],
    ),
    (
        "82164",
        "Angiotensin I-Converting Enzyme (ACE)",
        14.61,
        "Both",
        [r"\bace\b", r"\bangiotensin[- ]converting enzyme\b", r"\blysozyme\b"],
    ),
    (
        "86592",
        "Syphilis Test, Non-Treponemal Antibody (RPR / VDRL)",
        4.27,
        "Both",
        [r"\bsyphilis\b", r"\brpr\b", r"\bvdrl\b", r"\bfta[- ]abs\b", r"\btreponem"],
    ),
    (
        "86480",
        "Tuberculosis Test, Cell Mediated Immunity Antigen Response (QuantiFERON-TB Gold / IGRA)",
        61.99,
        "Both",
        [r"\bquantiferon\b", r"\bigra\b", r"\btuberculosis\b", r"\btb\b", r"\bppd\b", r"\bmantoux\b"],
    ),
    (
        "86777",
        "Antibody; Toxoplasma / Infectious Serology",
        14.07,
        "Both",
        [r"\btoxoplasm", r"\bbartonella\b", r"\bcat scratch\b", r"\blyme\b", r"\bborrelia\b", r"\bhiv\b", r"\bcd4\b", r"\bcmv\b", r"\bhsv\b", r"\bvzv\b"],
    ),
    (
        "86038",
        "Antinuclear Antibodies (ANA) / Autoimmune Serology",
        12.11,
        "Both",
        [r"\bana\b", r"\bantinuclear\b", r"\banca\b", r"\brheumatoid factor\b", r"\banti[- ]ccp\b", r"\bdsdna\b", r"\bhla[- ]b27\b", r"\bhla[- ]a29\b"],
    ),
    (
        "86255",
        "Fluorescent Noninfectious Agent Antibody Screen (AQP4-IgG / NMO, MOG-IgG, AChR, Anti-MuSK)",
        12.11,
        "Both",
        [r"\baqp4\b", r"\baquaporin\b", r"\bnmo\b", r"\bmog\b", r"\bachr\b", r"\bacetylcholine receptor\b", r"\bmusk\b", r"\bice pack test\b", r"\brest test\b"],
    ),
    (
        "83020",
        "Hemoglobin Fractionation and Quantitation; Electrophoresis",
        12.88,
        "Both",
        [r"\bhemoglobin electrophoresis\b", r"\bsickle\b", r"\bhb electrophoresis\b"],
    ),
    (
        "81406",
        "Molecular Pathology Procedure, Level 7 (Ophthalmic Gene Sequencing: RB1, PAX6, Retinal Dystrophy)",
        217.56,
        "Outpatient",
        [r"\bgenetic test", r"\bgene panel\b", r"\brb1\b", r"\bpax6\b", r"\bsequencing\b", r"\bkaryotype\b"],
    ),
]


def match_ophtho_cpt(test_name: str) -> CostEstimate | None:
    """Deterministic ophthalmology CPT & exam matcher (2024 CMS Medicare MPFS & CLFS).

    First checks if the requested item is a billable ancillary procedure/imaging/lab test;
    if not, checks if it is a routine ophthalmic exam maneuver bundled in the base CPT 99204 visit ($0).
    Returns None if no rule matches (allowing fallback to CPTFuzzyMatcher or LLM).
    """
    cleaned = test_name.strip()
    for prefix in ("Test to order:", "Question for the patient:"):
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix) :].strip()

    q_lower = cleaned.lower()
    # Strip negated exclusions (e.g., "without gonioscopy", "without a gonioscopy lens") before checking billable procedures
    q_billable = re.sub(r"\b(?:without|excluding)\s+[^.,;)]+", " ", q_lower)

    # Check billable procedures first (index 1..N) so that e.g. "OCT optic nerve" matches OCT
    # rather than "optic nerve exam"
    for cpt_code, proc_name, price, setting, patterns in OPHTHO_CPT_SCHEDULE[1:]:
        for pat in patterns:
            if re.search(pat, q_billable):
                return {
                    "test_name": test_name,
                    "cost": float(price),
                    "method": "cpt_lookup",
                    "cpt_estimate": {
                        "cost": float(price),
                        "cpt_codes": [cpt_code],
                        "procedure_name": proc_name,
                        "setting": setting,
                    },
                    "llm": None,
                    "explanation": f"CMS Medicare CPT match for '{test_name}': ${price:.2f} (CPT {cpt_code}: {proc_name})",
                }

    # Check bundled routine ophthalmic exam maneuvers (index 0)
    bundled_cpt, bundled_name, bundled_price, bundled_setting, bundled_patterns = OPHTHO_CPT_SCHEDULE[0]
    for pat in bundled_patterns:
        if re.search(pat, q_lower):
            return {
                "test_name": test_name,
                "cost": 0.0,
                "method": "cpt_lookup",
                "cpt_estimate": {
                    "cost": 0.0,
                    "cpt_codes": [bundled_cpt],
                    "procedure_name": bundled_name,
                    "setting": bundled_setting,
                },
                "llm": None,
                "explanation": f"Bundled routine ophthalmic examination maneuver '{test_name}': $0.00 marginal charge (covered by base clinic visit CPT 99204)",
            }

    return None


def price_ophtho_test_deterministic(test_name: str) -> CostEstimate:
    """Guaranteed deterministic 2024 CMS Medicare CPT pricing for online budget tracking and offline costing.

    1. Patient questions ('Question for the patient: ...') -> $0.00.
    2. Exact/regex match via `match_ophtho_cpt(test_name)` -> exact 2024 CMS Medicare rate (or $0.00 if 99204-BUNDLED).
    3. Token-overlap fallback against `OPHTHO_CPT_SCHEDULE` procedure names, or standard clinic diagnostic imaging
       fallback (`CPT 92285` External Ocular Photography = $24.63) if completely novel.
    """
    raw = test_name.strip()
    if raw.lower().startswith("question for the patient:"):
        return {
            "test_name": test_name,
            "cost": 0.0,
            "method": "cpt_lookup",
            "cpt_estimate": {
                "cost": 0.0,
                "cpt_codes": ["99204-QUESTION"],
                "procedure_name": "Patient History Inquiry (Included in CPT 99204 Visit)",
                "setting": "Outpatient Clinic",
            },
            "llm": None,
            "explanation": f"Patient history question '{test_name}': $0.00 (bundled in CPT 99204)",
        }

    matched = match_ophtho_cpt(test_name)
    if matched is not None:
        return matched

    # Token-overlap fallback across OPHTHO_CPT_SCHEDULE[1:]
    cleaned = re.sub(r"^test to order:\s*", "", raw, flags=re.IGNORECASE).lower()
    query_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", cleaned) if t not in {"test", "order", "the", "and", "with", "for", "eye", "left", "right", "bilateral", "both", "evaluation", "assessment"}}
    best_score = 0
    best_entry = None
    for cpt_code, proc_name, price, setting, _ in OPHTHO_CPT_SCHEDULE[1:]:
        proc_tokens = set(re.findall(r"[a-z0-9]{3,}", proc_name.lower()))
        overlap = len(query_tokens & proc_tokens)
        if overlap > best_score:
            best_score = overlap
            best_entry = (cpt_code, proc_name, price, setting)

    if best_entry is not None and best_score >= 1:
        cpt_code, proc_name, price, setting = best_entry
        return {
            "test_name": test_name,
            "cost": float(price),
            "method": "cpt_lookup",
            "cpt_estimate": {
                "cost": float(price),
                "cpt_codes": [cpt_code],
                "procedure_name": proc_name,
                "setting": setting,
            },
            "llm": None,
            "explanation": f"CMS Medicare token-matched CPT for '{test_name}': ${price:.2f} (CPT {cpt_code}: {proc_name})",
        }

    # Default Medicare clinic diagnostic test fallback (CPT 92285 External Ocular Photography = $24.63)
    return {
        "test_name": test_name,
        "cost": 24.63,
        "method": "cpt_lookup",
        "cpt_estimate": {
            "cost": 24.63,
            "cpt_codes": ["92285"],
            "procedure_name": "External Ocular Photography / Unlisted Ophthalmic Clinic Test",
            "setting": "Outpatient Clinic",
        },
        "llm": None,
        "explanation": f"CMS Medicare fallback clinic test rate for '{test_name}': $24.63 (CPT 92285)",
    }


def export_ophtho_chargemaster_excel(output_path: str | Path) -> Path:
    """Export the 2024 CMS Medicare Ophthalmology CPT schedule in the exact Excel format expected by SDBench CPTFuzzyMatcher."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Note: CPTFuzzyMatcher._load_and_process_charge_data requires Gross Charge > 0 for all rows
    # in the Excel sheet, so we export all positive-charge billable CPT rows plus CPT 99204.
    rows = [
        {
            "Procedure Code (CPT / HCPCS)": "99204",
            "Procedure Name": "Office or Other Outpatient Visit, New Patient, Moderate MDM (45-59 min; Includes History & Routine Ophthalmic Exam)",
            "Gross Charge": CMS_CPT_99204_VISIT_COST_USD,
            "Hospital Inpatient / Outpatient / Both": "Outpatient",
        },
    ]

    for cpt_code, proc_name, price, setting, _ in OPHTHO_CPT_SCHEDULE[1:]:
        rows.append(
            {
                "Procedure Code (CPT / HCPCS)": cpt_code,
                "Procedure Name": proc_name,
                "Gross Charge": float(price),
                "Hospital Inpatient / Outpatient / Both": setting,
            }
        )

    df = pd.DataFrame(rows)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # Write 4 metadata rows at the top (skiprows=4 in CPTFuzzyMatcher)
        meta_df = pd.DataFrame(
            [
                ["2024 CMS Medicare Physician Fee Schedule (MPFS Non-Facility) & Clinical Laboratory Fee Schedule (CLFS)"],
                ["Single Payer Perspective: US Medicare National Non-Facility Payment Rates (Base Visit CPT 99204 = $167.10)"],
                ["Generated for Sequential Diagnosis in Ophthalmology (arXiv:2510.22414)"],
                [""],
            ]
        )
        meta_df.to_excel(writer, sheet_name="Charge Description Master", index=False, header=False, startrow=0)
        df.to_excel(writer, sheet_name="Charge Description Master", index=False, startrow=4)

    return output_path


if __name__ == "__main__":
    default_xlsx = Path(
        str(Path(__file__).resolve().parents[2] / "data" / "costing_data" / "ophtho_cpt_chargemaster.xlsx")
    )
    export_ophtho_chargemaster_excel(default_xlsx)
    print(f"Exported 2024 CMS Medicare Ophthalmology CPT Schedule to {default_xlsx}")
