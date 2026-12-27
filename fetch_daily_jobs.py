import json
import math
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html import unescape
from urllib.parse import quote

import numpy as np
import requests
from sentence_transformers import CrossEncoder, SentenceTransformer

# ==============================================================================
# 1. FOUR INDEPENDENT CAREER TRACKS (Multi-Track Reference Profiles)
#    Strictly aligned with verified background (no completed PhD, no Agile/Scrum)
# ==============================================================================
TRACK_PROFILES = {
    "Computational Structural Engineering & Python": (
        "M.Sc. Structural Engineering and officially recognized Ingenieur in Baden-Württemberg "
        "with doctoral-level research in tensegrity and spatial structures. Strong expertise in "
        "structural analysis, finite element method (FEM), matrix structural analysis, structural "
        "optimization, space frames, Formex algebra, Eurocode 3 buckling design, and automated "
        "parametric modeling. Hands-on software development in Python (NumPy, SciPy, NetworkX, "
        "SymPy, FastAPI, PySide6, Plotly, ezdxf), C++, MATLAB, SAP2000, ETABS, RFEM, ABAQUS, "
        "ANSYS, AutoCAD, and AutoLISP. Tragwerksplanung, Statik, Berechnungsingenieur, "
        "Finite-Elemente-Methode, Strukturoptimierung, parametrische Modellierung."
    ),
    "ESG, Embodied Carbon & Construction Digitization": (
        "M.A. in Business Management specializing in IT Management and Digital Leadership "
        "(thesis on AI-based ESG measurement using Python NLP, FinBERT-ESG, and econometrics) "
        "combined with structural engineering background. Experience building Python and AI "
        "automation for Building Information Modeling (BIM, IFC, DIN 276 cost transparency, IDS 1.0 "
        "validation), embodied carbon accounting, ÖKOBAUDAT lifecycle assessment (LCA, Module D), "
        "decarbonization of steel and civil structures, Power BI, SQL, and technical business "
        "development. Ökobilanzierung, Nachhaltiges Bauen, CO2-Bilanzierung, Digitalisierung "
        "im Bauwesen, ESG-Datenanalyse."
    ),
    "Civil Infrastructure, Supervision & Water Resources": (
        "Over 10 years of engineering experience in regional water resources management, dam "
        "safety and stability monitoring, river regulation, floodplain and riverbed delineation "
        "using HEC-RAS and GIS, and bridge and hydraulic infrastructure projects. 13 years in "
        "construction supervision, structural execution, and project management, plus 7 years as "
        "an Official Judicial Expert (Gutachter) in road and construction engineering and "
        "engineering insurance loss assessment. Wasserwirtschaft, Wasserbau, Hochwasserschutz, "
        "Infrastrukturprojektmanagement, Bauüberwachung, Brückenbau, technischer Gutachter."
    ),
    "Applied Research & Engineering Data Science": (
        "Interdisciplinary research engineer bridging structural mechanics, computational "
        "modeling, mathematical and metaheuristic optimization (Ant Colony Optimization, hybrid "
        "optimization), Python scientific computing, NLP, machine learning (scikit-learn, Pandas), "
        "and sustainability analytics. Former university lecturer in Structural Analysis, "
        "Geotechnics, Concrete Technology, and Construction Management. Seeking applied research "
        "engineer, wissenschaftlicher Mitarbeiter, PhD researcher, or engineering data scientist "
        "roles in Germany and Europe."
    ),
}

TRACK_TO_DASHBOARD_DOMAIN = {
    "Computational Structural Engineering & Python": "Computational Modeling",
    "ESG, Embodied Carbon & Construction Digitization": "ESG & Carbon Optimization",
    "Civil Infrastructure, Supervision & Water Resources": "Civil & Water Engineering",
    "Applied Research & Engineering Data Science": "Research & Engineering",
}

# ==============================================================================
# 2. SEARCH QUERIES & MARKET FILTERS (Germany & Europe)
# ==============================================================================
BA_QUERIES = [
    "Structural Engineer",
    "Computational Engineer",
    "Finite Element",
    "Berechnungsingenieur Python",
    "Tragwerksplaner",
    "BIM IFC Python",
    "ESG Carbon LCA Construction",
    "Ökobilanzierung Bau",
    "Water Resources Engineer",
    "Wasserbau HEC-RAS GIS",
    "Wissenschaftlicher Mitarbeiter Bauingenieur",
    "Engineering Data Scientist",
]

EURAXESS_FEEDS = [
    "https://euraxess.ec.europa.eu/jobs/rss?keywords=structural+engineering",
    "https://euraxess.ec.europa.eu/jobs/rss?keywords=computational+mechanics+python",
    "https://euraxess.ec.europa.eu/jobs/rss?keywords=finite+element+optimization",
    "https://euraxess.ec.europa.eu/jobs/rss?keywords=embodied+carbon+LCA+construction",
    "https://euraxess.ec.europa.eu/jobs/rss?keywords=water+resources+hydraulic+GIS",
    "https://euraxess.ec.europa.eu/jobs/rss?keywords=BIM+IFC+digital+construction",
]

SOUTH_WEST_GERMANY = [
    "mannheim", "heidelberg", "stuttgart", "karlsruhe", "frankfurt",
    "munich", "münchen", "freiburg", "darmstadt", "wiesbaden",
    "mainz", "nürnberg", "nuremberg", "augsburg", "ulm", "heilbronn",
    "ludwigshafen", "tübingen", "reutlingen", "offenbach", "pforzheim",
    "baden-württemberg", "bayern", "bavaria", "hessen", "hesse", "rheinland-pfalz",
]

EUROPE_PREFERRED = [
    "germany", "deutschland", "switzerland", "schweiz", "zurich", "zürich",
    "basel", "lausanne", "austria", "österreich", "vienna", "wien", "graz",
    "netherlands", "delft", "amsterdam", "eindhoven", "luxembourg",
    "belgium", "denmark", "sweden", "norway", "france", "europe", "remote",
]

# Gatekeeper regex patterns
RE_GERMAN_C1 = re.compile(
    r"(verhandlungssicher\w*\s+deutsch|deutsch\w*\s+(auf\s+)?(c1|c2|muttersprach)|"
    r"(c1|c2)\s*[-/]?\s*(niveau|level)?\s*(in\s+)?deutsch|"
    r"flie(?:ß|ss)end\w*\s+deutsch|sehr\s+gute\s+deutschkenntnisse|"
    r"fluent\s+german|german\s+(at\s+)?(c1|c2|native)\s+level|"
    r"business\s+fluent\s+german|muttersprachlich\w*\s+deutsch)",
    re.IGNORECASE,
)

RE_GERMAN_PLUS = re.compile(
    r"(deutsch\w*\s+(ist\s+)?von\s+vorteil|german\s+is\s+a\s+plus|"
    r"basic\s+german|english\s+is\s+(our\s+)?(working|company|main)\s+language|"
    r"working\s+language\s*:?\s*english|no\s+german\s+required)",
    re.IGNORECASE,
)

RE_ENGLISH_SIGNAL = re.compile(
    r"(working\s+language\s*(is\s*)?english|fluent\s+english|english\s+speaking|"
    r"international\s+team|english\s*\(c1|english\s*\(b2|very\s+good\s+english)",
    re.IGNORECASE,
)

RE_PHD_REQUIRED = re.compile(
    r"(abgeschlossene\s+promotion|erfolgreich\s+abgeschlossene\s+promotion|"
    r"phd\s+(degree\s+)?(is\s+)?required|must\s+hold\s+a\s+phd|"
    r"doctorate\s+(is\s+)?required|completed\s+phd)",
    re.IGNORECASE,
)

RE_BAUVORLAGE_HOAI = re.compile(
    r"(bauvorlageberechtigung|hoai\s+leistungsphasen\s+1\s*(bis|-|–)\s*9|"
    r"lp\s*1\s*(bis|-|–)\s*9\s+hoai|vob\s*/\s*b\s+und\s+vob\s*/\s*c)",
    re.IGNORECASE,
)

RE_SCRUM_PURE = re.compile(
    r"(certified\s+scrum\s+master|agile\s+coach|scrum\s+master)",
    re.IGNORECASE,
)


def clean_html(raw: str) -> str:
    if not raw:
        return ""
    text = re.sub(r"<[^>]+>", " ", unescape(raw))
    return re.sub(r"\s+", " ", text).strip()


# ==============================================================================
# 3. STAGE 1: DATA INGESTION (Arbeitnow + Bundesagentur + EURAXESS)
# ==============================================================================
def fetch_arbeitnow(max_pages: int = 3) -> list[dict]:
    jobs = []
    for page in range(1, max_pages + 1):
        try:
            resp = requests.get(
                f"https://www.arbeitnow.com/api/job-board-api?page={page}",
                timeout=20,
            )
            resp.raise_for_status()
            data = resp.json().get("data", [])
            if not data:
                break
            for item in data:
                title = (item.get("title") or "").strip()
                desc = clean_html(item.get("description", ""))
                location = item.get("location") or "Germany"
                tags = ", ".join(item.get("tags") or [])
                full_text = f"{title}. Tags: {tags}. {desc}"
                jobs.append({
                    "id": f"an-{str(item.get('slug', ''))[:32]}",
                    "title": title,
                    "organization": item.get("company_name") or "Unknown",
                    "city": location.split(",")[0].strip(),
                    "country": "Germany",
                    "contractType": ", ".join(item.get("job_types") or ["Full-time"]),
                    "seniority": "Experienced / Specialist",
                    "rawText": full_text,
                    "requirements": " ".join(desc.split()[:50]) + ("..." if len(desc.split()) > 50 else ""),
                    "deadline": "",
                    "applyUrl": item.get("url") or "",
                    "source": "Arbeitnow",
                    "isRemote": bool(item.get("remote")),
                })
        except Exception as exc:
            print(f"[Warn] Arbeitnow page {page}: {exc}")
            break
    return jobs


def fetch_bundesagentur() -> list[dict]:
    jobs = []
    headers = {"X-API-Key": "jobboerse-jobsuche", "User-Agent": "EuroCareerHub/2.0"}
    seen_refs = set()

    for query in BA_QUERIES:
        url = (
            "https://rest.arbeitsagentur.de/jobboerse/jobsuche-service/pc/v4/jobs"
            f"?was={quote(query)}&size=25&page=1&veroeffentlichtseit=7"
        )
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            resp.raise_for_status()
            for item in resp.json().get("stellenangebote", []):
                ref = item.get("refnr")
                if not ref or ref in seen_refs:
                    continue
                seen_refs.add(ref)
                title = (item.get("titel") or "").strip()
                org = item.get("arbeitgeber") or "Unknown"
                ort_obj = item.get("arbeitsort") or {}
                city = ort_obj.get("ort") or "Germany"
                region = ort_obj.get("region") or ""
                country = ort_obj.get("land") or "Germany"
                beruf = item.get("beruf") or ""
                apply_url = (
                    item.get("externeUrl")
                    or f"https://www.arbeitsagentur.de/jobsuche/jobdetail/{ref}"
                )
                full_text = f"{title}. Profession: {beruf}. Search context: {query}. Location: {city}, {region}, {country}."
                jobs.append({
                    "id": f"ba-{ref}",
                    "title": title,
                    "organization": org,
                    "city": city,
                    "country": country,
                    "contractType": "Full-time",
                    "seniority": "Experienced / Specialist",
                    "rawText": full_text,
                    "requirements": f"Role: {beruf or title} | Query match: {query}",
                    "deadline": "",
                    "applyUrl": apply_url,
                    "source": "Arbeitsagentur",
                    "isRemote": False,
                })
        except Exception as exc:
            print(f"[Warn] Arbeitsagentur query '{query}': {exc}")
    return jobs


def fetch_euraxess() -> list[dict]:
    jobs = []
    seen_links = set()
    headers = {"User-Agent": "EuroCareerHub/2.0 (Research Job Aggregator)"}

    for feed_url in EURAXESS_FEEDS:
        try:
            resp = requests.get(feed_url, headers=headers, timeout=25)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)

            # Support both RSS <item> and Atom <entry>
            items = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
            for idx, elem in enumerate(items[:20]):
                def get_tag(names):
                    for n in names:
                        node = elem.find(n)
                        if node is not None and node.text:
                            return node.text.strip()
                    return ""

                title = clean_html(get_tag(["title", "{http://www.w3.org/2005/Atom}title"]))
                link = get_tag(["link", "{http://www.w3.org/2005/Atom}id"])
                if not link:
                    link_node = elem.find("{http://www.w3.org/2005/Atom}link")
                    if link_node is not None:
                        link = link_node.attrib.get("href", "")
                if not title or link in seen_links:
                    continue
                seen_links.add(link)

                desc = clean_html(
                    get_tag([
                        "description",
                        "{http://www.w3.org/2005/Atom}summary",
                        "{http://www.w3.org/2005/Atom}content",
                    ])
                )

                # Heuristic extraction of country/deadline from EURAXESS description
                country = "Europe"
                for c in ["Germany", "Switzerland", "Austria", "Netherlands", "Belgium", "Denmark", "Sweden", "France", "Luxembourg"]:
                    if c.lower() in desc.lower() or c.lower() in title.lower():
                        country = c
                        break

                deadline_match = re.search(r"(\d{1,2}\s+[A-Za-z]{3,9}\s+202\d|\d{4}-\d{2}-\d{2})", desc)
                deadline = deadline_match.group(1) if deadline_match else ""

                org_match = re.search(r"(University|Universität|Technische Universität|Fraunhofer|ETH|EPFL|TU\s+\w+|Helmholtz|Max Planck|Institute)[^.,;]{0,50}", f"{title} {desc}")
                org = org_match.group(0).strip() if org_match else "European Research Institution"

                jobs.append({
                    "id": f"eu-{abs(hash(link)) % 10**9}-{idx}",
                    "title": title,
                    "organization": org,
                    "city": country,
                    "country": country,
                    "contractType": "Research / Academic",
                    "seniority": "Researcher / PhD / Specialist",
                    "rawText": f"{title}. Organization: {org}. Country: {country}. {desc}",
                    "requirements": " ".join(desc.split()[:50]) + ("..." if len(desc.split()) > 50 else ""),
                    "deadline": deadline,
                    "applyUrl": link,
                    "source": "EURAXESS",
                    "isRemote": False,
                })
        except Exception as exc:
            print(f"[Warn] EURAXESS feed '{feed_url}': {exc}")
    return jobs


# ==============================================================================
# 4. GERMAN MARKET GATEKEEPER (Hard & Soft Knock-out Rules)
# ==============================================================================
def evaluate_gatekeeper(job: dict) -> dict:
    text = job["rawText"]
    loc = f"{job['city']} {job['country']}".lower()

    penalty = 0.0
    flags = []

    has_c1 = bool(RE_GERMAN_C1.search(text))
    german_optional = bool(RE_GERMAN_PLUS.search(text))
    has_english = bool(RE_ENGLISH_SIGNAL.search(text)) or job["source"] == "EURAXESS"

    # Hard German C1 knock-out unless working language is explicitly English
    if has_c1 and not german_optional:
        penalty += 35.0
        flags.append("German C1/Native Required (-35)")
        lang_label = "German (C1+ Required)"
    elif has_english and not has_c1:
        lang_label = "English"
    elif german_optional:
        lang_label = "English (German Plus)"
    else:
        lang_label = "English / German"

    # Completed PhD strictly required (ABD / proposal defended, dissertation not defended)
    if RE_PHD_REQUIRED.search(text):
        penalty += 25.0
        flags.append("Completed PhD Required (-25)")

    # German local building-permit signing authority / full HOAI LP 1-9
    if RE_BAUVORLAGE_HOAI.search(text):
        penalty += 22.0
        flags.append("Bauvorlageberechtigung / Full HOAI (-22)")

    # Pure Scrum Master / Agile Coach roles
    if RE_SCRUM_PURE.search(text):
        penalty += 30.0
        flags.append("Agile/Scrum Role (-30)")

    # Region & Language bonuses
    region_bonus = 0.0
    if any(city in loc for city in SOUTH_WEST_GERMANY):
        region_bonus = 5.0
    elif any(c in loc for c in EUROPE_PREFERRED) or job.get("isRemote"):
        region_bonus = 2.5

    lang_bonus = 4.0 if (has_english and not has_c1) else (2.0 if german_optional else 0.0)

    return {
        "penalty": penalty,
        "flags": flags,
        "languages": lang_label,
        "regionBonus": region_bonus,
        "langBonus": lang_bonus,
    }


# ==============================================================================
# 5. STAGE 2 & STAGE 3: MULTILINGUAL E5 BI-ENCODER + CROSS-ENCODER RERANKER
# ==============================================================================
def calibrate_e5_cosine(sim: float) -> float:
    """
    intfloat/multilingual-e5-small produces compressed high cosine similarities
    (typical unrelated pairs ~0.73, strong domain matches ~0.85-0.90).
    Map [0.74, 0.89] linearly into [0, 100].
    """
    low, high = 0.74, 0.89
    normalized = (sim - low) / (high - low)
    return max(0.0, min(100.0, normalized * 100.0))


def sigmoid_to_100(logit: float) -> float:
    """Convert Cross-Encoder raw logit to a 0-100 relevance probability."""
    logit = max(-15.0, min(15.0, float(logit)))
    return (1.0 / (1.0 + math.exp(-logit))) * 100.0


def run_transformer_pipeline(jobs: list[dict], top_k_rerank: int = 45) -> list[dict]:
    if not jobs:
        return []

    print(f"[Stage 2] Loading Bi-Encoder: intfloat/multilingual-e5-small for {len(jobs)} jobs...")
    bi_encoder = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")

    track_names = list(TRACK_PROFILES.keys())
    track_queries = [f"query: {TRACK_PROFILES[name]}" for name in track_names]
    track_embs = bi_encoder.encode(
        track_queries,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    job_passages = [f"passage: {j['rawText'][:1200]}" for j in jobs]
    job_embs = bi_encoder.encode(
        job_passages,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # Cosine similarity matrix: shape (num_jobs, 4)
    sim_matrix = np.matmul(job_embs, track_embs.T)

    stage2_candidates = []
    for idx, job in enumerate(jobs):
        sims = sim_matrix[idx]
        best_track_idx = int(np.argmax(sims))
        best_track = track_names[best_track_idx]
        raw_sim = float(sims[best_track_idx])
        e5_score = calibrate_e5_cosine(raw_sim)

        gk = evaluate_gatekeeper(job)
        # Preliminary Stage 2 score used to select Top-K candidates for Stage 3
        prelim_score = e5_score + gk["regionBonus"] + gk["langBonus"] - (0.6 * gk["penalty"])

        job_copy = dict(job)
        job_copy["_gatekeeper"] = gk
        job_copy["bestTrack"] = best_track
        job_copy["semanticRawSim"] = round(raw_sim, 4)
        job_copy["semanticScore"] = round(e5_score, 1)
        job_copy["_prelim"] = prelim_score
        stage2_candidates.append(job_copy)

    stage2_candidates.sort(key=lambda x: x["_prelim"], reverse=True)
    shortlist = stage2_candidates[:top_k_rerank]

    # Stage 3: Multilingual Cross-Encoder Reranking on Top-K shortlist
    print(f"[Stage 3] Loading Cross-Encoder: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 for top {len(shortlist)} jobs...")
    try:
        reranker = CrossEncoder(
            "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
            max_length=512,
            device="cpu",
        )
        pairs = [
            (TRACK_PROFILES[j["bestTrack"]], j["rawText"][:1400])
            for j in shortlist
        ]
        logits = reranker.predict(pairs, batch_size=16, show_progress_bar=False)
        use_reranker = True
    except Exception as exc:
        print(f"[Warn] Cross-Encoder failed ({exc}); falling back to Stage 2 scores.")
        logits = [0.0] * len(shortlist)
        use_reranker = False

    now_iso = datetime.now(timezone.utc).isoformat()
    final_results = []

    for j, logit in zip(shortlist, logits):
        gk = j["_gatekeeper"]
        ce_score = sigmoid_to_100(logit) if use_reranker else j["semanticScore"]

        # Blend Bi-Encoder (40%) + Cross-Encoder (60%) + Bonuses - Gatekeeper Penalty
        blended = (0.40 * j["semanticScore"]) + (0.60 * ce_score)
        final_score = round(
            max(0.0, min(100.0, blended + gk["regionBonus"] + gk["langBonus"] - gk["penalty"]))
        )

        flag_str = f" | Flags: {', '.join(gk['flags'])}" if gk["flags"] else ""
        notes = (
            f"Track: {j['bestTrack']} | E5: {j['semanticScore']} | "
            f"CrossEncoder: {round(ce_score, 1)} | Source: {j['source']}{flag_str}"
        )

        final_results.append({
            "id": j["id"],
            "title": j["title"],
            "organization": j["organization"],
            "city": j["city"],
            "country": j["country"],
            "domain": TRACK_TO_DASHBOARD_DOMAIN[j["bestTrack"]],
            "bestTrack": j["bestTrack"],
            "languages": gk["languages"],
            "contractType": j["contractType"],
            "seniority": j["seniority"],
            "requirements": j["requirements"],
            "deadline": j["deadline"],
            "applyUrl": j["applyUrl"],
            "fitScore": final_score,
            "semanticScore": j["semanticScore"],
            "rerankScore": round(ce_score, 1),
            "knockoutFlags": gk["flags"],
            "status": "New Match",
            "lastFollowUp": "",
            "nextStep": "Review match & draft anti-cliché cover letter",
            "notes": notes,
            "source": j["source"],
            "fetchedAt": now_iso,
        })

    final_results.sort(key=lambda x: x["fitScore"], reverse=True)
    return final_results


# ==============================================================================
# 6. MAIN ENTRYPOINT
# ==============================================================================
def main():
    raw_jobs = fetch_arbeitnow(max_pages=3) + fetch_bundesagentur() + fetch_euraxess()
    print(f"[Stage 1] Total fetched before deduplication: {len(raw_jobs)}")

    # Deduplicate by normalized (title, organization), keeping the richer description
    unique = {}
    for job in raw_jobs:
        key = (job["title"].lower().strip(), job["organization"].lower().strip())
        if not key[0]:
            continue
        if key not in unique or len(job["rawText"]) > len(unique[key]["rawText"]):
            unique[key] = job

    deduped = list(unique.values())
    print(f"[Stage 1] Unique jobs entering Stage 2: {len(deduped)}")

    ranked = run_transformer_pipeline(deduped, top_k_rerank=45)

    # Primary priority list (>= 90%); ensure at least top 25 solid matches (>= 65%) are exposed
    priority_90 = [j for j in ranked if j["fitScore"] >= 90]
    selected = priority_90 if len(priority_90) >= 8 else [j for j in ranked if j["fitScore"] >= 65][:25]

    payload = {
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "modelPipeline": {
            "stage1": "Arbeitnow + Arbeitsagentur + EURAXESS + German Market Gatekeeper",
            "stage2": "intfloat/multilingual-e5-small (4-Track Max-Pooling)",
            "stage3": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        },
        "totalScanned": len(deduped),
        "priority90Count": len(priority_90),
        "jobs": selected,
    }

    with open("daily_jobs.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(
        f"[Done] Saved {len(selected)} jobs "
        f"({len(priority_90)} matches >= 90%) to daily_jobs.json"
    )


if __name__ == "__main__":
    main()
