import json
import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html import unescape
from urllib.parse import quote

import numpy as np
import requests
from sentence_transformers import CrossEncoder, SentenceTransformer

# ==============================================================================
# 1. MULTI-PROTOTYPE 4-TRACK PROFILES (English + German Focused Sub-Prototypes)
#    Using focused 25-40 word prototypes instead of one long biography fixes
#    asymmetric dilution in E5 Bi-Encoder & mMARCO Cross-Encoder scoring.
# ==============================================================================
TRACK_PROTOTYPES = {
    "Computational Structural Engineering & Python": [
        (
            "Structural Engineer and Berechnungsingenieur specializing in finite element method (FEM), "
            "matrix structural analysis, Eurocode 3 steel design, space frames, tensegrity, and "
            "structural optimization using Python, SAP2000, RFEM, ANSYS, and ABAQUS."
        ),
        (
            "Computational Engineer and Structural Software Developer building automated parametric "
            "modeling, CAD/DXF generation, and numerical simulation tools in Python (NumPy, SciPy, "
            "NetworkX, SymPy, FastAPI, PySide6, Plotly), C++, and MATLAB."
        ),
        (
            "Tragwerksplaner und Statiker für Ingenieurbau, Stahlbau und Strukturoptimierung mit "
            "Finite-Elemente-Methode (FEM), RFEM, ANSYS, AutoCAD und Python-Automatisierung."
        ),
    ],
    "ESG, Embodied Carbon & Construction Digitization": [
        (
            "Sustainability, LCA, and Embodied Carbon Specialist in construction and civil engineering "
            "focusing on ÖKOBAUDAT, Module D carbon accounting, life cycle assessment (DIN EN 15978), "
            "decarbonization of structures, and ESG reporting."
        ),
        (
            "BIM Automation and Construction Digitization Engineer using Python and AI for IFC "
            "model processing, DIN 276 cost transparency, IDS 1.0 validation, digital twin workflows, "
            "and engineering data pipelines."
        ),
        (
            "ESG Data Analyst and Technical Business Development Specialist with M.A. in Business "
            "Management (IT Management & Digital Leadership), Python NLP (FinBERT-ESG), econometrics, "
            "SQL, Power BI, and sustainability strategy."
        ),
    ],
    "Civil Infrastructure, Supervision & Water Resources": [
        (
            "Water Resources and Hydraulic Engineer with 10+ years of experience in dam safety and "
            "stability, river regulation, floodplain and riverbed delineation using HEC-RAS and GIS, "
            "and flood protection infrastructure."
        ),
        (
            "Civil Infrastructure Project Manager and Construction Supervision Engineer (Ingenieur) "
            "with 13 years of experience in structural execution, bridge infrastructure, quality "
            "control, technical inspection, and judicial expert assessment (Gutachter)."
        ),
        (
            "Bauingenieur für Wasserwirtschaft, Wasserbau, Hochwasserschutz, Infrastrukturprojekte, "
            "Bauüberwachung, Brückenbau und technische Begutachtung mit HEC-RAS und GIS."
        ),
    ],
    "Applied Research & Engineering Data Science": [
        (
            "Research Engineer and Wissenschaftlicher Mitarbeiter in structural mechanics, "
            "computational modeling, mathematical and metaheuristic optimization (Ant Colony "
            "Optimization), spatial structures, and scientific computing in Python."
        ),
        (
            "Engineering Data Scientist and Machine Learning Engineer applying Python, scikit-learn, "
            "Pandas, NLP, statistical modeling, and optimization algorithms to engineering, "
            "industrial, ESG, and sustainability datasets."
        ),
        (
            "PhD Researcher or Applied Research Associate in civil engineering, computational "
            "mechanics, digital construction (BIM/IFC), sustainable structures, or water resources."
        ),
    ],
}

# Compact track summaries for Cross-Encoder query side (optimal length for mMARCO)
TRACK_CE_QUERIES = {
    "Computational Structural Engineering & Python": (
        "Structural Engineer, Computational Modeling, FEM, Matrix Analysis, Structural Optimization, "
        "Eurocode 3, Python, RFEM, ANSYS, ABAQUS, Tragwerksplanung, Statik, Berechnungsingenieur"
    ),
    "ESG, Embodied Carbon & Construction Digitization": (
        "ESG Analytics, Embodied Carbon, LCA, ÖKOBAUDAT, Sustainability in Construction, BIM, IFC, "
        "DIN 276, Python Automation, Business Management, Ökobilanzierung, Nachhaltiges Bauen"
    ),
    "Civil Infrastructure, Supervision & Water Resources": (
        "Civil Engineer, Water Resources, Hydraulic Engineering, HEC-RAS, GIS, Dam Safety, "
        "Floodplain Modeling, Construction Supervision, Infrastructure Project Management, Wasserbau"
    ),
    "Applied Research & Engineering Data Science": (
        "Applied Research Engineer, Wissenschaftlicher Mitarbeiter, PhD Researcher, Engineering "
        "Data Scientist, Python, Machine Learning, NLP, Numerical Optimization, Computational Mechanics"
    ),
}

TRACK_TO_DASHBOARD_DOMAIN = {
    "Computational Structural Engineering & Python": "Computational Modeling",
    "ESG, Embodied Carbon & Construction Digitization": "ESG & Carbon Optimization",
    "Civil Infrastructure, Supervision & Water Resources": "Civil & Water Engineering",
    "Applied Research & Engineering Data Science": "Research & Engineering",
}

# ==============================================================================
# 2. HIGH-RECALL SEARCH QUERIES (Short 1-2 Word Queries for Arbeitsagentur AND Logic)
# ==============================================================================
BA_QUERIES = [
    # Structural & FEM (DE + EN)
    "Structural Engineer",
    "Berechnungsingenieur",
    "Tragwerksplaner",
    "Statiker",
    "Finite Elemente",
    "FEM Ingenieur",
    "Computational Engineer",
    "Simulationsingenieur",
    # BIM, ESG & Carbon
    "BIM Ingenieur",
    "ESG Analyst",
    "Nachhaltigkeit Bau",
    "Ökobilanzierung",
    "Carbon Engineer",
    "Sustainability Engineer",
    # Water & Civil Infrastructure
    "Wasserbau",
    "Wasserwirtschaft",
    "Bauingenieur Infrastruktur",
    "Water Engineer",
    # Research, Python & Engineering Data Science
    "Wissenschaftlicher Mitarbeiter Bauingenieur",
    "Python Ingenieur",
    "Data Scientist",
]

# EURAXESS: broad base feed + crisp single-keyword RSS feeds (avoid multi-word 0-hit queries)
EURAXESS_FEEDS = [
    "https://euraxess.ec.europa.eu/jobs/rss",
    "https://euraxess.ec.europa.eu/jobs/rss?keywords=structural",
    "https://euraxess.ec.europa.eu/jobs/rss?keywords=civil+engineering",
    "https://euraxess.ec.europa.eu/jobs/rss?keywords=computational",
    "https://euraxess.ec.europa.eu/jobs/rss?keywords=sustainability",
    "https://euraxess.ec.europa.eu/jobs/rss?keywords=water",
    "https://euraxess.ec.europa.eu/jobs/rss?keywords=python",
]

# Core verifiable skills for hybrid skill-anchor verification (up to +8 pts)
SKILL_ANCHORS = {
    "Computational Structural Engineering & Python": [
        "python", "fem", "finite element", "finite-elemente", "statik", "tragwerks",
        "eurocode", "rfem", "ansys", "abaqus", "sap2000", "etabs", "structural",
        "optimization", "optimierung", "parametric", "berechnungsingenieur", "simulation",
        "matlab", "c++", "autocad", "cad", "mechanics", "mechanik",
    ],
    "ESG, Embodied Carbon & Construction Digitization": [
        "esg", "lca", "carbon", "co2", "ökobilanz", "ökobaudat", "sustainability",
        "nachhaltig", "bim", "ifc", "din 276", "decarbon", "climate", "python",
        "power bi", "sql", "nlp", "digitalisierung", "business development", "strategy",
    ],
    "Civil Infrastructure, Supervision & Water Resources": [
        "water", "wasserbau", "wasserwirtschaft", "hydraulic", "hydrolog", "flood",
        "hochwasser", "hec-ras", "gis", "dam", "bridge", "brücke", "bauingenieur",
        "civil engineer", "infrastructure", "infrastruktur", "bauüberwachung",
        "supervision", "gutachter", "project management", "projektmanagement",
    ],
    "Applied Research & Engineering Data Science": [
        "research", "forschung", "wissenschaftlich", "phd", "doctoral", "promotion",
        "python", "data scien", "machine learning", "nlp", "optimization", "algorithm",
        "modeling", "modellierung", "simulation", "numerical", "scikit-learn", "pandas",
    ],
}

SOUTH_WEST_GERMANY = [
    "mannheim", "heidelberg", "stuttgart", "karlsruhe", "frankfurt",
    "munich", "münchen", "freiburg", "darmstadt", "wiesbaden",
    "mainz", "nürnberg", "nuremberg", "augsburg", "ulm", "heilbronn",
    "ludwigshafen", "tübingen", "reutlingen", "offenbach", "pforzheim",
    "kaiserslautern", "speyer", "worms", "weinheim", "walldorf", "esslingen",
    "böblingen", "sindelfingen", "baden-württemberg", "bayern", "bavaria",
    "hessen", "hesse", "rheinland-pfalz",
]

EUROPE_PREFERRED = [
    "germany", "deutschland", "switzerland", "schweiz", "zurich", "zürich",
    "basel", "lausanne", "austria", "österreich", "vienna", "wien", "graz",
    "netherlands", "delft", "amsterdam", "eindhoven", "luxembourg",
    "belgium", "denmark", "sweden", "norway", "france", "europe", "emea", "remote",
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
    r"international\s+team|english\s*\(c1|english\s*\(b2|very\s+good\s+english|"
    r"english\s+proficiency|good\s+command\s+of\s+english)",
    re.IGNORECASE,
)

RE_PHD_REQUIRED = re.compile(
    r"(abgeschlossene\s+promotion|erfolgreich\s+abgeschlossene\s+promotion|"
    r"phd\s+(degree\s+)?(is\s+)?required|must\s+hold\s+a\s+phd|"
    r"doctorate\s+(is\s+)?required|completed\s+phd|postdoc|post-doctoral)",
    re.IGNORECASE,
)

RE_BAUVORLAGE_HOAI = re.compile(
    r"(bauvorlageberechtigung|hoai\s+leistungsphasen\s+1\s*(bis|-|–)\s*9|"
    r"lp\s*1\s*(bis|-|–)\s*9\s+hoai|vob\s*/\s*b\s+und\s+vob\s*/\s*c)",
    re.IGNORECASE,
)

RE_SCRUM_PURE = re.compile(
    r"(certified\s+scrum\s+master|agile\s+coach|\bscrum\s+master\b)",
    re.IGNORECASE,
)

# Pre-filter noise titles (sales, nursing, warehouse, drivers, etc.) before transformer
RE_IRRELEVANT_TITLE = re.compile(
    r"(\bpflege|\bkrankenpfleg|\blager|\bverkäufer|\bvertriebsmitarbeiter|"
    r"\bkassierer|\bfahrer\b|\bkoch\b|\bkellner|\breinigung|\bfriseur|"
    r"\bmechatroniker\b|\belektriker\b|\bheizungsbauer|\bmaler\b|\bdachdecker|"
    r"\baccount\s+executive|\bsales\s+representative|\bcustomer\s+support|"
    r"\brecruiter\b|\bhr\s+manager|\bmarketing\s+intern|\bpraktikant|\bwerkstudent|"
    r"\bausbildung\b|\bazubi\b)",
    re.IGNORECASE,
)


def clean_html(raw: str) -> str:
    if not raw:
        return ""
    text = re.sub(r"<[^>]+>", " ", unescape(raw))
    return re.sub(r"\s+", " ", text).strip()


# ==============================================================================
# 3. STAGE 1: HIGH-RECALL MULTI-SOURCE DATA INGESTION
# ==============================================================================
def fetch_arbeitnow(max_pages: int = 6) -> list[dict]:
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
                if not title or RE_IRRELEVANT_TITLE.search(title):
                    continue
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
                    "englishBySource": False,
                })
        except Exception as exc:
            print(f"[Warn] Arbeitnow page {page}: {exc}")
            break
    return jobs


def fetch_bundesagentur() -> list[dict]:
    jobs = []
    headers = {"X-API-Key": "jobboerse-jobsuche", "User-Agent": "EuroCareerHub/3.0"}
    seen_refs = set()

    for query in BA_QUERIES:
        url = (
            "https://rest.arbeitsagentur.de/jobboerse/jobsuche-service/pc/v4/jobs"
            f"?was={quote(query)}&size=30&page=1&veroeffentlichtseit=21"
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
                if not title or RE_IRRELEVANT_TITLE.search(title):
                    continue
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
                full_text = (
                    f"{title}. Profession: {beruf}. Domain focus: {query}. "
                    f"Employer: {org}. Location: {city}, {region}, {country}."
                )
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
                    "englishBySource": False,
                })
        except Exception as exc:
            print(f"[Warn] Arbeitsagentur query '{query}': {exc}")
    return jobs


def fetch_euraxess() -> list[dict]:
    jobs = []
    seen_links = set()
    headers = {"User-Agent": "EuroCareerHub/3.0 (Research Job Aggregator)"}

    for feed_url in EURAXESS_FEEDS:
        try:
            resp = requests.get(feed_url, headers=headers, timeout=25)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)

            items = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
            for idx, elem in enumerate(items[:25]):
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

                country = "Europe"
                for c in [
                    "Germany", "Switzerland", "Austria", "Netherlands",
                    "Belgium", "Denmark", "Sweden", "Norway", "France", "Luxembourg",
                ]:
                    if c.lower() in desc.lower() or c.lower() in title.lower():
                        country = c
                        break

                deadline_match = re.search(
                    r"(\d{1,2}\s+[A-Za-z]{3,9}\s+202\d|\d{4}-\d{2}-\d{2})", desc
                )
                deadline = deadline_match.group(1) if deadline_match else ""

                org_match = re.search(
                    r"(University|Universität|Technische Universität|Fraunhofer|ETH|EPFL|"
                    r"TU\s+\w+|Helmholtz|Max Planck|Institute)[^.,;]{0,50}",
                    f"{title} {desc}",
                )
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
                    "englishBySource": True,
                })
        except Exception as exc:
            print(f"[Warn] EURAXESS feed '{feed_url}': {exc}")
    return jobs


def fetch_jobicy() -> list[dict]:
    """Free public API for English-language remote/hybrid jobs in Germany & Europe."""
    jobs = []
    seen_ids = set()
    endpoints = [
        "https://jobicy.com/api/v2/remote-jobs?count=50&geo=germany",
        "https://jobicy.com/api/v2/remote-jobs?count=50&geo=europe&tag=python",
        "https://jobicy.com/api/v2/remote-jobs?count=50&geo=europe&tag=data",
    ]
    headers = {"User-Agent": "EuroCareerHub/3.0"}

    for url in endpoints:
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            resp.raise_for_status()
            for item in resp.json().get("jobs", []):
                jid = str(item.get("id") or "")
                if not jid or jid in seen_ids:
                    continue
                seen_ids.add(jid)
                title = clean_html(item.get("jobTitle") or "")
                if not title or RE_IRRELEVANT_TITLE.search(title):
                    continue
                org = clean_html(item.get("companyName") or "Unknown")
                geo = clean_html(item.get("jobGeo") or "Europe")
                desc = clean_html(item.get("jobDescription") or item.get("jobExcerpt") or "")
                industry = ", ".join(item.get("jobIndustry") or []) if isinstance(item.get("jobIndustry"), list) else str(item.get("jobIndustry") or "")
                jobs.append({
                    "id": f"jc-{jid}",
                    "title": title,
                    "organization": org,
                    "city": "Remote",
                    "country": geo,
                    "contractType": ", ".join(item.get("jobType") or ["Full-time"]) if isinstance(item.get("jobType"), list) else str(item.get("jobType") or "Full-time"),
                    "seniority": clean_html(item.get("jobLevel") or "Experienced / Specialist"),
                    "rawText": f"{title}. Industry: {industry}. Location: {geo}. {desc}",
                    "requirements": " ".join(desc.split()[:50]) + ("..." if len(desc.split()) > 50 else ""),
                    "deadline": "",
                    "applyUrl": item.get("url") or "",
                    "source": "Jobicy",
                    "isRemote": True,
                    "englishBySource": True,
                })
        except Exception as exc:
            print(f"[Warn] Jobicy '{url}': {exc}")
    return jobs


def fetch_remotive() -> list[dict]:
    """Free public API for English-language Python, Data Science & Engineering roles in Europe."""
    jobs = []
    seen_ids = set()
    endpoints = [
        "https://remotive.com/api/remote-jobs?category=data&limit=40",
        "https://remotive.com/api/remote-jobs?search=python&limit=40",
        "https://remotive.com/api/remote-jobs?search=sustainability&limit=25",
    ]
    headers = {"User-Agent": "EuroCareerHub/3.0"}

    for url in endpoints:
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            resp.raise_for_status()
            for item in resp.json().get("jobs", []):
                jid = str(item.get("id") or "")
                if not jid or jid in seen_ids:
                    continue
                loc = (item.get("candidate_required_location") or "").strip()
                loc_lower = loc.lower()
                # Keep Europe, Germany, EMEA, or Worldwide roles only
                if loc_lower and not any(
                    k in loc_lower for k in ["europe", "germany", "emea", "worldwide", "anywhere", "eu", "cet"]
                ):
                    continue
                seen_ids.add(jid)
                title = clean_html(item.get("title") or "")
                if not title or RE_IRRELEVANT_TITLE.search(title):
                    continue
                org = clean_html(item.get("company_name") or "Unknown")
                desc = clean_html(item.get("description") or "")
                tags = ", ".join(item.get("tags") or [])
                jobs.append({
                    "id": f"rm-{jid}",
                    "title": title,
                    "organization": org,
                    "city": "Remote",
                    "country": loc or "Europe",
                    "contractType": item.get("job_type") or "Full-time",
                    "seniority": "Experienced / Specialist",
                    "rawText": f"{title}. Tags: {tags}. Location: {loc}. {desc}",
                    "requirements": " ".join(desc.split()[:50]) + ("..." if len(desc.split()) > 50 else ""),
                    "deadline": "",
                    "applyUrl": item.get("url") or "",
                    "source": "Remotive",
                    "isRemote": True,
                    "englishBySource": True,
                })
        except Exception as exc:
            print(f"[Warn] Remotive '{url}': {exc}")
    return jobs


# ==============================================================================
# 4. GERMAN MARKET GATEKEEPER & SKILL-ANCHOR SCORING
# ==============================================================================
def evaluate_gatekeeper(job: dict) -> dict:
    text = job["rawText"]
    loc = f"{job['city']} {job['country']}".lower()

    penalty = 0.0
    flags = []

    has_c1 = bool(RE_GERMAN_C1.search(text))
    german_optional = bool(RE_GERMAN_PLUS.search(text))
    has_english = bool(RE_ENGLISH_SIGNAL.search(text)) or bool(job.get("englishBySource"))

    # Hard German C1 knock-out unless working language is explicitly English
    if has_c1 and not german_optional:
        penalty += 30.0
        flags.append("German C1/Native Required (-30)")
        lang_label = "German (C1+ Required)"
    elif has_english and not has_c1:
        lang_label = "English"
    elif german_optional:
        lang_label = "English (German Plus)"
    else:
        lang_label = "English / German"

    # Completed PhD strictly required (ABD / proposal defended, dissertation not defended)
    if RE_PHD_REQUIRED.search(text):
        penalty += 22.0
        flags.append("Completed PhD Required (-22)")

    # German local building-permit signing authority / full HOAI LP 1-9
    if RE_BAUVORLAGE_HOAI.search(text):
        penalty += 20.0
        flags.append("Bauvorlageberechtigung / Full HOAI (-20)")

    # Pure Scrum Master / Agile Coach roles
    if RE_SCRUM_PURE.search(text):
        penalty += 28.0
        flags.append("Agile/Scrum Role (-28)")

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


def compute_skill_anchor_bonus(track: str, text: str) -> tuple[float, list[str]]:
    """Awards up to +8 pts for explicit verifiable domain skills matching the winning track."""
    lower = text.lower()
    anchors = SKILL_ANCHORS.get(track, [])
    hits = [term for term in anchors if term in lower]
    # Diminishing returns: 1 hit = +2.5, 2 hits = +4.5, 3 hits = +6.5, 4+ hits = +8.0
    if len(hits) >= 4:
        bonus = 8.0
    elif len(hits) == 3:
        bonus = 6.5
    elif len(hits) == 2:
        bonus = 4.5
    elif len(hits) == 1:
        bonus = 2.5
    else:
        bonus = 0.0
    return bonus, hits[:5]


# ==============================================================================
# 5. STAGE 2 & STAGE 3: MULTI-PROTOTYPE E5 BI-ENCODER + CALIBRATED CROSS-ENCODER
# ==============================================================================
def calibrate_e5_cosine(sim: float) -> float:
    """
    intfloat/multilingual-e5-small cosine similarities for domain-matched job
    postings vs focused prototypes span roughly [0.73, 0.875].
    Map [0.73, 0.875] linearly into [0, 100].
    """
    low, high = 0.73, 0.875
    normalized = (sim - low) / (high - low)
    return max(0.0, min(100.0, normalized * 100.0))


def calibrate_mmarco_logit(logit: float) -> float:
    """
    Calibrated logistic mapping for cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
    on job-to-profile matching (where relevant logits typically span -1.0 to +4.5):
      logit = -4.0 -> ~13%
      logit = -1.0 -> ~52%
      logit =  0.0 -> ~69%
      logit = +1.0 -> ~81%
      logit = +2.5 -> ~92%
      logit = +4.0 -> ~97%
    """
    z = (float(logit) + 1.2) / 1.5
    z = max(-15.0, min(15.0, z))
    return (1.0 / (1.0 + math.exp(-z))) * 100.0


def run_transformer_pipeline(jobs: list[dict], top_k_rerank: int = 80) -> list[dict]:
    if not jobs:
        return []

    print(f"[Stage 2] Loading Bi-Encoder: intfloat/multilingual-e5-small for {len(jobs)} jobs...")
    bi_encoder = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")

    # Flatten all 12 sub-prototypes (3 per track) and map each index back to its parent track
    proto_texts = []
    proto_tracks = []
    for track_name, protos in TRACK_PROTOTYPES.items():
        for p in protos:
            proto_texts.append(f"query: {p}")
            proto_tracks.append(track_name)

    proto_embs = bi_encoder.encode(
        proto_texts,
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

    # Cosine similarity matrix: shape (num_jobs, num_prototypes)
    sim_matrix = np.matmul(job_embs, proto_embs.T)

    stage2_candidates = []
    for idx, job in enumerate(jobs):
        sims = sim_matrix[idx]
        best_proto_idx = int(np.argmax(sims))
        best_track = proto_tracks[best_proto_idx]
        raw_sim = float(sims[best_proto_idx])
        e5_score = calibrate_e5_cosine(raw_sim)

        gk = evaluate_gatekeeper(job)
        skill_bonus, matched_skills = compute_skill_anchor_bonus(best_track, job["rawText"])

        # Preliminary Stage 2 score used to select Top-K candidates for Stage 3
        prelim_score = (
            e5_score
            + skill_bonus
            + gk["regionBonus"]
            + gk["langBonus"]
            - (0.5 * gk["penalty"])
        )

        job_copy = dict(job)
        job_copy["_gatekeeper"] = gk
        job_copy["bestTrack"] = best_track
        job_copy["semanticRawSim"] = round(raw_sim, 4)
        job_copy["semanticScore"] = round(e5_score, 1)
        job_copy["_skillBonus"] = skill_bonus
        job_copy["_matchedSkills"] = matched_skills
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
            (TRACK_CE_QUERIES[j["bestTrack"]], j["rawText"][:1400])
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
        ce_score = calibrate_mmarco_logit(logit) if use_reranker else j["semanticScore"]

        # Blend Bi-Encoder (45%) + Calibrated Cross-Encoder (55%) + Anchors & Bonuses - Penalty
        blended = (0.45 * j["semanticScore"]) + (0.55 * ce_score)
        final_score = round(
            max(
                0.0,
                min(
                    100.0,
                    blended
                    + j["_skillBonus"]
                    + gk["regionBonus"]
                    + gk["langBonus"]
                    - gk["penalty"],
                ),
            )
        )

        # Prevent roles with hard Gatekeeper knockouts from entering the >=90% priority tier
        if gk["flags"] and final_score >= 90:
            final_score = 84

        skills_str = f" | Skills: {', '.join(j['_matchedSkills'])}" if j["_matchedSkills"] else ""
        flag_str = f" | Flags: {', '.join(gk['flags'])}" if gk["flags"] else ""
        notes = (
            f"Track: {j['bestTrack']} | E5: {j['semanticScore']} | "
            f"CE: {round(ce_score, 1)} | Source: {j['source']}{skills_str}{flag_str}"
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

    final_results.sort(key=lambda x: (x["fitScore"], x["rerankScore"]), reverse=True)
    return final_results


# ==============================================================================
# 6. MAIN ENTRYPOINT
# ==============================================================================
def main():
    ba_jobs = fetch_bundesagentur()
    an_jobs = fetch_arbeitnow(max_pages=6)
    eu_jobs = fetch_euraxess()
    jc_jobs = fetch_jobicy()
    rm_jobs = fetch_remotive()

    source_stats = {
        "Arbeitsagentur": len(ba_jobs),
        "Arbeitnow": len(an_jobs),
        "EURAXESS": len(eu_jobs),
        "Jobicy": len(jc_jobs),
        "Remotive": len(rm_jobs),
    }
    raw_jobs = ba_jobs + an_jobs + eu_jobs + jc_jobs + rm_jobs
    print(f"[Stage 1] Source stats: {source_stats} | Total fetched: {len(raw_jobs)}")

    # Deduplicate by normalized (title, organization), keeping the richer description
    unique = {}
    for job in raw_jobs:
        key = (job["title"].lower().strip(), job["organization"].lower().strip())
        if not key[0]:
            continue
        if key not in unique or len(job["rawText"]) > len(unique[key]["rawText"]):
            unique[key] = job

    deduped = list(unique.values())
    print(f"[Stage 1] Unique relevant jobs entering Stage 2: {len(deduped)}")

    ranked = run_transformer_pipeline(deduped, top_k_rerank=80)

    # Always keep all >=90% priority matches + top solid matches down to 55% (up to 40 total)
    priority_90 = [j for j in ranked if j["fitScore"] >= 90 and not j["knockoutFlags"]]
    selected = [j for j in ranked if j["fitScore"] >= 55][:40]
    if len(selected) < 15:
        selected = ranked[:20]

    payload = {
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "modelPipeline": {
            "stage1": "Arbeitsagentur (21d) + Arbeitnow + EURAXESS + Jobicy + Remotive + Gatekeeper",
            "stage2": "intfloat/multilingual-e5-small (12 Multi-Prototype 4-Track Max-Pooling)",
            "stage3": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (Calibrated Logit + Skill Anchors)",
        },
        "sourceStats": source_stats,
        "totalScanned": len(deduped),
        "priority90Count": len(priority_90),
        "jobs": selected,
    }

    with open("daily_jobs.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(
        f"[Done] Saved {len(selected)} jobs "
        f"({len(priority_90)} clean matches >= 90%) to daily_jobs.json"
    )
    for j in selected[:10]:
        print(
            f"  - [{j['fitScore']}%] {j['title']} @ {j['organization']} "
            f"({j['source']} | E5={j['semanticScore']} | CE={j['rerankScore']} | Flags={j['knockoutFlags']})"
        )


if __name__ == "__main__":
    main()
