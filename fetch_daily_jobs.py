import base64
import json
import math
import os
import re
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
from urllib.parse import quote, urljoin

import numpy as np
import requests
from sentence_transformers import CrossEncoder, SentenceTransformer

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# ==============================================================================
# 1. MULTI-PROTOTYPE 4-TRACK PROFILES (English + German Focused Sub-Prototypes)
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

# Natural-language intent queries for mMARCO Cross-Encoder
TRACK_CE_QUERIES = {
    "Computational Structural Engineering & Python": (
        "Job for a structural engineer or computational engineer working with finite element analysis (FEM), "
        "structural optimization, Eurocode, Tragwerksplanung, Statik, RFEM, ANSYS, or Python engineering automation."
    ),
    "ESG, Embodied Carbon & Construction Digitization": (
        "Job for an ESG analyst, sustainability engineer, embodied carbon LCA specialist (ÖKOBAUDAT, Ökobilanzierung), "
        "or BIM/IFC construction digitization engineer using Python and business strategy."
    ),
    "Civil Infrastructure, Supervision & Water Resources": (
        "Job for a civil engineer or project manager in water resources, hydraulic engineering (Wasserbau), "
        "flood protection, HEC-RAS, GIS, infrastructure supervision, bridges, or technical expert assessment."
    ),
    "Applied Research & Engineering Data Science": (
        "Research engineer, Wissenschaftlicher Mitarbeiter, PhD researcher, or engineering data scientist "
        "working on computational modeling, numerical optimization, machine learning, NLP, and Python."
    ),
}

TRACK_TO_DASHBOARD_DOMAIN = {
    "Computational Structural Engineering & Python": "Computational Modeling",
    "ESG, Embodied Carbon & Construction Digitization": "ESG & Carbon Optimization",
    "Civil Infrastructure, Supervision & Water Resources": "Civil & Water Engineering",
    "Applied Research & Engineering Data Science": "Research & Engineering",
}

# ==============================================================================
# 2. SEARCH QUERIES, SKILL ANCHORS & LOCATION/COUNTRY DETECTION
# ==============================================================================
BA_QUERIES = [
    "Structural Engineer",
    "Berechnungsingenieur",
    "Tragwerksplaner",
    "Statiker",
    "FEM Ingenieur",
    "Simulationsingenieur",
    "BIM Ingenieur",
    "ESG Analyst",
    "Ökobilanzierung",
    "Sustainability Engineer",
    "Wasserbau",
    "Wasserwirtschaft",
    "Bauingenieur Infrastruktur",
    "Wissenschaftlicher Mitarbeiter Bauingenieur",
    "Python Ingenieur",
    "Data Scientist",
]

ADZUNA_QUERIES = [
    ("de", "Structural Engineer"),
    ("de", "Berechnungsingenieur FEM"),
    ("de", "Tragwerksplaner"),
    ("de", "Computational Engineer Python"),
    ("de", "BIM IFC Python"),
    ("de", "ESG Carbon LCA"),
    ("de", "Sustainability Engineer Construction"),
    ("de", "Wasserbau Ingenieur"),
    ("de", "Wissenschaftlicher Mitarbeiter Bauingenieur"),
    ("de", "Data Scientist Python"),
    ("ch", "Structural Engineer"),
    ("ch", "Computational Engineer Python"),
    ("at", "Structural Engineer"),
    ("nl", "Structural Engineer"),
]

EURAXESS_KEYWORDS = [
    "structural engineering",
    "finite element",
    "computational mechanics",
    "civil engineering",
    "embodied carbon",
    "water resources",
    "building information modeling",
]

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

CITY_TO_COUNTRY = {
    # Switzerland (major + Zurich/Basel/Bern commuter municipalities)
    "bern": "Switzerland", "zurich": "Switzerland", "zürich": "Switzerland",
    "basel": "Switzerland", "geneva": "Switzerland", "genf": "Switzerland",
    "genève": "Switzerland", "lausanne": "Switzerland", "zug": "Switzerland",
    "winterthur": "Switzerland", "st. gallen": "Switzerland", "luzern": "Switzerland",
    "lucerne": "Switzerland", "aarau": "Switzerland", "biel": "Switzerland",
    "fribourg": "Switzerland", "schaffhausen": "Switzerland", "chur": "Switzerland",
    "küsnacht": "Switzerland", "kuesnacht": "Switzerland", "hochfelden": "Switzerland",
    "dietikon": "Switzerland", "uster": "Switzerland", "dübendorf": "Switzerland",
    "kloten": "Switzerland", "schlieren": "Switzerland", "wallisellen": "Switzerland",
    "horgen": "Switzerland", "wädenswil": "Switzerland", "bülach": "Switzerland",
    "thun": "Switzerland", "köniz": "Switzerland", "olten": "Switzerland",
    "rapperswil": "Switzerland", "baar": "Switzerland", "cham": "Switzerland",
    "frauenfeld": "Switzerland", "liestal": "Switzerland", "muttenz": "Switzerland",
    "pratteln": "Switzerland", "allschwil": "Switzerland", "reinach": "Switzerland",
    "emmen": "Switzerland", "kriens": "Switzerland", "opfikon": "Switzerland",
    "regensdorf": "Switzerland", "glattbrugg": "Switzerland", "thalwil": "Switzerland",
    "meilen": "Switzerland", "wettingen": "Switzerland", "spreitenbach": "Switzerland",
    "kreuzlingen": "Switzerland", "solothurn": "Switzerland", "neuchâtel": "Switzerland",
    "lugano": "Switzerland", "bellinzona": "Switzerland", "sion": "Switzerland",
    "switzerland": "Switzerland", "schweiz": "Switzerland",
    # France
    "paris": "France", "lyon": "France", "cesson": "France", "toulouse": "France",
    "marseille": "France", "lille": "France", "strasbourg": "France",
    "grenoble": "France", "nantes": "France", "bordeaux": "France",
    "rennes": "France", "montpellier": "France", "nice": "France", "france": "France",
    # Austria
    "vienna": "Austria", "wien": "Austria", "graz": "Austria", "linz": "Austria",
    "salzburg": "Austria", "innsbruck": "Austria", "klagenfurt": "Austria",
    "bregenz": "Austria", "dornbirn": "Austria", "villach": "Austria",
    "wels": "Austria", "st. pölten": "Austria",
    "austria": "Austria", "österreich": "Austria",
    # Netherlands
    "amsterdam": "Netherlands", "rotterdam": "Netherlands", "delft": "Netherlands",
    "eindhoven": "Netherlands", "utrecht": "Netherlands", "the hague": "Netherlands",
    "den haag": "Netherlands", "groningen": "Netherlands", "leiden": "Netherlands",
    "wageningen": "Netherlands", "enschede": "Netherlands", "netherlands": "Netherlands",
    # Belgium & Luxembourg
    "brussels": "Belgium", "bruxelles": "Belgium", "antwerp": "Belgium",
    "ghent": "Belgium", "leuven": "Belgium", "belgium": "Belgium",
    "luxembourg": "Luxembourg", "luxemburg": "Luxembourg",
    # Nordics, Italy, Spain & UK
    "copenhagen": "Denmark", "aarhus": "Denmark", "denmark": "Denmark",
    "stockholm": "Sweden", "gothenburg": "Sweden", "malmö": "Sweden", "sweden": "Sweden",
    "oslo": "Norway", "trondheim": "Norway", "norway": "Norway",
    "helsinki": "Finland", "espoo": "Finland", "finland": "Finland",
    "milan": "Italy", "milano": "Italy", "rome": "Italy", "turin": "Italy", "bologna": "Italy", "italy": "Italy",
    "madrid": "Spain", "barcelona": "Spain", "valencia": "Spain", "spain": "Spain",
    "london": "United Kingdom", "cambridge": "United Kingdom", "oxford": "United Kingdom",
    "manchester": "United Kingdom", "edinburgh": "United Kingdom", "uk": "United Kingdom",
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
    "basel", "bern", "lausanne", "austria", "österreich", "vienna", "wien",
    "netherlands", "delft", "amsterdam", "eindhoven", "luxembourg",
    "belgium", "denmark", "sweden", "norway", "france", "europe", "emea", "remote",
]

# Contextual country cues for Arbeitnow / cross-border boards
RE_SWISS_CONTEXT = re.compile(
    r"(\bschweizer\b|\bschweiz\b|\bswitzerland\b|\bchf\b|\bkanton\b|"
    r"\bch-\d{4}\b|\btwo\.jobs\b|\be-selection\s+ag\b|\b(?:60|70|80)\s*[-–]\s*100\s*%\b|"
    r"\(a\)\s*(?:80|100)?|\b(?:zürich|aargau|thurgau|graubünden|solothurn)\b)",
    re.IGNORECASE,
)

RE_AUSTRIA_CONTEXT = re.compile(
    r"(\bösterreich\b|\baustria\b|\bkollektivvertrag\b|\bkv-mindestgehalt\b|\bat-\d{4}\b)",
    re.IGNORECASE,
)

RE_FRANCE_CONTEXT = re.compile(
    r"(\bfrance\b|\bî?le-de-france\b|\bposte\s+en\s+cdi\b|\bcontrat\s+cdi\b|\bf\s*/\s*h\b|\bh\s*/\s*f\b)",
    re.IGNORECASE,
)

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

RE_GERMAN_PROSE_CUES = re.compile(
    r"(\bwir\s+suchen\b|\bihre\s+aufgaben\b|\bdeine\s+aufgaben\b|\bihr\s+profil\b|"
    r"\bdein\s+profil\b|\bunsere\s+auftraggeberin\b|\bwir\s+bieten\b|\bstellenausschreibung\b|"
    r"\bunbefristet\w*\b|\bprojektleiter\b|\bprojektleitung\b|\bbewerbung\b)",
    re.IGNORECASE,
)

RE_FRENCH_ONLY = re.compile(
    r"(\bf\s*/\s*h\b|\bh\s*/\s*f\b|\bingénieur\b|\bvous\s+êtes\b|\brejoignez\b|\bmissions\s*:|\bposte\s+en\s+cdi\b)",
    re.IGNORECASE,
)

RE_PHD_REQUIRED = re.compile(
    r"(abgeschlossene\s+promotion|erfolgreich\s+abgeschlossene\s+promotion|"
    r"phd\s+(degree\s+)?(is\s+)?required|must\s+hold\s+a\s+phd|"
    r"doctorate\s+(is\s+)?required|completed\s+phd|\bpostdoc\b|\bpost-doctoral\b)",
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

# Pre-filter irrelevant, student/internship, and off-domain humanities/biomed titles
RE_IRRELEVANT_TITLE = re.compile(
    r"(\bpflege|\bkrankenpfleg|\blager|\bverkäufer|\bvertriebsmitarbeiter|"
    r"\bkassierer|\bfahrer\b|\bkoch\b|\bkellner|\breinigung|\bfriseur|"
    r"\bmechatroniker\b|\belektriker\b|\bheizungsbauer|\bmaler\b|\bdachdecker|"
    r"\baccount\s+executive|\bsales\s+representative|\bcustomer\s+support|"
    r"\brecruiter\b|\bhr\s+manager|\bmarketing\s+manager|"
    r"\bintern\b|\binternship\b|\bpraktikant|\bpraktikum\b|\bwerkstudent|"
    r"\bworking\s+student\b|\bstudent\s+assistant\b|\bmasterarbeit\b|"
    r"\bbachelorarbeit\b|\babschlussarbeit\b|\btrainee\b|\bausbildung\b|"
    r"\bazubi\b|\bstage\b|\bstudierende\b|"
    # Off-domain academic disciplines (common in EURAXESS)
    r"\barchaeolog|\bprehistoric|\blithic|\bartefact|\bartifact|\bmedieval|"
    r"\bphilosophy|\blinguistic|\bliterature|\btheology|\bmusicolog|"
    r"\boncolog|\bneuroscien|\bimmunolog|\bpharmacolog|\bgenomic|\bproteomic|"
    r"\bclinical\s+trial|\bveterinar|\bdentist|\bpediatric|\bsociolog|\banthropolog|"
    r"\bmedical\s+doctor|\bbiomedic|\bcell\s+biology|\bmolecular\s+biology)",
    re.IGNORECASE,
)


def clean_html(raw: str) -> str:
    if not raw:
        return ""
    text = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", unescape(text))
    return re.sub(r"\s+", " ", text).strip()


def infer_city_country(
    location_str: str,
    default_country: str = "Germany",
    context_text: str = "",
) -> tuple[str, str]:
    loc = (location_str or "").strip()
    city = loc.split(",")[0].strip() if loc else ""
    lower_loc = loc.lower()

    # 1. Exact city/country token match in location string
    for token, country in CITY_TO_COUNTRY.items():
        if re.search(rf"\b{re.escape(token)}\b", lower_loc):
            clean_city = "" if city.lower() == country.lower() else city
            return clean_city, country

    # 2. Context-based disambiguation (catches Swiss/Austrian/French small towns)
    if context_text:
        if RE_SWISS_CONTEXT.search(context_text):
            return city, "Switzerland"
        if RE_AUSTRIA_CONTEXT.search(context_text):
            return city, "Austria"
        if RE_FRANCE_CONTEXT.search(context_text):
            return city, "France"

    clean_city = "" if city.lower() == default_country.lower() else city
    return clean_city, default_country


# ==============================================================================
# 3. STAGE 1: MULTI-SOURCE INGESTION WITH FULL DIAGNOSTICS
# ==============================================================================
def fetch_arbeitnow(max_pages: int = 6) -> tuple[list[dict], str]:
    jobs = []
    errors = []
    for page in range(1, max_pages + 1):
        try:
            resp = requests.get(
                f"https://www.arbeitnow.com/api/job-board-api?page={page}",
                headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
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
                org = item.get("company_name") or "Unknown"
                location = item.get("location") or "Germany"
                city, country = infer_city_country(
                    location,
                    default_country="Germany",
                    context_text=f"{title} {org} {desc[:600]}",
                )
                tags = ", ".join(item.get("tags") or [])
                full_text = f"{title}. Tags: {tags}. Location: {city}, {country}. {desc}"
                jobs.append({
                    "id": f"an-{str(item.get('slug', ''))[:32]}",
                    "title": title,
                    "organization": org,
                    "city": city or country,
                    "country": country,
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
            errors.append(f"p{page}: {exc}")
            break
    status = f"OK ({len(jobs)} kept)" if jobs else f"Failed ({'; '.join(errors)[:160]})"
    return jobs, status


def fetch_bundesagentur() -> tuple[list[dict], str]:
    """
    Probes official Bundesagentur für Arbeit API.
    Note: rest.arbeitsagentur.de WAF blocks GitHub Actions US datacenter IPs (HTTP 403),
    but works automatically when run locally from Germany. Fails fast in <2s if blocked.
    """
    jobs = []
    seen_refs = set()
    headers = {
        "X-API-Key": "jobboerse-jobsuche",
        "User-Agent": BROWSER_UA,
        "Accept": "application/json",
        "Accept-Language": "de-DE,de;q=0.9,en;q=0.8",
    }

    working_base = None
    probe_errors = []
    for base in [
        "https://rest.arbeitsagentur.de/jobboerse/jobsuche-service/pc/v4/jobs",
        "https://rest.arbeitsagentur.de/jobboerse/jobsuche-service/pc/v4/app/jobs",
    ]:
        try:
            r = requests.get(f"{base}?was=Ingenieur&size=5&page=1", headers=headers, timeout=10)
            if r.status_code == 200 and "stellenangebote" in r.json():
                working_base = base
                break
            probe_errors.append(f"{base.split('/')[-2]}: HTTP {r.status_code}")
        except Exception as exc:
            probe_errors.append(f"{base.split('/')[-2]}: {exc}")

    if not working_base:
        diag = (
            "Geo/WAF blocked on GitHub cloud IP (" + ", ".join(probe_errors)
            + ") — works locally in DE; enable free Adzuna Secrets for German job boards on GitHub"
        )
        print(f"[Info] Arbeitsagentur: {diag}")
        return [], diag

    for query in BA_QUERIES:
        url = f"{working_base}?was={quote(query)}&size=25&page=1&veroeffentlichtseit=21"
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            if resp.status_code != 200:
                continue
            for item in resp.json().get("stellenangebote", []):
                ref = item.get("refnr") or item.get("referenznummer")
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
                if country.lower() == "deutschland":
                    country = "Germany"
                beruf = item.get("beruf") or ""
                apply_url = (
                    item.get("externeUrl")
                    or item.get("externeURL")
                    or f"https://www.arbeitsagentur.de/jobsuche/jobdetail/{ref}"
                )
                full_text = f"{title}. Profession: {beruf}. Employer: {org}. Location: {city}, {region}, {country}."
                jobs.append({
                    "id": f"ba-{ref}",
                    "baRef": ref,
                    "title": title,
                    "organization": org,
                    "city": city,
                    "country": country,
                    "contractType": "Full-time",
                    "seniority": "Experienced / Specialist",
                    "rawText": full_text,
                    "requirements": f"Role: {beruf or title}",
                    "deadline": "",
                    "applyUrl": apply_url,
                    "source": "Arbeitsagentur",
                    "isRemote": False,
                    "englishBySource": False,
                })
        except Exception as exc:
            print(f"[Warn] Arbeitsagentur query '{query}': {exc}")

    return jobs, f"OK ({len(jobs)} kept)"


def enrich_bundesagentur_details(shortlist: list[dict], max_calls: int = 20) -> None:
    headers = {
        "X-API-Key": "jobboerse-jobsuche",
        "User-Agent": BROWSER_UA,
        "Accept": "application/json",
    }
    count = 0
    for job in shortlist:
        if count >= max_calls or job.get("source") != "Arbeitsagentur":
            continue
        ref = job.get("baRef")
        if not ref:
            continue
        try:
            encoded = base64.b64encode(str(ref).encode("utf-8")).decode("ascii")
            url = f"https://rest.arbeitsagentur.de/jobboerse/jobsuche-service/pc/v4/jobdetails/{encoded}"
            r = requests.get(url, headers=headers, timeout=12)
            if r.status_code == 200:
                detail = r.json()
                desc = clean_html(detail.get("stellenbeschreibung") or "")
                if desc:
                    job["rawText"] = f"{job['title']}. {desc}"
                    job["requirements"] = " ".join(desc.split()[:50]) + ("..." if len(desc.split()) > 50 else "")
                    count += 1
        except Exception:
            continue


def fetch_adzuna() -> tuple[list[dict], str]:
    """
    Official Adzuna API (Free tier at developer.adzuna.com).
    Covers Germany (de), Switzerland (ch), Austria (at), and Netherlands (nl).
    """
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        return [], "Not configured (add free ADZUNA_APP_ID & ADZUNA_APP_KEY Secrets)"

    country_map = {"de": "Germany", "ch": "Switzerland", "at": "Austria", "nl": "Netherlands"}
    jobs = []
    seen_ids = set()
    errors = []

    for cc, query in ADZUNA_QUERIES:
        url = (
            f"https://api.adzuna.com/v1/api/jobs/{cc}/search/1"
            f"?app_id={quote(app_id)}&app_key={quote(app_key)}"
            f"&results_per_page=25&what={quote(query)}&max_days_old=21&content-type=application/json"
        )
        try:
            resp = requests.get(url, headers={"User-Agent": BROWSER_UA}, timeout=20)
            if resp.status_code != 200:
                errors.append(f"{cc}/{query}: HTTP {resp.status_code}")
                continue
            for item in resp.json().get("results", []):
                jid = str(item.get("id") or "")
                if not jid or jid in seen_ids:
                    continue
                seen_ids.add(jid)
                title = clean_html(item.get("title") or "")
                if not title or RE_IRRELEVANT_TITLE.search(title):
                    continue
                org = clean_html((item.get("company") or {}).get("display_name") or "Unknown")
                loc_display = (item.get("location") or {}).get("display_name") or country_map[cc]
                desc = clean_html(item.get("description") or "")
                city, country = infer_city_country(
                    loc_display,
                    default_country=country_map[cc],
                    context_text=f"{title} {org} {desc[:400]}",
                )
                jobs.append({
                    "id": f"az-{cc}-{jid}",
                    "title": title,
                    "organization": org,
                    "city": city or country,
                    "country": country,
                    "contractType": item.get("contract_time") or item.get("contract_type") or "Full-time",
                    "seniority": "Experienced / Specialist",
                    "rawText": f"{title}. Company: {org}. Location: {city}, {country}. {desc}",
                    "requirements": " ".join(desc.split()[:50]) + ("..." if len(desc.split()) > 50 else ""),
                    "deadline": "",
                    "applyUrl": item.get("redirect_url") or "",
                    "source": f"Adzuna-{cc.upper()}",
                    "isRemote": "remote" in f"{title} {desc}".lower(),
                    "englishBySource": False,
                })
        except Exception as exc:
            errors.append(f"{cc}/{query}: {exc}")

    status = f"OK ({len(jobs)} kept)" if jobs else f"0 results ({'; '.join(errors)[:160]})"
    return jobs, status


class _EuraxessLinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results = []
        self._in_link = False
        self._href = ""
        self._buf = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            attr_dict = dict(attrs)
            href = attr_dict.get("href", "")
            if re.match(r"^(/jobs/\d+|https://euraxess\.ec\.europa\.eu/jobs/\d+)", href):
                self._in_link = True
                self._href = urljoin("https://euraxess.ec.europa.eu", href)
                self._buf = []

    def handle_data(self, data):
        if self._in_link:
            self._buf.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._in_link:
            title = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            if len(title) >= 12 and not title.lower().startswith("read more"):
                self.results.append((title, self._href))
            self._in_link = False
            self._href = ""
            self._buf = []


def _parse_euraxess_detail(html_text: str, title: str) -> dict:
    """Extracts real description, country, org, and deadline from a EURAXESS job detail page."""
    # Focus on <main> block if present to avoid header/footer navigation noise
    main_match = re.search(r"<main[^>]*>(.*?)</main>", html_text, flags=re.IGNORECASE | re.DOTALL)
    body = clean_html(main_match.group(1) if main_match else html_text)

    # Extract Offer Description segment if available
    desc_match = re.search(
        r"(Offer Description|Job Description|Description)\s*(.{80,1400})",
        body,
        flags=re.IGNORECASE,
    )
    desc = desc_match.group(2).strip() if desc_match else body[:900]

    # Extract country from structured "Country" label or fallback scan
    country = "Europe"
    c_match = re.search(
        r"\bCountry\s+(Germany|Switzerland|Austria|Netherlands|Belgium|Denmark|Sweden|Norway|Finland|France|Luxembourg|Italy|Spain|United Kingdom|Poland|Ireland|Czechia|Portugal)\b",
        body,
        flags=re.IGNORECASE,
    )
    if c_match:
        country = c_match.group(1).title()
    else:
        for c in ["Germany", "Switzerland", "Austria", "Netherlands", "Belgium", "Denmark", "Sweden", "Norway", "France", "Luxembourg", "Italy", "Spain"]:
            if re.search(rf"\b{c}\b", f"{title} {body[:1200]}", re.IGNORECASE):
                country = c
                break

    # Extract organization
    org = "European Research Institution"
    org_match = re.search(
        r"\b(?:Organisation/Company|Organization|Institution)\s+([A-Z][^|]{3,70}?)(?:\s+(?:Research Field|Department|Country|Location|Website)\b|$)",
        body,
    )
    if org_match:
        org = org_match.group(1).strip()
    else:
        uni_match = re.search(
            r"\b((?:Technical\s+)?University(?:\s+of\s+[A-Z][a-zA-Z\-]+)?|Universität\s+[A-Z][a-zA-Zäöüß\-]+|"
            r"TU\s+[A-Z][a-zA-Zäöüß\-]+|ETH\s+Zurich|EPFL|Fraunhofer[^.,;]{0,40}|Helmholtz[^.,;]{0,40}|"
            r"Max\s+Planck[^.,;]{0,40}|CNRS|Delft\s+University[^.,;]{0,30})\b",
            body[:2000],
        )
        if uni_match:
            org = uni_match.group(1).strip()

    # Extract deadline
    dl_match = re.search(
        r"(?:Application\s+Deadline|Deadline)\s*:?\s*(\d{1,2}\s+[A-Za-z]{3,9}\s+202\d|\d{4}-\d{2}-\d{2})",
        body,
        flags=re.IGNORECASE,
    )
    deadline = dl_match.group(1) if dl_match else ""

    return {
        "desc": desc,
        "country": country,
        "organization": org,
        "deadline": deadline,
    }


def fetch_euraxess() -> tuple[list[dict], str]:
    """
    Fetches European research positions from EURAXESS search pages, then retrieves
    the real detail page for each candidate (NEVER injecting artificial search keywords
    into rawText, preventing false positives like archaeology).
    """
    candidates = []
    seen_links = set()
    errors = []
    headers = {
        "User-Agent": BROWSER_UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    for kw in EURAXESS_KEYWORDS:
        url = f"https://euraxess.ec.europa.eu/jobs/search?keywords={quote(kw)}"
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            if resp.status_code != 200:
                errors.append(f"{kw}: HTTP {resp.status_code}")
                continue
            parser = _EuraxessLinkParser()
            parser.feed(resp.text)
            for title, link in parser.results[:12]:
                if link in seen_links or RE_IRRELEVANT_TITLE.search(title):
                    continue
                seen_links.add(link)
                candidates.append((title, link))
        except Exception as exc:
            errors.append(f"{kw}: {exc}")

    jobs = []
    for idx, (title, link) in enumerate(candidates[:28]):
        detail = {"desc": "", "country": "Europe", "organization": "European Research Institution", "deadline": ""}
        try:
            r = requests.get(link, headers=headers, timeout=14)
            if r.status_code == 200:
                detail = _parse_euraxess_detail(r.text, title)
        except Exception:
            pass

        # Re-check irrelevant academic domains on full fetched description too
        if RE_IRRELEVANT_TITLE.search(f"{title} {detail['desc'][:350]}"):
            continue

        desc_text = detail["desc"] or title
        country = detail["country"]
        jobs.append({
            "id": f"eu-{abs(hash(link)) % 10**9}-{idx}",
            "title": title,
            "organization": detail["organization"],
            "city": "Research Call",
            "country": country,
            "contractType": "Research / Academic",
            "seniority": "Researcher / PhD / Specialist",
            # Pure genuine title + real page description (zero synthetic keyword stuffing!)
            "rawText": f"{title}. Organization: {detail['organization']}. Country: {country}. {desc_text}",
            "requirements": " ".join(desc_text.split()[:50]) + ("..." if len(desc_text.split()) > 50 else ""),
            "deadline": detail["deadline"],
            "applyUrl": link,
            "source": "EURAXESS",
            "isRemote": False,
            "englishBySource": True,
        })

    status = f"OK ({len(jobs)} kept after detail filter)" if jobs else f"0 relevant ({'; '.join(errors)[:160]})"
    return jobs, status


def fetch_jobicy() -> tuple[list[dict], str]:
    jobs = []
    seen_ids = set()
    errors = []
    endpoints = [
        "https://jobicy.com/api/v2/remote-jobs?count=50&geo=germany",
        "https://jobicy.com/api/v2/remote-jobs?count=50&geo=europe&tag=python",
        "https://jobicy.com/api/v2/remote-jobs?count=50&geo=europe&tag=data",
        "https://jobicy.com/api/v2/remote-jobs?count=50&geo=europe&tag=engineering",
    ]
    headers = {"User-Agent": BROWSER_UA, "Accept": "application/json"}

    for url in endpoints:
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            if resp.status_code != 200:
                errors.append(f"HTTP {resp.status_code}")
                continue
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
                industry = (
                    ", ".join(item.get("jobIndustry") or [])
                    if isinstance(item.get("jobIndustry"), list)
                    else str(item.get("jobIndustry") or "")
                )
                jobs.append({
                    "id": f"jc-{jid}",
                    "title": title,
                    "organization": org,
                    "city": "Remote",
                    "country": geo,
                    "contractType": (
                        ", ".join(item.get("jobType") or ["Full-time"])
                        if isinstance(item.get("jobType"), list)
                        else str(item.get("jobType") or "Full-time")
                    ),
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
            errors.append(str(exc))

    status = f"OK ({len(jobs)} kept)" if jobs else f"Failed ({'; '.join(errors)[:160]})"
    return jobs, status


def fetch_remotive() -> tuple[list[dict], str]:
    jobs = []
    seen_ids = set()
    errors = []
    endpoints = [
        "https://remotive.com/api/remote-jobs?category=data&limit=50",
        "https://remotive.com/api/remote-jobs?search=python&limit=50",
        "https://remotive.com/api/remote-jobs?search=engineer&limit=50",
        "https://remotive.com/api/remote-jobs?search=sustainability&limit=30",
    ]
    headers = {"User-Agent": BROWSER_UA, "Accept": "application/json"}

    for url in endpoints:
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            if resp.status_code != 200:
                errors.append(f"HTTP {resp.status_code}")
                continue
            for item in resp.json().get("jobs", []):
                jid = str(item.get("id") or "")
                if not jid or jid in seen_ids:
                    continue
                loc = (item.get("candidate_required_location") or "").strip()
                loc_lower = loc.lower()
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
            errors.append(str(exc))

    status = f"OK ({len(jobs)} kept)" if jobs else f"0 results ({'; '.join(errors)[:160]})"
    return jobs, status


def fetch_himalayas() -> tuple[list[dict], str]:
    """Scans up to 160 recent listings on Himalayas API and retains Europe/Germany/EMEA/Worldwide roles."""
    jobs = []
    seen_ids = set()
    errors = []
    headers = {"User-Agent": BROWSER_UA, "Accept": "application/json"}

    for offset in range(0, 160, 20):
        try:
            resp = requests.get(
                f"https://himalayas.app/jobs/api?limit=20&offset={offset}",
                headers=headers,
                timeout=18,
            )
            if resp.status_code != 200:
                errors.append(f"HTTP {resp.status_code}")
                break
            data = resp.json().get("jobs", [])
            if not data:
                break
            for item in data:
                guid = str(item.get("guid") or item.get("applicationLink") or "")
                if not guid or guid in seen_ids:
                    continue
                locs = item.get("locationRestrictions") or []
                locs_str = ", ".join(locs) if isinstance(locs, list) else str(locs)
                locs_lower = locs_str.lower()
                if locs_lower and not any(
                    k in locs_lower
                    for k in ["europe", "germany", "emea", "worldwide", "switzerland", "austria", "netherlands", "eu"]
                ):
                    continue
                title = clean_html(item.get("title") or "")
                if not title or RE_IRRELEVANT_TITLE.search(title):
                    continue
                seen_ids.add(guid)
                org = clean_html(item.get("companyName") or "Unknown")
                desc = clean_html(item.get("description") or item.get("excerpt") or "")
                cats = ", ".join(item.get("categories") or [])
                jobs.append({
                    "id": f"hm-{abs(hash(guid)) % 10**9}",
                    "title": title,
                    "organization": org,
                    "city": "Remote",
                    "country": locs_str or "Europe / Remote",
                    "contractType": item.get("employmentType") or "Full-time",
                    "seniority": ", ".join(item.get("seniority") or ["Experienced"]) if isinstance(item.get("seniority"), list) else "Experienced",
                    "rawText": f"{title}. Categories: {cats}. Regions: {locs_str}. {desc}",
                    "requirements": " ".join(desc.split()[:50]) + ("..." if len(desc.split()) > 50 else ""),
                    "deadline": "",
                    "applyUrl": item.get("applicationLink") or "",
                    "source": "Himalayas",
                    "isRemote": True,
                    "englishBySource": True,
                })
        except Exception as exc:
            errors.append(str(exc))
            break

    status = f"OK ({len(jobs)} kept)" if jobs else f"0 results ({'; '.join(errors)[:160]})"
    return jobs, status


# ==============================================================================
# 4. GERMAN & EUROPEAN MARKET GATEKEEPER + SKILL ANCHORS
# ==============================================================================
def evaluate_gatekeeper(job: dict) -> dict:
    text = job["rawText"]
    loc = f"{job['city']} {job['country']}".lower()

    penalty = 0.0
    flags = []

    has_c1 = bool(RE_GERMAN_C1.search(text))
    german_optional = bool(RE_GERMAN_PLUS.search(text))
    has_english = bool(RE_ENGLISH_SIGNAL.search(text)) or bool(job.get("englishBySource"))
    is_french = bool(RE_FRENCH_ONLY.search(text)) and not has_english
    german_prose_hits = len(RE_GERMAN_PROSE_CUES.findall(text))
    is_german_only_posting = (german_prose_hits >= 2) and not has_english and not german_optional

    if has_c1 and not german_optional:
        penalty += 30.0
        flags.append("German C1/Native Required (-30)")
        lang_label = "German (C1+ Required)"
    elif is_french:
        penalty += 25.0
        flags.append("French Language Role (-25)")
        lang_label = "French"
    elif is_german_only_posting:
        # Soft flag: German-written ad without explicit English working language
        penalty += 12.0
        flags.append("German-Language Ad (-12)")
        lang_label = "German"
    elif has_english and not has_c1:
        lang_label = "English"
    elif german_optional:
        lang_label = "English (German Plus)"
    else:
        lang_label = "English / German"

    if RE_PHD_REQUIRED.search(text):
        penalty += 22.0
        flags.append("Completed PhD Required (-22)")

    if RE_BAUVORLAGE_HOAI.search(text):
        penalty += 20.0
        flags.append("Bauvorlageberechtigung / Full HOAI (-20)")

    if RE_SCRUM_PURE.search(text):
        penalty += 28.0
        flags.append("Agile/Scrum Role (-28)")

    region_bonus = 0.0
    if any(city in loc for city in SOUTH_WEST_GERMANY):
        region_bonus = 5.0
    elif any(c in loc for c in EUROPE_PREFERRED) or job.get("isRemote"):
        region_bonus = 2.5

    lang_bonus = (
        4.0
        if (has_english and not has_c1 and not is_french and not is_german_only_posting)
        else (2.0 if german_optional else 0.0)
    )

    return {
        "penalty": penalty,
        "flags": flags,
        "languages": lang_label,
        "regionBonus": region_bonus,
        "langBonus": lang_bonus,
    }


def compute_skill_anchor_bonus(track: str, text: str) -> tuple[float, list[str]]:
    lower = text.lower()
    anchors = SKILL_ANCHORS.get(track, [])
    hits = [term for term in anchors if term in lower]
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
# 5. STAGE 2 & STAGE 3: EMPIRICALLY CALIBRATED E5 + CROSS-ENCODER + SOURCE BALANCE
# ==============================================================================
def calibrate_e5_cosine(sim: float) -> float:
    low, high = 0.73, 0.875
    normalized = (sim - low) / (high - low)
    return max(0.0, min(100.0, normalized * 100.0))


def calibrate_mmarco_logit(logit: float) -> float:
    z = (float(logit) + 2.4) / 1.25
    z = max(-15.0, min(15.0, z))
    return (1.0 / (1.0 + math.exp(-z))) * 100.0


def build_balanced_shortlist(candidates: list[dict], max_total: int = 90) -> list[dict]:
    candidates_sorted = sorted(candidates, key=lambda x: x["_prelim"], reverse=True)
    selected = []
    seen_ids = set()

    by_source: dict[str, list[dict]] = {}
    for c in candidates_sorted:
        by_source.setdefault(c["source"], []).append(c)

    for src, items in by_source.items():
        for item in items[:12]:
            if item["id"] not in seen_ids:
                selected.append(item)
                seen_ids.add(item["id"])

    for c in candidates_sorted:
        if len(selected) >= max_total:
            break
        if c["id"] not in seen_ids:
            selected.append(c)
            seen_ids.add(c["id"])

    return selected[:max_total]


def run_transformer_pipeline(jobs: list[dict], top_k_rerank: int = 90) -> list[dict]:
    if not jobs:
        return []

    print(f"[Stage 2] Loading Bi-Encoder: intfloat/multilingual-e5-small for {len(jobs)} jobs...")
    bi_encoder = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")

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

    shortlist = build_balanced_shortlist(stage2_candidates, max_total=top_k_rerank)

    enrich_bundesagentur_details(shortlist, max_calls=20)
    for j in shortlist:
        if j.get("source") == "Arbeitsagentur":
            j["_gatekeeper"] = evaluate_gatekeeper(j)
            j["_skillBonus"], j["_matchedSkills"] = compute_skill_anchor_bonus(j["bestTrack"], j["rawText"])

    print(f"[Stage 3] Loading Cross-Encoder: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 for {len(shortlist)} jobs...")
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

        blended = (0.50 * j["semanticScore"]) + (0.50 * ce_score)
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

        # Keep roles with Gatekeeper flags below the 90% English-priority threshold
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
    fetchers = [
        ("Arbeitsagentur", fetch_bundesagentur),
        ("Adzuna", fetch_adzuna),
        ("EURAXESS", fetch_euraxess),
        ("Arbeitnow", lambda: fetch_arbeitnow(max_pages=6)),
        ("Jobicy", fetch_jobicy),
        ("Remotive", fetch_remotive),
        ("Himalayas", fetch_himalayas),
    ]

    raw_jobs = []
    source_stats = {}
    source_diagnostics = {}

    for name, fn in fetchers:
        items, diag = fn()
        raw_jobs.extend(items)
        source_stats[name] = len(items)
        source_diagnostics[name] = diag

    print(f"[Stage 1] Source stats: {source_stats}")
    print(f"[Stage 1] Diagnostics: {json.dumps(source_diagnostics, ensure_ascii=False)}")

    unique = {}
    for job in raw_jobs:
        key = (job["title"].lower().strip(), job["organization"].lower().strip())
        if not key[0]:
            continue
        if key not in unique or len(job["rawText"]) > len(unique[key]["rawText"]):
            unique[key] = job

    deduped = list(unique.values())
    print(f"[Stage 1] Unique relevant jobs entering Stage 2: {len(deduped)}")

    ranked = run_transformer_pipeline(deduped, top_k_rerank=90)

    priority_90 = [j for j in ranked if j["fitScore"] >= 90 and not j["knockoutFlags"]]
    selected = [j for j in ranked if j["fitScore"] >= 60][:45]
    if len(selected) < 20:
        selected = ranked[:25]

    payload = {
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "modelPipeline": {
            "stage1": "Adzuna (DE/CH/AT/NL) + EURAXESS (Detail-Verified) + Arbeitnow + Jobicy + Remotive + Himalayas + Arbeitsagentur",
            "stage2": "intfloat/multilingual-e5-small (12 Multi-Prototype 4-Track + Source Balancing)",
            "stage3": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (Empirically Calibrated Logit + Skill Anchors)",
        },
        "sourceStats": source_stats,
        "sourceDiagnostics": source_diagnostics,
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
    for j in selected[:12]:
        print(
            f"  - [{j['fitScore']}%] {j['title']} @ {j['organization']} "
            f"({j['city']}, {j['country']} | {j['source']} | E5={j['semanticScore']} | CE={j['rerankScore']} | Flags={j['knockoutFlags']})"
        )


if __name__ == "__main__":
    main()
