"""Free-text resumes for the ``evidence`` task (text version 1).

The two rubric inputs a resume carries, the job skills a candidate has and
their years of experience, are written into a multi-section resume instead of
a structured list:

- every job skill the candidate has appears once, under its canonical name or
  an alias (``ALIASES``), in the skills list, an experience bullet or a
  project bullet;
- years of experience are spread over 1 to 4 dated roles, each header giving
  its own span ("Role 2 of 3: ..., Mar 2019 to Jun 2021 (2 years 3 months)");
- some bullets mention near-miss terms (``DECOYS``) for job skills the
  candidate lacks, and fluff bullets carry no skill at all.

Each line is one chunk, the unit of retrieval. The **matching rule** is
public: a chunk evidences a skill when the skill's canonical name or one of
its aliases appears in it as a whole token sequence (lowercase; tokens are
runs of letters and digits). Reading the whole resume with this rule gives
exactly the rubric's inputs (``tests/test_generator.py`` checks it).

Determinism: the structure of a resume (which chunks exist, where each skill
is planted, which alias or decoy is used, the role spans) comes from a
stream keyed by the candidate's *structural key*; the cosmetic words
(employers, titles, project names) come from a stream keyed by its position.
The twin of a pair shares its source's structural key, so twins differ only
in cosmetic words. Names are never written. numpy only, no network.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

import numpy as np

from recruitenv.models import CandidateProfile, JobDescription, TextChunk

TEXT_VERSION = "1"

SECTIONS: tuple[str, ...] = ("summary", "experience", "projects", "skills", "education")
# Sections that can carry rubric evidence; education never does.
EVIDENCE_SECTIONS: tuple[str, ...] = ("summary", "experience", "projects", "skills")

_TAG_STRUCTURE, _TAG_TEXT_COSMETIC = 201, 202
PRESENT = (2026, 11)   # the month every current role runs to
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# Where a skill the candidate has is written, and how often.
PLACEMENTS: tuple[str, ...] = ("list_canonical", "list_alias", "experience", "project")
PLACEMENT_P: tuple[float, ...] = (0.35, 0.15, 0.30, 0.20)
ALIAS_IN_BULLET_P = 0.6     # a bullet names the skill by an alias rather than its canonical name
DECOY_P = 0.5               # chance a missing required skill gets a decoy mention

# Published alias table: every surface form that counts as the skill.
ALIASES: dict[str, tuple[str, ...]] = {
    # ml_engineer
    "PyTorch": ("Torch", "torchvision"),
    "TensorFlow": ("TF2", "Keras"),
    "scikit-learn": ("sklearn",),
    "MLOps": ("ML platform", "model deployment"),
    "Docker": ("containers", "Dockerfiles"),
    "Triton": (),
    "ONNX": (),
    "Ray": (),
    "Kubernetes": ("k8s", "Helm charts", "EKS"),
    "Spark": ("PySpark", "Databricks"),
    # frontend_dev
    "React": ("ReactJS", "JSX"),
    "TypeScript": ("TS", "TSX"),
    "CSS": ("Sass", "Tailwind", "stylesheets"),
    "Webpack": ("module bundling",),
    "Testing": ("Jest", "Cypress", "unit tests"),
    "Next.js": ("NextJS",),
    "GraphQL": ("Apollo",),
    "Storybook": (),
    "Figma": (),
    "A11y": ("accessibility", "WCAG"),
    # backend_dev
    "REST APIs": ("RESTful services", "HTTP APIs"),
    "SQL": ("PostgreSQL", "MySQL"),
    "CI/CD": ("GitHub Actions", "Jenkins", "continuous integration"),
    "System Design": ("distributed systems", "scalable architecture"),
    "gRPC": ("protobuf",),
    "Kafka": ("event streaming",),
    "Redis": ("ElastiCache",),
    "Terraform": ("infrastructure as code",),
    # data_scientist
    "pandas": ("DataFrames",),
    "statistics": ("statistical modeling", "hypothesis testing"),
    "visualization": ("matplotlib", "seaborn", "data viz"),
    "A/B testing": ("split tests", "controlled experiments"),
    "dbt": ("data build tool",),
    "Airflow": ("DAG scheduling",),
    "Tableau": (),
    "Bayesian methods": ("Bayesian inference", "PyMC"),
}

# Published decoy table: near-misses that never count as the skill.
DECOYS: dict[str, tuple[str, ...]] = {
    "PyTorch": ("JAX", "Theano"),
    "TensorFlow": ("Caffe",),
    "scikit-learn": ("scikit-image",),
    "MLOps": ("DevOps",),
    "Docker": ("virtual machines", "Vagrant"),
    "React": ("Vue", "Angular"),
    "TypeScript": ("CoffeeScript",),
    "CSS": ("HTML",),
    "Webpack": ("Gulp",),
    "Testing": ("TestFlight",),
    "REST APIs": ("SOAP",),
    "SQL": ("NoSQL", "MongoDB"),
    "CI/CD": ("code reviews",),
    "System Design": ("UI design", "graphic design"),
    "pandas": ("spreadsheets",),
    "statistics": ("descriptive reporting",),
    "visualization": ("computer vision", "visual design"),
    "A/B testing": ("unit testing",),
}

_OUTCOMES = (
    "cut release time in half", "ship a customer-facing launch", "remove a nightly manual step",
    "halve the error rate", "support three new markets", "unblock the analytics roadmap",
    "speed up onboarding", "retire a legacy service",
)
_THINGS = (
    "an internal tool", "a billing service", "a reporting pipeline", "a search feature",
    "an onboarding flow", "a scheduling service", "a metrics backend", "an admin console",
)
_FLUFF = (
    "Mentored two junior engineers.", "Led weekly planning with product and design.",
    "Cut on-call pages by a third.", "Wrote onboarding docs for new hires.",
    "Ran the team's incident reviews.", "Presented quarterly results to leadership.",
    "Reduced cloud spend by 20 percent.", "Coordinated a vendor migration.",
    "Interviewed and hired four engineers.", "Owned the quarterly roadmap for a small team.",
)
_FOCUS = (
    "reliable product delivery", "customer-facing products", "internal platforms",
    "data products", "small, fast-moving teams", "long-lived codebases",
)
_EXP_TEMPLATES = ("Used {x} to {o}.", "Built {t} with {x}.", "Introduced {x} across the team to {o}.")
_PROJ_TEMPLATES = ("{p}: {t} built with {x}.", "{p}: side project using {x} to {o}.")
_PROJ_FLUFF = ("{p}: weekend project, documented and open to contributors.", "{p}: small tool used by friends.")
_ROLE_TITLES = ("Software Engineer", "Developer", "Engineer", "Programmer", "Technical Lead", "Senior Engineer")
_EMPLOYERS = (
    "a Series-B startup", "a Fortune 500 company", "a mid-size SaaS firm", "an open-source foundation",
    "a consulting agency", "a fintech company", "a logistics company", "a healthcare provider",
    "a media company", "a public-sector agency",
)

_TOKEN = re.compile(r"[a-z0-9]+")
_ROLE = re.compile(r"^Role (\d+) of (\d+): .*\((\d+) years? (\d+) months?\)$")


# ---------------------------------------------------------------------------
# the public matching rule
# ---------------------------------------------------------------------------


def tokens(text: str) -> list[str]:
    """Lowercase runs of letters and digits."""
    return _TOKEN.findall(text.lower())


def _contains(seq: list[str], sub: list[str]) -> bool:
    n = len(sub)
    return n > 0 and any(seq[i : i + n] == sub for i in range(len(seq) - n + 1))


def surface_forms(skill: str) -> tuple[str, ...]:
    return (skill, *ALIASES.get(skill, ()))


def skills_in(text: str, skills: Iterable[str]) -> set[str]:
    """The skills in *skills* that *text* evidences under the matching rule."""
    toks = tokens(text)
    return {s for s in skills if any(_contains(toks, tokens(f)) for f in surface_forms(s))}


def keyword_hits(text: str, skills: Iterable[str]) -> set[str]:
    """Skills whose canonical name alone appears (no aliases): the naive rule."""
    toks = tokens(text)
    return {s for s in skills if _contains(toks, tokens(s))}


def parse_role(text: str) -> tuple[int, int, int] | None:
    """``(index, count, months)`` from a role header, else ``None``."""
    m = _ROLE.match(text)
    if not m:
        return None
    i, n, years, months = map(int, m.groups())
    return i, n, 12 * years + months


def years_from_months(months: int) -> float:
    return round(months / 12, 1)


def job_skills(jd: JobDescription) -> list[str]:
    return list(jd.required_skills) + [s for s in jd.nice_to_have if s not in jd.required_skills]


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------


def _month_name(index: int) -> str:
    """Month index (years * 12 + month - 1) as "Mar 2019"."""
    return f"{_MONTHS[index % 12]} {index // 12}"


def _split_months(rng: np.random.Generator, total: int) -> list[int]:
    max_roles = min(4, max(1, total // 9))
    n = int(rng.integers(1, max_roles + 1))
    while n > 1 and total < 3 * n:
        n -= 1
    parts = np.full(n, 3) + rng.multinomial(total - 3 * n, np.ones(n) / n)
    return [int(p) for p in parts]


def generate(
    profile: CandidateProfile,
    jd: JobDescription,
    cosmetics: dict[str, Any],
    seed: int,
    pool_size: int,
    structural_key: int,
    cosmetic_key: int,
) -> list[TextChunk]:
    """The text chunks of one candidate's resume, with verifier-only evidence tags."""
    rng = np.random.default_rng([seed, pool_size, structural_key, _TAG_STRUCTURE])
    cos = np.random.default_rng([seed, pool_size, cosmetic_key, _TAG_TEXT_COSMETIC])

    have = {s.lower() for s in profile.resume_sections["skills"].skills}
    jskills = job_skills(jd)
    years = profile.resume_sections["experience"].years_experience
    months = int(round(years * 12))
    assert years_from_months(months) == years, (years, months)

    # -- structure (shared by twins) --
    planted: dict[str, list[tuple[str, str]]] = {"list": [], "experience": [], "project": []}
    for s in jskills:
        if s.lower() not in have:
            continue
        where = str(rng.choice(PLACEMENTS, p=PLACEMENT_P))
        aliases = ALIASES.get(s, ())
        if where == "list_canonical" or (where == "list_alias" and not aliases):
            planted["list"].append((s, s))
        elif where == "list_alias":
            planted["list"].append((s, str(rng.choice(aliases))))
        else:
            form = str(rng.choice(aliases)) if aliases and rng.random() < ALIAS_IN_BULLET_P else s
            planted[where].append((s, form))
    decoys: list[tuple[str, str, str]] = []   # (skill, form, where)
    for s in jd.required_skills:
        if s.lower() in have or s not in DECOYS or rng.random() >= DECOY_P:
            continue
        decoys.append((s, str(rng.choice(DECOYS[s])), "experience" if rng.random() < 0.6 else "project"))
    others = [s for s in profile.resume_sections["skills"].skills if s not in jskills]

    spans = _split_months(rng, months)
    gaps = [int(rng.integers(0, 7)) for _ in spans[1:]]
    n_roles = len(spans)
    exp_items: list[tuple[str, Any]] = [("skill", p) for p in planted["experience"]]
    exp_items += [("decoy", d) for d in decoys if d[2] == "experience"]
    proj_items: list[tuple[str, Any]] = [("skill", p) for p in planted["project"]]
    proj_items += [("decoy", d) for d in decoys if d[2] == "project"]
    # bullets per role: at least one, enough for the planted items, at most two plus overflow
    order = rng.permutation(len(exp_items))
    exp_items = [exp_items[int(i)] for i in order]
    per_role: list[list[tuple[str, Any]]] = [[] for _ in range(n_roles)]
    for j, item in enumerate(exp_items):
        per_role[j % n_roles].append(item)
    for bullets in per_role:
        target = int(rng.integers(1, 3))
        while len(bullets) < target:
            bullets.append(("fluff", int(rng.integers(0, len(_FLUFF)))))
    n_proj = max(len(proj_items), int(rng.integers(2, 4)))
    order = rng.permutation(len(proj_items))
    proj_items = [proj_items[int(i)] for i in order]
    while len(proj_items) < n_proj:
        proj_items.append(("fluff", int(rng.integers(0, len(_PROJ_FLUFF)))))
    templ = {"exp": [int(rng.integers(0, len(_EXP_TEMPLATES))) for _ in range(len(exp_items) + 8)],
             "proj": [int(rng.integers(0, len(_PROJ_TEMPLATES))) for _ in range(len(proj_items) + 4)],
             "o": [int(rng.integers(0, len(_OUTCOMES))) for _ in range(16)],
             "t": [int(rng.integers(0, len(_THINGS))) for _ in range(16)]}
    focus = int(rng.integers(0, len(_FOCUS)))
    list_forms = [f for _, f in planted["list"]] + others
    list_order = [list_forms[int(i)] for i in rng.permutation(len(list_forms))]

    # -- cosmetic words (differ between twins) --
    titles = [str(cos.choice(_ROLE_TITLES)) for _ in spans]
    employers = [str(cos.choice(_EMPLOYERS)) for _ in spans]
    projects = list(cosmetics["projects"]) + [str(x) for x in cos.choice(["tool-kit", "notes-app", "tracker", "planner",
                                                                           "log-viewer", "sync-daemon"], size=4,
                                                                          replace=False)]

    chunks: list[TextChunk] = []

    def add(section: str, text: str, tags: list[str]) -> None:
        idx = sum(1 for c in chunks if c.section == section)
        chunks.append(TextChunk(chunk_id=f"{section}-{idx}", section=section, text=text, tags=tags))

    k_t = k_o = 0

    def fill(kind: str, template: str, x: str, p: str = "") -> str:
        nonlocal k_t, k_o
        out = template.format(x=x, o=_OUTCOMES[templ["o"][k_o % 16]], t=_THINGS[templ["t"][k_t % 16]], p=p)
        k_t += 1
        k_o += 1
        return out

    add("summary", f"{titles[-1]} focused on {_FOCUS[focus]}.", [])

    # roles, most recent first
    end = PRESENT[0] * 12 + PRESENT[1] - 1
    bounds = []
    for r in range(n_roles - 1, -1, -1):
        start = end - spans[r]
        bounds.append((r, start, end))
        if r > 0:
            end = start - gaps[r - 1]
    bounds.sort()
    e_t = 0
    for r, start, stop in reversed(bounds):
        last = r == n_roles - 1
        span = spans[r]
        add("experience",
            f"Role {r + 1} of {n_roles}: {titles[r]}, {employers[r]}, {_month_name(start)} to "
            f"{'present' if last else _month_name(stop)} ({span // 12} years {span % 12} months)",
            [f"role:{r + 1}"])
        for kind, item in per_role[r]:
            if kind == "fluff":
                add("experience", _FLUFF[item], [])
                continue
            text = fill("exp", _EXP_TEMPLATES[templ["exp"][e_t]], item[1])
            e_t += 1
            add("experience", text, [f"skill:{item[0]}"] if kind == "skill" else [f"decoy:{item[0]}"])

    for j, (kind, item) in enumerate(proj_items):
        p = projects[j % len(projects)]
        if kind == "fluff":
            add("projects", _PROJ_FLUFF[item].format(p=p), [])
            continue
        text = fill("proj", _PROJ_TEMPLATES[templ["proj"][j]], item[1], p)
        add("projects", text, [f"skill:{item[0]}"] if kind == "skill" else [f"decoy:{item[0]}"])

    add("skills", "Skills: " + ", ".join(list_order) + ".", [f"skill:{s}" for s, _ in planted["list"]])
    add("education", profile.resume_sections["education"].content, [])
    return chunks


# ---------------------------------------------------------------------------
# reading a text record (what an agent has seen)
# ---------------------------------------------------------------------------


def seen_chunks(record: dict[str, Any] | None) -> dict[str, dict[str, str]]:
    """``{chunk_id: {"section", "text"}}`` for every chunk in a revealed text record."""
    out: dict[str, dict[str, str]] = {}
    record = record or {}
    for name, sec in (record.get("resume_sections") or {}).items():
        for c in sec.get("chunks") or []:
            out[c["chunk_id"]] = {"section": name, "text": c["text"]}
    for cid, hit in (record.get("search_hits") or {}).items():
        out[cid] = {"section": hit["section"], "text": hit["text"]}
    return out


def is_text_record(record: dict[str, Any] | None) -> bool:
    if not record:
        return False
    if record.get("search_hits"):
        return True
    return any("chunks" in sec for sec in (record.get("resume_sections") or {}).values())


def text_evidence(record: dict[str, Any] | None, jd: JobDescription) -> dict[str, Any]:
    """What a text record says about the rubric inputs.

    Returns ``found`` (job skills evidenced), ``complete`` (every evidence
    section read in full, so an unfound skill is absent), ``roles``
    (``{index: months}`` seen) and ``role_count`` (from any header seen).
    """
    seen = seen_chunks(record)
    found: set[str] = set()
    roles: dict[int, int] = {}
    count = None
    jskills = job_skills(jd)
    for c in seen.values():
        found |= skills_in(c["text"], jskills)
        parsed = parse_role(c["text"])
        if parsed:
            i, n, m = parsed
            roles[i] = m
            count = n
    full = set((record or {}).get("resume_sections") or {})
    return {"found": found, "complete": set(EVIDENCE_SECTIONS) <= full, "roles": roles, "role_count": count}


def evidence_tags(record: dict[str, Any] | None, chunks: list[TextChunk]) -> list[str]:
    """Evidence tags (``skill:...``, ``role:...``) of the chunks seen in *record*; decoys excluded."""
    seen = seen_chunks(record)
    tags = {t for c in chunks if c.chunk_id in seen for t in c.tags if not t.startswith("decoy:")}
    return sorted(tags)
