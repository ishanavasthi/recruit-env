"""Evidence task — 'Evidence Search'.

10 candidates; shortlist the best 3. Each resume is free text: the job skills
a candidate has and their dated roles are spread over a summary, experience
bullets, projects and a skills list, written with aliases and mixed with
decoys (``recruitenv.resume_text``). Reading a section costs steps in
proportion to its usual length; ``search_resume`` returns the top lines of
one resume for one step. The budget covers the three platform checks and a
decision for everyone, plus a few searches per candidate, but not a full read
of every resume.

Scored like easy: weighted decision accuracy, exact shortlist, twin gate
(on the evidence revealed rather than on the raw lines).
"""

from __future__ import annotations

from recruitenv.tasks.base import TaskConfig
from recruitenv.tasks.easy_task import EasyGrader

EVIDENCE_CONFIG = TaskConfig(
    id="evidence",
    name="Evidence Search",
    description=(
        "Screen 10 candidates whose resumes are free text; find the evidence "
        "with search or full reads under a budget below a full read. Shortlist the best 3."
    ),
    difficulty="medium",
    max_steps=70,
    candidate_count=10,
    label_distribution={"shortlist": 3, "hold": 4, "reject": 3},
    success_threshold=0.75,
    resume_text=True,
    read_costs={"summary": 1, "experience": 3, "projects": 2, "skills": 1, "education": 1},
)


class EvidenceGrader(EasyGrader):
    """Grader for the evidence task: the easy grader's checks and gate."""

    threshold = EVIDENCE_CONFIG.success_threshold
