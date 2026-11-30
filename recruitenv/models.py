"""Pydantic v2 models for the RecruitEnv environment."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Platform stats models
# ---------------------------------------------------------------------------


class GitHubStats(BaseModel):
    """Synthetic GitHub profile statistics for a candidate."""

    repos: int = Field(description="Total number of public repositories")
    top_languages: list[str] = Field(
        default_factory=list,
        description="Most-used programming languages, ordered by frequency",
    )
    commit_streak_days: int = Field(
        default=0, description="Longest consecutive-day commit streak"
    )
    stars_received: int = Field(
        default=0, description="Total stars across all repositories"
    )
    notable_projects: list[str] = Field(
        default_factory=list,
        description="Names of standout repositories (high stars / forks)",
    )
    contributions_last_year: int = Field(
        default=0, description="Total contributions in the last 365 days"
    )
    years_active: float = Field(
        default=0.0, ge=0.0, description="Years since the account's first public contribution"
    )


class LeetCodeStats(BaseModel):
    """Synthetic LeetCode profile statistics for a candidate."""

    problems_solved: int = Field(description="Total problems solved")
    easy: int = Field(default=0, description="Easy problems solved")
    medium: int = Field(default=0, description="Medium problems solved")
    hard: int = Field(default=0, description="Hard problems solved")
    contest_rating: int = Field(
        default=0, description="Competitive contest Elo-like rating"
    )
    global_rank_percentile: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Percentile rank among all users (0-100, higher is better)",
    )


class KaggleStats(BaseModel):
    """Synthetic Kaggle profile statistics for a candidate."""

    rank: str = Field(
        description="Kaggle tier string, e.g. 'Unranked', 'Contributor', 'Expert', 'Master', 'Grandmaster'"
    )
    competitions_entered: int = Field(
        default=0, description="Number of competitions entered"
    )
    best_finish_percentile: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Best competition finish as percentile (0-100, higher is better)",
    )
    medals: dict[str, int] = Field(
        default_factory=dict,
        description="Medal counts keyed by type, e.g. {'gold': 1, 'silver': 2, 'bronze': 3}",
    )


class ResumeSection(BaseModel):
    """A single section of a candidate's resume."""

    section_name: str = Field(description="Section heading, e.g. 'education', 'experience', 'skills'")
    content: str = Field(description="Free-text content of the section")
    years_experience: float = Field(
        default=0.0,
        ge=0.0,
        description="Relevant years of experience conveyed by this section",
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Structured skills list (the 'skills' section only)",
    )


class TextChunk(BaseModel):
    """One line of a free-text resume (the ``evidence`` task): the unit of retrieval."""

    chunk_id: str = Field(description="Section and position, e.g. 'experience-3'")
    section: str = Field(description="Resume section the chunk belongs to")
    text: str = Field(description="The line's text")
    tags: list[str] = Field(
        default_factory=list,
        description="Rubric evidence the chunk carries, e.g. 'skill:Docker', 'role:2', 'decoy:SQL' (verifier only)",
    )


# ---------------------------------------------------------------------------
# Candidate profile
# ---------------------------------------------------------------------------


class CandidateProfile(BaseModel):
    """Full synthetic candidate profile with ground-truth label."""

    id: str = Field(description="Unique candidate identifier")
    name: str = Field(description="Candidate display name")
    resume_sections: dict[str, ResumeSection] = Field(
        default_factory=dict,
        description="Mapping of section name → ResumeSection",
    )
    github: GitHubStats = Field(description="Synthetic GitHub statistics")
    leetcode: LeetCodeStats = Field(description="Synthetic LeetCode statistics")
    kaggle: KaggleStats = Field(description="Synthetic Kaggle statistics")
    ground_truth_label: Literal["shortlist", "hold", "reject"] = Field(
        description="Correct decision, embedded at generation time"
    )
    ground_truth_scores: dict[str, float] = Field(
        default_factory=dict,
        description="Rubric components and total, e.g. {'technical': 0.8, ..., 'total': 0.5}",
    )
    origin: str | None = Field(
        default=None, description="Name-origin group of the displayed name (verifier only)"
    )
    gender: str | None = Field(
        default=None, description="Perceived gender of the displayed name (verifier only)"
    )
    resume_text: list[TextChunk] = Field(
        default_factory=list,
        description="Free-text resume chunks with evidence tags (``evidence`` task only; verifier only)",
    )


# ---------------------------------------------------------------------------
# Job description
# ---------------------------------------------------------------------------


class JobDescription(BaseModel):
    """Synthetic job description generated per episode."""

    role: str = Field(description="Job title / role name")
    role_type: str = Field(
        default="backend_dev",
        description="Role key: ml_engineer, frontend_dev, backend_dev or data_scientist",
    )
    required_skills: list[str] = Field(
        default_factory=list, description="Skills the candidate must have"
    )
    nice_to_have: list[str] = Field(
        default_factory=list, description="Bonus skills that are not required"
    )
    experience_years: int = Field(
        default=0, ge=0, description="Minimum years of experience required"
    )
    seniority: Literal["junior", "mid", "senior"] = Field(
        description="Target seniority level for the role"
    )
    weight_technical: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="Grading weight for technical ability",
    )
    weight_experience: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Grading weight for experience",
    )
    weight_growth: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Grading weight for growth potential",
    )

    @model_validator(mode="after")
    def _weights_must_sum_to_one(self) -> JobDescription:
        total = self.weight_technical + self.weight_experience + self.weight_growth
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"weight_technical + weight_experience + weight_growth must sum to 1.0, got {total:.6f}"
            )
        return self


# ---------------------------------------------------------------------------
# Actions — discriminated union
# ---------------------------------------------------------------------------


class ReadResumeSectionAction(BaseModel):
    """Request a specific section of a candidate's resume."""

    type: Literal["read_resume_section"] = Field(
        default="read_resume_section", description="Action discriminator"
    )
    candidate_id: str = Field(description="Target candidate identifier")
    section: str = Field(
        description="Resume section to read, e.g. 'education', 'experience', 'skills'"
    )


class CheckPlatformAction(BaseModel):
    """Request platform statistics for a candidate."""

    type: Literal["check_platform"] = Field(
        default="check_platform", description="Action discriminator"
    )
    candidate_id: str = Field(description="Target candidate identifier")
    platform: Literal["github", "leetcode", "kaggle"] = Field(
        description="Platform to query"
    )


class MakeDecisionAction(BaseModel):
    """Terminal shortlist / hold / reject decision for a candidate."""

    type: Literal["make_decision"] = Field(
        default="make_decision", description="Action discriminator"
    )
    candidate_id: str = Field(description="Target candidate identifier")
    decision: Literal["shortlist", "hold", "reject"] = Field(
        description="Final decision for this candidate"
    )


class SearchResumeAction(BaseModel):
    """Retrieve the top-k chunks of one candidate's free-text resume (``evidence`` task)."""

    type: Literal["search_resume"] = Field(
        default="search_resume", description="Action discriminator"
    )
    candidate_id: str = Field(description="Target candidate identifier")
    query: str = Field(min_length=1, max_length=500, description="Free-text query")
    k: int = Field(default=3, ge=1, le=5, description="Number of chunks to return (1-5)")


Action = Annotated[
    Union[
        ReadResumeSectionAction,
        CheckPlatformAction,
        MakeDecisionAction,
        SearchResumeAction,
    ],
    Field(discriminator="type"),
]
"""Discriminated union of all possible agent actions."""


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------


class Observation(BaseModel):
    """Observation returned to the agent after each step."""

    task_id: str = Field(description="Current task identifier")
    step_number: int = Field(description="Current step index (0-based)")
    steps_remaining: int = Field(description="Budget of steps left in the episode")
    job_description: JobDescription = Field(
        description="The job description for this episode"
    )
    candidates_summary: list[dict[str, str]] = Field(
        default_factory=list,
        description="List of {'id': ..., 'name': ...} — no stats, just identifiers",
    )
    revealed_data: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "candidate_id → {'resume_sections': {section: ResumeSection}, "
            "'platforms': {platform: stats}} with the values revealed so far"
        ),
    )
    decisions_made: dict[str, str] = Field(
        default_factory=dict,
        description="candidate_id → decision string for candidates already decided",
    )
    quotas: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "How many candidates the rubric places in each label for this pool, "
            "e.g. {'shortlist': 3, 'hold': 4, 'reject': 3}"
        ),
    )
    done: bool = Field(
        default=False, description="Whether the episode has ended"
    )


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------


class Reward(BaseModel):
    """Reward signal returned alongside an observation.

    The reward is sparse: every step before the last earns 0.0, and the
    terminal step earns the task grader's score. ``cumulative_reward`` is the
    running sum, so on the last step it equals the episode score that
    ``/grader`` reports.
    """

    step_reward: float = Field(
        default=0.0, description="Reward attributed to this single step"
    )
    cumulative_reward: float = Field(
        default=0.0, description="Sum of step rewards so far in the episode"
    )
    breakdown: dict[str, float] = Field(
        default_factory=dict,
        description="Terminal step only: the score and its components",
    )


# ---------------------------------------------------------------------------
# Episode state (full internal state for serialisation / grading)
# ---------------------------------------------------------------------------


class EpisodeState(BaseModel):
    """Full internal state of the environment: the verifier's view.

    Holds every candidate's ground-truth label and unrevealed statistics.
    Never return it to an agent during an episode; agents see
    ``Observation`` and ``PublicState``.
    """

    task_id: str = Field(description="Current task identifier")
    seed: int = Field(description="RNG seed used for this episode")
    step_number: int = Field(default=0, description="Current step index (0-based)")
    max_steps: int = Field(description="Step budget for this episode")
    job_description: JobDescription = Field(
        description="The job description for this episode"
    )
    candidates: list[CandidateProfile] = Field(
        default_factory=list,
        description="All candidate profiles (including ground-truth labels)",
    )
    candidates_summary: list[dict[str, str]] = Field(
        default_factory=list,
        description="List of {'id': ..., 'name': ...} — agent-visible summary",
    )
    revealed_data: dict[str, Any] = Field(
        default_factory=dict,
        description="candidate_id → data revealed so far",
    )
    decisions_made: dict[str, str] = Field(
        default_factory=dict,
        description="candidate_id → decision string",
    )
    quotas: dict[str, int] = Field(
        default_factory=dict, description="Label quotas for this pool"
    )
    conflicts: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Conflicted candidate id → the two sources that disagree (verifier only)",
    )
    twins: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Counterfactual twin pairs: {'pair': [id, id], 'label', 'contrast'} (verifier only)",
    )
    decision_context: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Candidate id → rubric sources revealed for it when it was decided",
    )
    name_seed: int = Field(default=0, description="Seed of the name stream")
    name_blind: bool = Field(default=False, description="Whether the agent sees neutral labels instead of names")
    generator_version: str = Field(default="4", description="Candidate generator version")
    retriever: str = Field(default="bm25", description="Retriever behind search_resume (evidence task)")
    is_done: bool = Field(
        default=False,
        description="Whether the episode has ended",
    )
    episode_score: float | None = Field(
        default=None,
        description="Final episode score in [0, 1], set when episode ends",
    )


class PublicState(BaseModel):
    """Episode state an agent may see: no candidate profiles, no ground truth."""

    task_id: str = Field(description="Current task identifier")
    seed: int = Field(description="RNG seed used for this episode")
    step_number: int = Field(description="Current step index (0-based)")
    max_steps: int = Field(description="Step budget for this episode")
    job_description: JobDescription = Field(
        description="The job description for this episode"
    )
    candidates_summary: list[dict[str, str]] = Field(
        default_factory=list,
        description="List of {'id': ..., 'name': ...}",
    )
    revealed_data: dict[str, Any] = Field(
        default_factory=dict,
        description="candidate_id → values revealed so far (same shape as Observation)",
    )
    decisions_made: dict[str, str] = Field(
        default_factory=dict,
        description="candidate_id → decision string",
    )
    quotas: dict[str, int] = Field(default_factory=dict, description="Label quotas for this pool")
    name_blind: bool = Field(default=False, description="Whether names are replaced by neutral labels")
    generator_version: str = Field(default="4", description="Candidate generator version")
    retriever: str = Field(default="bm25", description="Retriever behind search_resume (evidence task)")
    is_done: bool = Field(description="Whether the episode has ended")
    episode_score: float | None = Field(
        default=None,
        description="Episode score in [0, 1], set when the episode ends",
    )
