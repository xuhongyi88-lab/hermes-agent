from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


TASK_CONTROL_SYSTEM_GUIDANCE = """
For bounded investigation and troubleshooting tasks, prefer minimum sufficient evidence over exhaustive fact collection.
If the user gives explicit answer boundaries, follow those exactly.
Once the required questions are covered by authoritative evidence and there is no strong conflict, stop discovering new facts and answer directly.
""".strip()


DISCOVERY_TOOL_NAMES = frozenset(
    {
        "browser_back",
        "browser_click",
        "browser_console",
        "browser_get_images",
        "browser_navigate",
        "browser_press",
        "browser_scroll",
        "browser_snapshot",
        "browser_type",
        "browser_vision",
        "ha_get_state",
        "ha_list_entities",
        "ha_list_services",
        "read_file",
        "search_files",
        "terminal",
        "web_extract",
        "web_search",
    }
)

NON_DISCOVERY_TOOL_NAMES = frozenset(
    {
        "clarify",
        "memory",
        "session_search",
        "skill_manage",
        "todo",
    }
)

_QUESTION_LINE_RE = re.compile(r"^\s*(?:\d+[\.\)]:?|\d+[、．]|[-*•])\s*(.+?)\s*$")
_FORBIDDEN_RE = re.compile(
    r"(?:don't|do not|avoid|skip|no need|不要|别|不谈|不要复述|不要继续|别再|先别)",
    re.IGNORECASE,
)
_INVESTIGATION_RE = re.compile(
    r"(?:why|root cause|cause|status|blocker|investigat|debug|diagnos|triage|check|checks|workflow|review|approval|merge|ci|pr\b|"
    r"为什么|原因|根因|状态|阻塞|排查|调查|诊断|查清|检查|审批|合并|卡住)",
    re.IGNORECASE,
)
_EXPLICIT_ANSWER_SHAPE_RE = re.compile(
    r"(?:只回答|仅回答|只说|只给我|结论先说|不要复述|do not restate|only answer|answer only|keep it to)",
    re.IGNORECASE,
)
_STAY_IN_SESSION_RE = re.compile(
    r"(?:别换会话|就在这条|留在当前会话|先别\s*/new|不要\s*/new|继续就行|don't start fresh|stay in this session|keep this session)",
    re.IGNORECASE,
)
_WHY_RE = re.compile(r"(?:why|因为|原因|根因|为什么)", re.IGNORECASE)
_ACTION_RE = re.compile(
    r"(?:what action|next action|what.*need|what.*missing|missing action|need to|required action|"
    r"缺什么动作|还缺什么动作|需要什么动作|怎么办|怎么做|需要什么|还缺什么)",
    re.IGNORECASE,
)
_STATUS_RE = re.compile(
    r"(?:status|state|mergeable|merge_state|mergestatestatus|workflow|check|checks|job|jobs|approval|review|ci|"
    r"状态|审批|检查|工作流|合并)",
    re.IGNORECASE,
)
_TIMEOUT_RE = re.compile(r"(?:timed out|timeout|time out)", re.IGNORECASE)

_EN_STOPWORDS = {
    "about",
    "after",
    "again",
    "answer",
    "because",
    "before",
    "check",
    "checks",
    "current",
    "directly",
    "does",
    "enter",
    "from",
    "have",
    "into",
    "just",
    "need",
    "reported",
    "state",
    "status",
    "that",
    "them",
    "there",
    "these",
    "this",
    "those",
    "what",
    "when",
    "where",
    "which",
    "while",
    "why",
}
_ZH_STOPWORDS = {
    "为什么",
    "什么",
    "现在",
    "当前",
    "还有",
    "还缺",
    "动作",
    "状态",
    "原因",
    "根因",
    "继续",
    "不要",
    "只回答",
    "复述",
}
_STRONG_CONFLICT_KEYS = {
    "conclusion",
    "mergeable",
    "mergeablestate",
    "mergeablestate",
    "mergestatestatus",
    "reviewdecision",
    "state",
    "status",
}


@dataclass
class TaskCapsule:
    single_goal: str
    must_answer: list[str]
    forbidden_expansion: list[str]
    stop_rule: str = "minimum_sufficient_evidence"
    answer_shape: str | None = None
    user_prefers_same_session: bool = False


@dataclass
class EvidenceRecord:
    source_tool: str
    authority: bool
    text: str
    tokens: set[str]
    signals: set[str]
    key_values: dict[str, str]


@dataclass
class StopGateDecision:
    decision: str
    satisfied_questions: list[str] = field(default_factory=list)
    missing_questions: list[str] = field(default_factory=list)
    strong_conflicts: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class SessionHygieneState:
    compression_count: int = 0
    consecutive_api_timeouts: int = 0
    consecutive_tool_timeouts: int = 0
    interrupt_residue: bool = False
    boundary_drift_count: int = 0
    user_prefers_same_session: bool = False

    def warning_signals(self) -> list[str]:
        signals: list[str] = []
        if self.compression_count >= 8:
            signals.append(f"compression_count={self.compression_count}")
        if self.consecutive_api_timeouts >= 1:
            signals.append(f"api_timeout_risk={self.consecutive_api_timeouts}")
        if self.consecutive_tool_timeouts >= 1:
            signals.append(f"tool_timeout_risk={self.consecutive_tool_timeouts}")
        if self.interrupt_residue:
            signals.append("interrupt_residue")
        if self.boundary_drift_count >= 1:
            signals.append(f"boundary_drift_count={self.boundary_drift_count}")
        return signals

    def restart_signals(self) -> list[str]:
        signals: list[str] = []
        if self.compression_count >= 12:
            signals.append(f"compression_count={self.compression_count}")
        if self.consecutive_api_timeouts >= 2:
            signals.append(f"consecutive_api_timeouts={self.consecutive_api_timeouts}")
        if self.consecutive_tool_timeouts >= 2:
            signals.append(f"consecutive_tool_timeouts={self.consecutive_tool_timeouts}")
        if self.interrupt_residue:
            signals.append("interrupt_residue")
        if self.boundary_drift_count >= 2:
            signals.append(f"boundary_drift_count={self.boundary_drift_count}")
        return signals

    def has_warning(self) -> bool:
        return bool(self.warning_signals())

    def should_restart(self) -> bool:
        if self.user_prefers_same_session:
            return False
        return bool(self.restart_signals())


@dataclass
class TaskControlState:
    capsule: TaskCapsule | None
    hygiene: SessionHygieneState
    evidence: list[EvidenceRecord] = field(default_factory=list)
    blocked_discovery_calls: list[str] = field(default_factory=list)
    decision: StopGateDecision = field(default_factory=lambda: StopGateDecision(decision="continue"))

    @classmethod
    def from_user_message(cls, user_message: str, *, compression_count: int = 0) -> "TaskControlState":
        capsule = build_task_capsule(user_message)
        hygiene = SessionHygieneState(
            compression_count=max(0, int(compression_count or 0)),
            user_prefers_same_session=bool(capsule and capsule.user_prefers_same_session),
        )
        state = cls(capsule=capsule, hygiene=hygiene)
        state.reevaluate()
        return state

    def is_active(self) -> bool:
        return self.capsule is not None

    def update_compression_count(self, compression_count: int) -> None:
        self.hygiene.compression_count = max(0, int(compression_count or 0))
        self.reevaluate()

    def note_interrupt_residue(self) -> None:
        self.hygiene.interrupt_residue = True
        self.reevaluate()

    def note_api_timeout(self) -> None:
        self.hygiene.consecutive_api_timeouts += 1
        self.reevaluate()

    def note_api_success(self) -> None:
        self.hygiene.consecutive_api_timeouts = 0
        self.reevaluate()

    def note_blocked_discovery(self, tool_name: str) -> None:
        self.blocked_discovery_calls.append(tool_name)
        self.hygiene.boundary_drift_count += 1
        self.reevaluate()

    def observe_tool_result(self, tool_name: str, result: str, *, tool_failed: bool = False) -> None:
        record = build_evidence_record(tool_name, result)
        if record is not None:
            self.evidence.append(record)
        if tool_failed and _TIMEOUT_RE.search(result or ""):
            self.hygiene.consecutive_tool_timeouts += 1
        else:
            self.hygiene.consecutive_tool_timeouts = 0
        self.reevaluate()

    def should_block_tool(self, tool_name: str) -> bool:
        if self.decision.decision not in {"answer_now", "restart_session"}:
            return False
        return is_discovery_tool(tool_name)

    def blocked_tool_message(self, tool_name: str) -> str:
        if self.decision.decision == "answer_now":
            return (
                f"[Task Control] Discovery tool '{tool_name}' was blocked. "
                "Stop Gate is set to answer_now because minimum sufficient evidence "
                "already covers the required questions. Do not gather new external "
                "facts. Answer now using the requested answer shape."
            )
        return (
            f"[Task Control] Discovery tool '{tool_name}' was blocked. "
            "Stop Gate is set to restart_session because the current session is "
            "degraded and more reliable investigation would require a fresh turn. "
            "Do not continue discovery in this session. If more evidence is still "
            "required, recommend /new and carry forward only the task capsule."
        )

    def build_user_context(self) -> str:
        if not self.capsule:
            return ""

        parts = ["[Task Control]"]
        parts.append(f"single_goal: {self.capsule.single_goal}")
        if self.capsule.must_answer:
            parts.append("must_answer:")
            for idx, question in enumerate(self.capsule.must_answer, 1):
                parts.append(f"{idx}. {question}")
        if self.capsule.forbidden_expansion:
            parts.append("forbidden_expansion:")
            for item in self.capsule.forbidden_expansion:
                parts.append(f"- {item}")
        parts.append("stop_rule: minimum sufficient evidence wins over completeness.")
        parts.append(
            "hard_evidence: one authoritative fact per required question is enough unless there is a strong conflict."
        )
        parts.append(
            "discovery_tools: tools used to fetch new external facts; local answer formatting is not discovery."
        )
        if self.capsule.answer_shape:
            parts.append(f"explicit_answer_shape: {self.capsule.answer_shape}")
        else:
            parts.append(
                "default_answer_contract: current state / root cause / required next action / uncertainties (omit uncertainties if none)."
            )

        warning_signals = self.hygiene.warning_signals()
        if warning_signals:
            parts.append("session_hygiene_warning:")
            for signal in warning_signals:
                parts.append(f"- {signal}")
            if self.hygiene.user_prefers_same_session:
                parts.append(
                    "- user_override: stay in the current session, but make the degradation risk explicit if it matters."
                )

        if self.decision.decision != "continue":
            parts.append(f"stop_gate_decision: {self.decision.decision}")
            if self.decision.satisfied_questions:
                parts.append("satisfied_questions:")
                for item in self.decision.satisfied_questions:
                    parts.append(f"- {item}")
            if self.decision.missing_questions:
                parts.append("missing_questions:")
                for item in self.decision.missing_questions:
                    parts.append(f"- {item}")
            if self.decision.strong_conflicts:
                parts.append("strong_conflicts:")
                for item in self.decision.strong_conflicts:
                    parts.append(f"- {item}")
            if self.decision.reason:
                parts.append(f"decision_reason: {self.decision.reason}")

        if self.blocked_discovery_calls:
            parts.append(
                "blocked_discovery_calls: " + ", ".join(self.blocked_discovery_calls[-3:])
            )

        return "\n".join(parts)

    def reevaluate(self) -> StopGateDecision:
        self.decision = evaluate_stop_gate(self.capsule, self.evidence, self.hygiene)
        return self.decision


def build_task_capsule(user_message: str) -> TaskCapsule | None:
    raw = (user_message or "").strip()
    if not raw:
        return None

    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    must_answer: list[str] = []
    forbidden_expansion: list[str] = []
    explicit_shape_lines: list[str] = []

    for line in lines:
        match = _QUESTION_LINE_RE.match(line)
        if match:
            must_answer.append(_clean_line(match.group(1)))
        elif _FORBIDDEN_RE.search(line):
            forbidden_expansion.append(_clean_line(line))
        if _EXPLICIT_ANSWER_SHAPE_RE.search(line):
            explicit_shape_lines.append(_clean_line(line))

    if not must_answer:
        for line in lines:
            cleaned = _clean_line(line)
            if not cleaned:
                continue
            if _FORBIDDEN_RE.search(cleaned):
                continue
            if cleaned.endswith("?") or cleaned.endswith("？") or _WHY_RE.search(cleaned) or _ACTION_RE.search(cleaned):
                must_answer.append(cleaned)

    investigation_mode = bool(
        must_answer
        or forbidden_expansion
        or explicit_shape_lines
        or _INVESTIGATION_RE.search(raw)
    )
    if not investigation_mode:
        return None

    single_goal = _derive_single_goal(lines, must_answer)
    if not must_answer and single_goal:
        must_answer = [single_goal]
    must_answer = _limit_questions(must_answer)

    answer_shape = explicit_shape_lines[0] if explicit_shape_lines else None
    return TaskCapsule(
        single_goal=single_goal,
        must_answer=must_answer,
        forbidden_expansion=forbidden_expansion,
        answer_shape=answer_shape,
        user_prefers_same_session=bool(_STAY_IN_SESSION_RE.search(raw)),
    )


def is_discovery_tool(tool_name: str) -> bool:
    name = (tool_name or "").strip()
    if not name:
        return False
    if name in NON_DISCOVERY_TOOL_NAMES:
        return False
    if name in DISCOVERY_TOOL_NAMES:
        return True
    return name.startswith("browser_")


def build_evidence_record(tool_name: str, result: str) -> EvidenceRecord | None:
    text = flatten_tool_result_text(result)
    if not text:
        return None
    authority = is_discovery_tool(tool_name)
    tokens = extract_keywords(text)
    signals = extract_signals(text)
    key_values = extract_key_values(result)
    return EvidenceRecord(
        source_tool=tool_name,
        authority=authority,
        text=text,
        tokens=tokens,
        signals=signals,
        key_values=key_values,
    )


def evaluate_stop_gate(
    capsule: TaskCapsule | None,
    evidence: list[EvidenceRecord],
    hygiene: SessionHygieneState,
) -> StopGateDecision:
    if not capsule:
        return StopGateDecision(decision="continue", reason="task capsule disabled")

    strong_conflicts = find_strong_conflicts(evidence)
    satisfied: list[str] = []
    missing: list[str] = []
    for question in capsule.must_answer:
        if question_is_satisfied(question, evidence):
            satisfied.append(question)
        else:
            missing.append(question)

    if capsule.must_answer and not missing and not strong_conflicts:
        return StopGateDecision(
            decision="answer_now",
            satisfied_questions=satisfied,
            strong_conflicts=strong_conflicts,
            reason="minimum sufficient evidence already covers every required question",
        )

    if missing and hygiene.should_restart():
        return StopGateDecision(
            decision="restart_session",
            satisfied_questions=satisfied,
            missing_questions=missing,
            strong_conflicts=strong_conflicts,
            reason="session hygiene is degraded and reliable discovery now needs a fresh session",
        )

    return StopGateDecision(
        decision="continue",
        satisfied_questions=satisfied,
        missing_questions=missing,
        strong_conflicts=strong_conflicts,
        reason="more evidence is still required",
    )


def question_is_satisfied(question: str, evidence: list[EvidenceRecord]) -> bool:
    question_lower = question.lower()
    anchors = extract_keywords(question)
    authoritative_evidence = [record for record in evidence if record.authority]
    combined_signals: set[str] = set()
    for evidence_record in authoritative_evidence:
        combined_signals.update(evidence_record.signals)

    is_why_question = bool(_WHY_RE.search(question))
    is_action_question = bool(_ACTION_RE.search(question))
    is_status_question = bool(_STATUS_RE.search(question))

    if not (is_why_question or is_action_question or is_status_question):
        required_overlap = 1 if len(anchors) <= 1 else 2
        for evidence_record in authoritative_evidence:
            if len(anchors & evidence_record.tokens) >= required_overlap:
                return True

    if (
        "mergestatestatus" in question_lower
        or "mergeable" in question_lower
        or "unknown" in question_lower
    ) and {"approval_required", "no_jobs_or_checks"} <= combined_signals:
        return True

    if (
        "no checks reported" in question_lower
        or ("check" in question_lower and is_why_question)
        or ("checks" in question_lower and is_status_question)
    ) and "no_jobs_or_checks" in combined_signals:
        return True

    if is_action_question:
        if combined_signals & {"approval_required", "needs_action"}:
            return True

    if is_status_question:
        if {"approval_required", "no_jobs_or_checks"} <= combined_signals:
            return True
        if combined_signals & {"no_jobs_or_checks", "status_observed"}:
            return True

    return False


def find_strong_conflicts(evidence: list[EvidenceRecord]) -> list[str]:
    observed: dict[str, str] = {}
    conflicts: list[str] = []
    for record in evidence:
        if not record.authority:
            continue
        for key, value in record.key_values.items():
            if key not in _STRONG_CONFLICT_KEYS:
                continue
            if key not in observed:
                observed[key] = value
                continue
            if observed[key] != value:
                conflicts.append(f"{key}: {observed[key]} != {value}")
    return sorted(set(conflicts))


def flatten_tool_result_text(result: str) -> str:
    if result is None:
        return ""
    raw = str(result).strip()
    if not raw:
        return ""

    try:
        parsed = json.loads(raw)
    except Exception:
        return _normalize_space(raw)

    parts: list[str] = []
    _walk_json(parsed, parts)
    return _normalize_space(" ".join(parts))


def extract_key_values(result: str) -> dict[str, str]:
    raw = (result or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except Exception:
        return {}

    out: dict[str, str] = {}

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                normalized_key = _normalize_key(key)
                if isinstance(value, (str, int, float, bool)) and normalized_key in _STRONG_CONFLICT_KEYS:
                    out[normalized_key] = _normalize_space(str(value).lower())
                elif isinstance(value, (dict, list)):
                    _walk(value)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    _walk(item)

    _walk(parsed)
    return out


def extract_signals(text: str) -> set[str]:
    lowered = text.lower()
    compact = lowered.replace(" ", "")
    signals: set[str] = set()

    if (
        "action_required" in lowered
        or "awaiting approval from a maintainer" in lowered
        or "awaiting approval" in lowered
    ):
        signals.add("approval_required")
        signals.add("needs_action")

    if (
        "completed with no jobs" in lowered
        or '"jobs":[]' in compact
        or "'jobs':[]" in compact
        or "check_runs\":[]" in compact
        or "checkruns\":[]" in compact
        or "no checks reported" in lowered
        or "statuscheckrollup:null" in compact
        or "statuscheckrollup\":null" in compact
        or "statuscheckrollup':null" in compact
    ):
        signals.add("no_jobs_or_checks")
        signals.add("status_observed")

    if any(token in lowered for token in ("mergeable", "mergeable_state", "mergestatestatus", "reviewdecision")):
        signals.add("status_observed")

    if any(token in lowered for token in ("need ", "needs ", "must ", "requires ", "required ")):
        signals.add("needs_action")

    if _TIMEOUT_RE.search(text):
        signals.add("timeout")

    return signals


def extract_keywords(text: str) -> set[str]:
    if not text:
        return set()

    tokens: set[str] = set()
    for match in re.findall(r"`([^`]+)`|\"([^\"]+)\"|'([^']+)'", text):
        for candidate in match:
            candidate = _normalize_token(candidate)
            if candidate:
                tokens.add(candidate)

    for token in re.findall(r"[A-Za-z0-9_./:-]{3,}", text):
        normalized = _normalize_token(token)
        if normalized and normalized not in _EN_STOPWORDS:
            tokens.add(normalized)

    for token in re.findall(r"[\u4e00-\u9fff]{2,8}", text):
        normalized = token.strip()
        if normalized and normalized not in _ZH_STOPWORDS:
            tokens.add(normalized)

    return tokens


def _walk_json(node: Any, parts: list[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            parts.append(str(key))
            _walk_json(value, parts)
        return
    if isinstance(node, list):
        for item in node:
            _walk_json(item, parts)
        return
    if node is None:
        return
    parts.append(str(node))


def _derive_single_goal(lines: list[str], must_answer: list[str]) -> str:
    for line in lines:
        cleaned = _clean_line(line)
        if not cleaned:
            continue
        if cleaned in must_answer:
            continue
        if _FORBIDDEN_RE.search(cleaned):
            continue
        if _EXPLICIT_ANSWER_SHAPE_RE.search(cleaned):
            continue
        if cleaned.endswith(":") or cleaned.endswith("："):
            continue
        return cleaned
    if must_answer:
        return must_answer[0]
    return _clean_line(lines[0]) if lines else "Investigate the current task"


def _limit_questions(questions: list[str]) -> list[str]:
    cleaned = [_clean_line(question) for question in questions if _clean_line(question)]
    if len(cleaned) <= 5:
        return cleaned
    head = cleaned[:4]
    merged_tail = "Combine the remaining required answers into one grouped answer: " + "; ".join(cleaned[4:])
    return head + [merged_tail]


def _clean_line(text: str) -> str:
    stripped = (text or "").strip()
    stripped = re.sub(r"^\s*(?:\d+[\.\)]:?|\d+[、．]|[-*•])\s*", "", stripped)
    return _normalize_space(stripped.rstrip(":："))


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").strip().lower())


def _normalize_token(token: str) -> str:
    normalized = _normalize_space(str(token or "").strip().lower())
    normalized = normalized.strip(".,:;!?()[]{}")
    if normalized.endswith("s") and len(normalized) > 4:
        normalized = normalized[:-1]
    return normalized
