"""Checkpointed orchestration for lossless, metered PR reviews."""

import hashlib
import json
from copy import copy
from threading import Condition, Lock

from .gates import GateResult
from .code_context import SymbolIndex
from .harness import ReviewHarness
from .llm import ModelResponseError
from .models import ReviewReport, TaskState, TraceEvent
from .review_batches import parse_batch, plan_batches, token_bound
from .review_planning import BudgetAllocator, ReviewPlan
from .runtime import RuntimeBudgetExceeded, RuntimeCancelled
from .store import utc_now
from .telemetry import ExecutionLedger
from .task_memory import TaskMemory


ENGINE = "batched-v1"
SNAPSHOT = "review-v2-snapshot"
PLAN = "review-v2-plan"
METER = "review-v2-meter"
RESULT = "review-v2-result-"


class TaskBudgetPaused(RuntimeBudgetExceeded):
    pass


class BatchInputTooLarge(RuntimeBudgetExceeded):
    pass


class ReviewConflict(ValueError):
    pass


def checkpoint(checkpoints, name):
    return (checkpoints.get(name) or {}).get("state") or {}


def report_revision(report):
    return hashlib.sha256(json.dumps(report, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class BatchStore:
    """Scope the existing agent checkpoints to one batch on the parent task."""

    def __init__(self, store, task, batch_id, checkpoints):
        self.store = store
        self.task = task
        self.prefix = f"review-v2-batch-{batch_id}:"
        self.checkpoints = {
            name[len(self.prefix):]: value for name, value in checkpoints.items()
            if name.startswith(self.prefix)
        }

    def get(self, _task_id, _tenant_id=None):
        return self.task

    def load_checkpoints(self, _task_id):
        return self.checkpoints

    def save_checkpoint(self, _task_id, name, state, status, attempt):
        self.store.save_checkpoint(self.task["id"], self.prefix + name, state, status, attempt)
        self.checkpoints[name] = {"state": state, "status": status}


class MeteredClient:
    lossless = True

    def __init__(self, client, context, overview, meter, limit, persist, cancelled):
        self.client = client
        self.context = context
        self.overview = overview
        self.meter = meter
        self.limit = limit
        self.persist = persist
        self.cancelled = cancelled
        self.lock = Condition()
        self.allocation = {}
        self.review_policy = {}

    def worker_slots(self, role_budgets):
        # Keep assignment order when the remaining budget cannot cover two full reservations.
        maximum = min(self.context.context_window_tokens - 64, self.context.input_token_budget + 4000)
        pair = sum(min(budget, maximum) for budget in role_budgets[:2])
        return 2 if len(role_budgets) > 1 and self.limit - self.meter["charged_tokens"] >= pair else 1

    def _reserve(self, role, prompt, user, output_cap, remaining, attempt, previous_error):
        with self.lock:
            capacity = min(remaining, self.context.context_window_tokens - 64)
            while True:
                if self.cancelled():
                    raise RuntimeCancelled("Review cancelled")
                spendable = self.limit - self.meter["charged_tokens"]
                # _fit_auxiliary reserves 256 output tokens, which do not count against input.
                fit_limit = min(capacity, spendable, self.context.input_token_budget + 256)
                fitted, estimated = self._fit_auxiliary(prompt, user, fit_limit)
                if estimated > self.context.input_token_budget or estimated + 128 > capacity:
                    raise BatchInputTooLarge(f"{role} request exceeds its configured input/role budget")
                output = min(output_cap, capacity - estimated)
                if attempt == 0:
                    output = min(output, max(256, output_cap // 2), self.allocation.get("first_output_cap", 2000))
                # A sibling may return unused tokens. Wait without holding the accounting lock.
                if self.meter["reserved_tokens"] and spendable < estimated + output:
                    self.lock.wait(timeout=0.5)
                    continue
                if estimated + 128 > spendable:
                    if previous_error:
                        raise TaskBudgetPaused(f"Additional tokens required to retry {role}") from previous_error
                    raise TaskBudgetPaused(f"Additional tokens required before calling {role}")
                output = min(output, spendable - estimated)
                reserved = estimated + output
                updated = dict(self.meter)
                updated["charged_tokens"] += reserved
                updated["reserved_tokens"] += reserved
                updated["pending_calls"] = updated.get("pending_calls", 0) + 1
                self.persist(updated)
                self.meter.update(updated)
                return fitted, output, reserved

    def _settle(self, reserved, calls):
        actual = sum(c.input_tokens + c.output_tokens for c in calls)
        charged = actual or reserved
        with self.lock:
            self.meter["charged_tokens"] += charged - reserved
            self.meter["reported_tokens"] += actual
            if "input_tokens" in self.meter:
                self.meter["input_tokens"] += sum(c.input_tokens for c in calls)
                self.meter["output_tokens"] += sum(c.output_tokens for c in calls)
                self.meter["cost_usd"] = round(self.meter["cost_usd"] + sum(c.cost_usd for c in calls), 8)
                self.meter["failed_model_calls"] += sum(not c.ok for c in calls)
            self.meter["reserved_tokens"] -= reserved
            self.meter["pending_calls"] -= 1
            self.meter["calls"] += 1
            self.lock.notify_all()
            self.persist(self.meter)
        return charged

    def complete_role(self, role, system, user, ledger, output_cap, role_remaining, allow_tools):
        correction = ""
        error = None
        for attempt in range(2):
            prompt = system + correction
            fitted, output, reserved = self._reserve(
                role, prompt, user, output_cap, role_remaining, attempt, error,
            )
            # A shared list slice can include a sibling's concurrent response.
            receipt = ExecutionLedger(ledger.mode, ledger.input_cost_per_million, ledger.output_cost_per_million)
            try:
                action = self.client.complete_json(role, prompt, fitted, receipt, max_tokens=output)
                kind = str(action.get("action", "")).strip().lower() if isinstance(action, dict) else ""
                if kind not in ({"tool", "final"} if allow_tools else {"final"}):
                    raise ModelResponseError(role, "invalid_action")
                if kind == "tool" and not isinstance(action.get("tool"), str):
                    raise ModelResponseError(role, "invalid_tool_action")
                if kind == "final":
                    phase = json.loads(json.loads(fitted)["task"]).get("phase")
                    required = {
                        "delegate": "delegations", "assess-workers": "revision_requests",
                        "finalize": "accepted_finding_indices", "overview": "review_focus",
                    }.get(phase)
                    if role != "lead":
                        required = "decisions" if role == "critic" else "findings"
                    if required and not isinstance(action.get(required), list):
                        raise ModelResponseError(role, "invalid_action_payload")
                return action
            except ModelResponseError as exc:
                error = exc
                ledger.trace(role, "model_response_rejected", code=error.code, attempt=attempt + 1)
                correction = "\nReturn the required complete JSON object with the action and its phase-specific fields."
            finally:
                ledger.merge_model_calls(receipt)
                role_remaining -= self._settle(reserved, receipt.model_calls)
        raise error

    @staticmethod
    def _fit_auxiliary(prompt, user, capacity):
        managed = json.loads(user)
        task = json.loads(managed["task"])
        for key in (None, "working_memory", "recalled_memory", "change_overview", "joint_review", "worker_results"):
            if key and (key != "worker_results" or "candidate_findings" in task):
                task.pop(key, None)
            managed["task"] = json.dumps(task, ensure_ascii=False)
            user = json.dumps(managed, ensure_ascii=False)
            estimated = token_bound(json.dumps([prompt, user], ensure_ascii=False))
            if estimated + 256 <= capacity:
                return user, estimated
        while managed.get("observations"):
            managed["observations"].pop(0)
            user = json.dumps(managed, ensure_ascii=False)
            estimated = token_bound(json.dumps([prompt, user], ensure_ascii=False))
            if estimated + 256 <= capacity:
                break
        if estimated + 256 > capacity and managed.pop("pinned_evidence", None):
            user = json.dumps(managed, ensure_ascii=False)
            estimated = token_bound(json.dumps([prompt, user], ensure_ascii=False))
        return user, estimated


class BatchReview:
    def __init__(self, store, reviewer_factory, budget):
        self.store = store
        self.reviewer_factory = reviewer_factory
        self.budget = budget

    def _save(self, task_id, name, value):
        self.store.save_checkpoint(task_id, name, value)

    def _event(self, task, state, message):
        step = max((event["step"] for event in task.get("trace", [])), default=0) + 1
        event = TraceEvent(step, state, message, utc_now())
        task.setdefault("trace", []).append(event.to_dict())
        return event

    def run(self, task, diff):
        task_id = task["id"]
        saved = self.store.load_checkpoints(task_id)
        snapshot = checkpoint(saved, SNAPSHOT)
        plan = checkpoint(saved, PLAN)
        meter = checkpoint(saved, METER) or {
            "charged_tokens": 0, "reported_tokens": 0, "reserved_tokens": 0, "calls": 0,
            "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "failed_model_calls": 0,
        }
        if meter["reserved_tokens"]:
            # An interrupted provider request may have been billed before the worker died.
            meter["reserved_tokens"] = 0
            meter["calls"] += meter.get("pending_calls", 1)
            meter["pending_calls"] = 0
            self._save(task_id, METER, meter)
        done = self._completed(saved)
        current = None
        reviewer = None
        budget = snapshot.get("task_budget", self.budget) + int(task["input"].get("additional_budget_tokens", 0))

        symbols = None
        symbol_lock = Lock()

        def task_symbols():
            nonlocal symbols
            with symbol_lock:
                if symbols is None:
                    symbols = SymbolIndex.build(diff, task["input"].get("repository_root", ""))
                return symbols

        def configure_client(reviewer, overview):
            reviewer.symbol_provider = task_symbols
            reviewer.client = MeteredClient(
                reviewer.client, reviewer.context_manager, overview, meter, budget,
                lambda value: self._save(task_id, METER, value),
                lambda: self.store.is_cancelled(task_id),
            )

        try:
            if self.store.is_cancelled(task_id):
                raise RuntimeCancelled("Review cancelled")
            if not snapshot:
                raise ReviewConflict("The task's model and version snapshot is missing")
            expected_diff = task["input"].get("diff_sha256")
            if expected_diff and hashlib.sha256(diff.encode("utf-8")).hexdigest() != expected_diff:
                raise ReviewConflict("The stored Diff no longer matches the task fingerprint")
            if not plan:
                self.store.transition(task_id, self._event(task, TaskState.PLANNING, "Planning Diff batches"))
                plan = ReviewPlan.create(diff, snapshot["batch_tokens"], snapshot["roles"], task["input"],
                                         symbols=task_symbols()).to_dict()
                self._save(task_id, PLAN, plan)
            self.store.transition(task_id, self._event(task, TaskState.EXECUTING, "Reviewing planned batches"))
            overview = {
                "text_batches": len(plan["batches"]),
                "file_count": len({path for batch in plan["batches"] for path in batch["files"]}),
                "files": list(dict.fromkeys(
                    path for batch in plan["batches"] for path in batch["files"]
                ))[:35],
                "risk_evidence": "Repository tools when available; otherwise risk is unknown until reviewed.",
            }
            if len(plan["batches"]) > 1:
                guidance = checkpoint(saved, "review-v2-overview")
                if not guidance:
                    reviewer = self.reviewer_factory(BatchStore(self.store, task, 0, saved), snapshot)
                    configure_client(reviewer, overview)
                    ledger = ExecutionLedger("agentic", reviewer.input_cost_per_million, reviewer.output_cost_per_million)
                    response = reviewer._run_lead("overview", {
                        "inventory": overview,
                        "structural_signals": [item for batch in plan["batches"][:10]
                                               for item in batch.get("structural_signals", [])[:2]],
                        "instruction": (
                            'Return {"action":"final","review_focus":["..."]}. From the inventory, identify '
                            'cross-file checks to consider while reviewing batches. State uncertainty when context is missing. '
                            'All text batches will be reviewed.'
                        ),
                    }, None, ledger, f"{task_id}:overview")
                    guidance = {"review_focus": [str(item)[:200] for item in response["review_focus"][:8]],
                                "execution": ledger.summary()}
                    self._save(task_id, "review-v2-overview", guidance)
                overview["lead_focus"] = guidance["review_focus"]
            index = 0
            memory = TaskMemory(plan)
            allocator = BudgetAllocator(plan["batches"], done)
            while index < len(plan["batches"]):
                batch = plan["batches"][index]
                current = batch["id"]
                if current in done:
                    index += 1
                    continue
                if self.store.is_cancelled(task_id):
                    raise RuntimeCancelled("Review cancelled")
                self._save(task_id, "review-v2-current", {"id": current, "status": "running"})
                scope = BatchStore(self.store, task, current, saved)
                reviewer = self.reviewer_factory(scope, snapshot)
                configure_client(reviewer, {**overview, "batch_id": current,
                                           **memory.for_batch(batch, done),
                                           "structural_signals": batch.get("structural_signals", [])})
                allocation = allocator.allocate(batch, budget - meter["charged_tokens"])
                reviewer.client.joint_review = memory.joint_review(batch)
                reviewer.client.allocation = allocation
                reviewer.client.review_policy = {
                    k: batch[k] for k in ("risk", "risk_signals", "strategy", "workers") if k in batch
                }
                if allocation:
                    meter["allocation"] = allocation
                batch_key = f"{task_id}:{current}"
                parsed = parse_batch(batch["diff"])
                try:
                    findings = reviewer.review_with_context(
                        batch_key, batch["diff"], parsed, task["repository"], task["tenant_id"],
                    )
                except BatchInputTooLarge:
                    if not self._split_batch(plan, index):
                        raise
                    overview["text_batches"] = len(plan["batches"])
                    memory = TaskMemory(plan)
                    allocator = BudgetAllocator(plan["batches"], done)
                    self._save(task_id, PLAN, plan)
                    self.store.transition(task_id, self._event(
                        task, TaskState.EXECUTING, f"Split batch {current} to fit the request budget",
                    ))
                    continue
                result = {"findings": [finding.to_dict() for finding in findings],
                          "summary": reviewer.collaboration_summary(batch_key), "allocation": allocation}
                self._save(task_id, RESULT + str(current), result)
                done[current] = result
                allocator.finish(batch)
                index += 1
            if self.store.is_cancelled(task_id):
                raise RuntimeCancelled("Review cancelled")
            self.store.transition(task_id, self._event(task, TaskState.REVIEWING, "Merging completed batches"))
            saved = self.store.load_checkpoints(task_id)
            report = self.build_report(task, done, plan, meter, checkpoint(saved, "review-v2-overview"), saved)
            gated = self._gate_result(done, report.findings)
            # A restart after the last batch checkpoint can skip the whole loop.
            if done and reviewer is None:
                reviewer = self.reviewer_factory(BatchStore(self.store, task, 0, saved), snapshot)
            self.store.succeed(task_id, report, self._event(task, TaskState.SUCCESS, "Review completed"))
            if done and reviewer is not None:
                reviewer._persist_task_memory(
                    task_id, task["tenant_id"], task["repository"], gated,
                    report.files_reviewed, report.collaboration,
                )
            return report
        except TaskBudgetPaused as exc:
            if self.store.is_cancelled(task_id):
                self.store.cancel(task_id, self._event(task, TaskState.CANCELLED, "Review cancelled"))
                return None
            self._save(task_id, "review-v2-current", {"id": current, "status": "paused"})
            self.store.transition(task_id, self._event(task, TaskState.PAUSED_BUDGET, str(exc)))
            if self.store.is_cancelled(task_id):
                self.store.cancel(task_id, self._event(task, TaskState.CANCELLED, "Review cancelled"))
            return None
        except RuntimeCancelled as exc:
            self._save(task_id, "review-v2-current", {"id": current, "status": "cancelled"})
            self.store.cancel(task_id, self._event(task, TaskState.CANCELLED, str(exc)))
            return None
        except Exception as exc:
            self._save(task_id, "review-v2-current", {"id": current, "status": "failed",
                       "error_code": getattr(exc, "code", "input_budget" if isinstance(exc, BatchInputTooLarge) else None)})
            self.store.fail(task_id, str(exc), self._event(task, TaskState.FAILED, "Review failed"))
            if not isinstance(exc, (ValueError, RuntimeBudgetExceeded)):
                try:
                    self.store.record_failure_case(task_id, "execution_error", {"error": str(exc)[:1000]})
                except Exception:
                    pass
            raise

    @staticmethod
    def _split_batch(plan, index):
        batch = plan["batches"][index]
        size = token_bound(batch["diff"])
        if size < 320:
            return False
        try:
            children, _ = plan_batches(batch["diff"], size // 2)
        except ValueError:
            return False
        if len(children) < 2:
            return False
        next_id = plan.get("next_batch_id", max(item["id"] for item in plan["batches"]) + 1)
        for child in children:
            for field in ("risk", "risk_signals", "strategy", "workers", "estimated_calls"):
                if field in batch:
                    child[field] = batch[field]
            if "estimated_calls" in child:
                ReviewPlan.estimate_tokens(child)
            child["id"] = next_id
            next_id += 1
            child["structural_signals"] = [signal for signal in batch.get("structural_signals", [])
                                           if any(span["path"] == signal["path"] and span["side"] == "new"
                                                  and span["start"] <= signal["line"] <= span["end"]
                                                  for span in child["ranges"])]
            for span in child["ranges"]:
                original = next((item for item in batch["ranges"] if (
                    (item["path"], item["side"]) == (span["path"], span["side"])
                    and item["start"] <= span["start"] <= span["end"] <= item["end"]
                )), None)
                if original is None:
                    return False
                span["hunk"] = original["hunk"]
                span["offset"] += original["offset"]
        plan["next_batch_id"] = next_id
        plan["batches"][index:index + 1] = children
        return True

    @staticmethod
    def _completed(saved):
        return {int(name[len(RESULT):]): value["state"] for name, value in saved.items()
                if name.startswith(RESULT) and value["status"] == "completed"}

    @staticmethod
    def coverage(done, plan, current=None):
        current = current or {}
        batches = [{k: v for k, v in batch.items() if k != "diff"}
                   for batch in plan.get("batches", [])]
        for batch in batches:
            bid = batch["id"]
            batch["status"] = ("completed" if bid in done else current.get("status", "pending")
                               if bid == current.get("id") else "pending")
            if bid in done:
                batch["findings"] = len(done[bid].get("findings", []))
                if done[bid].get("allocation"):
                    batch["allocation"] = done[bid]["allocation"]
                batch["executed_strategy"] = done[bid]["summary"].get("collaboration", {}).get("strategy")
        return {"complete": bool(plan) and len(done) == len(batches), "completed": len(done),
                "total": len(batches), "batches": batches, "metadata": plan.get("metadata", [])}

    @staticmethod
    def _gate_result(done, published):
        # Gate counts describe decisions before cross-batch deduplication.
        checks = {"accepted": 0, "rejected": 0}
        rejected = []
        for bid, item in sorted(done.items()):
            summary = item["summary"]
            rejected.extend({**r, "batch_id": bid} for r in summary.get("rejected_findings", []))
            for key, value in summary.get("gates", {}).items():
                if key in ("accepted", "rejected"):
                    checks[key] += value
                elif isinstance(value, dict):
                    gate = checks.setdefault(key, {**value, "rejected": 0})
                    gate["rejected"] += value.get("rejected", 0)
        return GateResult(published, rejected, checks)

    @staticmethod
    def _collaboration(done):
        if not done:
            return {}
        batches = [
            {**(item["summary"].get("collaboration") or {}), "batch_id": bid}
            for bid, item in sorted(done.items())
        ]
        if len(batches) == 1:
            return batches[0]
        # Each Lead owns its own candidate indices. Keep those decisions batch-scoped.
        levels = {"low": 1, "normal": 2, "high": 3}
        summary = {
            "protocol": batches[0].get("protocol", "unknown"), "batches": batches,
            "roles": list(dict.fromkeys(role for b in batches for role in b.get("roles", []))),
            "agent_skills": sorted({name for b in batches for name in b.get("agent_skills", [])}),
            "risk_level": max((b.get("risk_level", "unknown") for b in batches),
                              key=lambda level: levels.get(level, 0)),
            "critic_decisions": [
                {**vote, "batch_id": b["batch_id"]}
                for b in batches for vote in b.get("critic_decisions", [])
            ],
        }
        for key in ("revision_rounds", "scanner_findings", "candidate_findings_before_critic",
                    "accepted_findings"):
            summary[key] = sum(b.get(key, 0) for b in batches)
        return summary

    @staticmethod
    def _components(summaries):
        # This is an audit of capabilities seen across batches, never an authorization source.
        merged = {}
        for summary in summaries:
            for component in summary.get("components", []):
                key = (component["kind"], component["name"])
                aggregate = merged.setdefault(key, dict(component))
                if "tool_permissions" in component:
                    aggregate["tool_permissions"] = sorted(
                        set(aggregate["tool_permissions"]).union(component["tool_permissions"])
                    )
        return list(merged.values())

    @staticmethod
    def _execution(summaries, guide, done, saved, meter):
        runs = [item.get("execution", {}) for item in summaries]
        if guide:
            runs.append(guide.get("execution", {}))
        fields = ("llm_calls", "tool_calls", "total_tokens", "cost_usd", "input_tokens",
                  "output_tokens", "duration_ms", "failed_model_calls", "failed_tool_calls")
        completed = {key: sum(run.get(key, 0) for run in runs) for key in fields}
        # Session ledgers are cumulative. A completed batch already includes its session.
        for name in saved:
            if name.startswith("review-v2-batch-") and name.endswith(":agentic-lead-session"):
                bid = name.split(":", 1)[0].removeprefix("review-v2-batch-")
                if bid.isdigit() and int(bid) not in done:
                    runs.append(checkpoint(saved, name).get("execution", {}))
        execution = {key: sum(run.get(key, 0) for run in runs) for key in fields}
        for key in ("model_call_log", "tool_call_log"):
            execution[key] = [row for run in runs for row in run.get(key, [])]
        execution["completed_scope"] = completed
        execution["budget"] = dict(meter)
        # A missing provider receipt can be charged conservatively without being reported usage.
        execution["llm_calls"] = meter.get("calls", execution["llm_calls"])
        execution["total_tokens"] = meter.get("reported_tokens", execution["total_tokens"])
        for key in ("input_tokens", "output_tokens", "cost_usd", "failed_model_calls"):
            if key in meter:
                execution[key] = meter[key]
        execution["unlogged_calls"] = max(0, execution["llm_calls"] - len(execution["model_call_log"]))
        return execution

    @staticmethod
    def build_report(task, done, plan, meter, guide=None, saved=None):
        from .agentic_core import AgenticReviewer

        summaries = [done[bid]["summary"] for bid in sorted(done)]
        findings = AgenticReviewer._merge(
            ReviewHarness._finding_from_dict(finding)
            for bid in sorted(done) for finding in done[bid]["findings"]
        )
        files = list(dict.fromkeys(path for batch in plan.get("batches", [])
                                  if batch["id"] in done for path in batch["files"]))
        coverage = BatchReview.coverage(done, plan)
        risk = ReviewHarness._risk(findings) if coverage["complete"] and coverage["total"] else "unknown"
        summary = f"Reviewed {coverage['completed']}/{coverage['total']} text batches. Found {len(findings)} actionable issue(s)."
        first = summaries[0] if summaries else {}
        guide = guide or {}
        execution = BatchReview._execution(summaries, guide, done, saved or {}, meter)
        execution["coverage"] = coverage
        collaboration = BatchReview._collaboration(done)
        if guide:
            collaboration["lead_focus"] = guide["review_focus"]
        return ReviewReport(task["repository"], task.get("pull_request"), summary, risk,
                            findings, files, "agentic-reviewer", collaboration,
                            first.get("run_mode") or {}, BatchReview._components(summaries), execution)

    def details(self, task, may_review):
        task = copy(task)
        if task["input"].get("review_engine") != ENGINE:
            task.update(coverage=None, confirmation=None)
            return task
        saved = self.store.load_checkpoints(task["id"])
        plan, done, meter = checkpoint(saved, PLAN), self._completed(saved), checkpoint(saved, METER)
        coverage = self.coverage(done, plan, checkpoint(saved, "review-v2-current"))
        for batch in coverage["batches"]:
            active = checkpoint(saved, f"review-v2-batch-{batch['id']}:agentic-lead-session")
            batch["phase"] = (active.get("session") or {}).get("phase")
        confirmation = checkpoint(saved, "review-v2-confirmation") or None
        snapshot = checkpoint(saved, SNAPSHOT)
        state = task["state"]
        task.update(coverage=coverage, confirmation=confirmation, versions={
            key: snapshot.get(key) for key in ("provider", "model", "prompt_version", "skill_versions")
        }, budget={"limit": snapshot.get("task_budget", self.budget) + int(task["input"].get("additional_budget_tokens", 0)), **meter},
            actions={
                "accept": may_review and state == "SUCCESS" and coverage["complete"] and coverage["total"] > 0 and not confirmation,
                "resume": may_review and state in {"FAILED", "PAUSED_BUDGET"} and not task["cancel_requested"],
                "cancel": may_review and state in {"PENDING", "PLANNING", "EXECUTING", "REVIEWING", "PAUSED_BUDGET"}
                          and not task["cancel_requested"],
            })
        if task["report"] is not None:
            task["report_revision"] = report_revision(task["report"])
        elif plan:
            task["partial_report"] = self.build_report(task, done, plan, meter,
                                                      checkpoint(saved, "review-v2-overview"), saved).to_dict()
        return task
