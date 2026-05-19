"""
Banking LangGraph State — Pydantic + Reducers
==============================================
Demonstrates all three reducer patterns you'll use in production:
  1. Annotated[list, operator.add]   — append-only (audit log, messages)
  2. Annotated[X, lambda old, new]   — custom merge logic
  3. Plain field (no reducer)        — last-write-wins (scalar values)
"""

import operator
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, field_validator, model_validator


# ---------------------------------------------------------------------------
# Sub-models (nested Pydantic models are fine inside state)
# ---------------------------------------------------------------------------

class AuditEntry(BaseModel):
    timestamp: str
    node: str
    action: str
    amount: float | None = None


class FraudSignal(BaseModel):
    rule_id: str
    severity: Literal["low", "medium", "high"]
    description: str


# ---------------------------------------------------------------------------
# Custom reducer function — used for fraud signals
# Keeps only the highest-severity signal to avoid flooding downstream nodes
# ---------------------------------------------------------------------------

def keep_highest_severity(
    existing: list[FraudSignal],
    new: list[FraudSignal]
) -> list[FraudSignal]:
    """
    Custom reducer: merge new fraud signals in, but deduplicate by rule_id
    and keep the highest severity version of any duplicate.
    """
    combined = {s.rule_id: s for s in existing}
    severity_rank = {"low": 1, "medium": 2, "high": 3}

    for signal in new:
        existing_signal = combined.get(signal.rule_id)
        if existing_signal is None:
            combined[signal.rule_id] = signal
        elif severity_rank[signal.severity] > severity_rank[existing_signal.severity]:
            combined[signal.rule_id] = signal  # upgrade to higher severity

    return list(combined.values())


# ---------------------------------------------------------------------------
# Main State class
# ---------------------------------------------------------------------------

class TransactionState(BaseModel):
    """
    Banking transaction processing state for LangGraph.

    Reducer cheat-sheet:
      Annotated[list, operator.add]         → appends new items to the list
      Annotated[list, keep_highest_severity] → custom merge via your function
      plain field                            → overwritten on each update
    """

    # CRITICAL: Required when any field uses Annotated with arbitrary reducer types
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # ------------------------------------------------------------------
    # Reducer 1: operator.add  — append-only list
    # Each node can add entries; nothing is ever lost.
    # Perfect for: audit trails, message history, LLM conversation turns.
    # ------------------------------------------------------------------
    audit_log: Annotated[list[AuditEntry], operator.add] = []

    # ------------------------------------------------------------------
    # Reducer 2: custom reducer function
    # Your own Python function controls how old + new values are merged.
    # Perfect for: deduplication, priority queues, conflict resolution.
    # ------------------------------------------------------------------
    fraud_signals: Annotated[list[FraudSignal], keep_highest_severity] = []

    # ------------------------------------------------------------------
    # Reducer 3: plain fields — NO Annotated, no reducer
    # Last node to write wins. Used for scalar values that represent
    # "current state" not "accumulated history".
    # ------------------------------------------------------------------
    transaction_id: str
    account_id: str
    amount: float
    currency: str = "GBP"
    status: Literal["pending", "fraud_review", "approved", "rejected"] = "pending"
    risk_score: float = 0.0
    rejection_reason: str | None = None

    # ------------------------------------------------------------------
    # Pydantic validators — enforced on every state write
    # ------------------------------------------------------------------

    @field_validator("amount")
    @classmethod
    def amount_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Transaction amount must be positive, got {v}")
        return round(v, 2)  # banking: always normalise to 2 decimal places

    @field_validator("risk_score")
    @classmethod
    def risk_score_must_be_normalised(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"risk_score must be between 0.0 and 1.0, got {v}")
        return v

    @field_validator("account_id")
    @classmethod
    def account_id_format(cls, v: str) -> str:
        if not v.startswith("ACC-") or len(v) != 12:
            raise ValueError(f"account_id must follow format ACC-XXXXXXXX, got '{v}'")
        return v

    @model_validator(mode="after")
    def rejected_transaction_must_have_reason(self) -> "TransactionState":
        """Cross-field validation: business rule enforced at state level."""
        if self.status == "rejected" and self.rejection_reason is None:
            raise ValueError("A rejected transaction must include a rejection_reason")
        return self


# ---------------------------------------------------------------------------
# Example: simulating what LangGraph nodes return
# In real LangGraph, each node returns a dict — the graph merges it into state
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # --- Initial state (graph entry point creates this) ---
    state = TransactionState(
        transaction_id="TXN-20240501-001",
        account_id="ACC-GB12345X",
        amount=1500.00,
    )
    print("Initial state:")
    print(f"  status      : {state.status}")
    print(f"  audit_log   : {state.audit_log}")
    print(f"  fraud_signals: {state.fraud_signals}")

    # --- Node 1: compliance_check node returns a partial update ---
    # In LangGraph this is: `return {"audit_log": [...], "risk_score": 0.3}`
    # The reducer on audit_log APPENDS; risk_score is plain overwrite.
    node1_output = {
        "audit_log": [
            AuditEntry(
                timestamp="2024-05-01T10:00:00Z",
                node="compliance_check",
                action="AML screening passed",
                amount=1500.00,
            )
        ],
        "risk_score": 0.3,
    }

    # Simulating LangGraph's merge: audit_log uses operator.add
    merged_audit = state.audit_log + node1_output["audit_log"]  # reducer applied
    state = state.model_copy(update={
        "audit_log": merged_audit,
        "risk_score": node1_output["risk_score"],
    })

    print("\nAfter compliance_check node:")
    print(f"  risk_score  : {state.risk_score}")
    print(f"  audit_log entries: {len(state.audit_log)}")

    # --- Node 2: fraud_detection node adds signals ---
    node2_output = {
        "fraud_signals": [
            FraudSignal(rule_id="RULE-01", severity="low", description="Unusual time of day"),
            FraudSignal(rule_id="RULE-02", severity="high", description="Cross-border velocity breach"),
        ],
        "status": "fraud_review",
        "audit_log": [
            AuditEntry(
                timestamp="2024-05-01T10:00:01Z",
                node="fraud_detection",
                action="2 signals raised",
            )
        ],
    }

    # Simulate merge: custom reducer for fraud_signals, operator.add for audit_log
    merged_signals = keep_highest_severity(state.fraud_signals, node2_output["fraud_signals"])
    merged_audit   = state.audit_log + node2_output["audit_log"]

    state = state.model_copy(update={
        "fraud_signals": merged_signals,
        "status": node2_output["status"],
        "audit_log": merged_audit,
    })

    print("\nAfter fraud_detection node:")
    print(f"  status      : {state.status}")
    print(f"  fraud_signals: {[(s.rule_id, s.severity) for s in state.fraud_signals]}")
    print(f"  audit_log entries: {len(state.audit_log)}")

    # --- Validator demo: invalid amount raises immediately ---
    print("\nValidator demo — negative amount:")
    try:
        bad_state = TransactionState(
            transaction_id="TXN-BAD",
            account_id="ACC-GB12345X",
            amount=-500.00,  # This will raise
        )
    except Exception as e:
        print(f"  Caught: {e}")

    # --- Validator demo: rejected without reason ---
    print("\nValidator demo — rejected without reason:")
    try:
        bad_state = state.model_copy(update={"status": "rejected"})
    except Exception as e:
        print(f"  Caught: {e}")

    # --- Correct rejection ---
    approved_state = state.model_copy(update={
        "status": "rejected",
        "rejection_reason": "RULE-02: Cross-border velocity breach exceeded threshold",
        "audit_log": state.audit_log + [
            AuditEntry(
                timestamp="2024-05-01T10:00:05Z",
                node="decision_node",
                action="Transaction rejected",
            )
        ],
    })
    print(f"\nFinal status : {approved_state.status}")
    print(f"Reason       : {approved_state.rejection_reason}")
    print(f"Full audit trail ({len(approved_state.audit_log)} entries):")
    for entry in approved_state.audit_log:
        print(f"  [{entry.timestamp}] {entry.node} → {entry.action}")
