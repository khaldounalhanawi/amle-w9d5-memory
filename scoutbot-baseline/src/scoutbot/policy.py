from dataclasses import dataclass
from typing import Optional

AUTO_APPROVE_UNDER = 50.0
LEAD_APPROVES_UNDER = 500.0
REPEAT_REFUND_THRESHOLD = 3
SUPPORT_LEAD = "support_lead"
BILLING_MANAGER = "billing_manager"
NOBODY = "scoutbot"

_AUTHORISED = {
	SUPPORT_LEAD: {SUPPORT_LEAD, BILLING_MANAGER},
	BILLING_MANAGER: {BILLING_MANAGER},
}


@dataclass(frozen=True)
class Approval:
	needs_human: bool
	approver: str
	reason: str

	@property
	def route(self) -> str:
		return "escalate" if self.needs_human else "auto_approve"


def decide_approval(
	amount: float,
	plan: str,
	past_refunds_90d: int,
	priority: str,
) -> Approval:
	if past_refunds_90d >= REPEAT_REFUND_THRESHOLD:
		return Approval(
			needs_human=True,
			approver=BILLING_MANAGER,
			reason=f"{past_refunds_90d} refunds in the last 90 days",
		)
	if amount >= LEAD_APPROVES_UNDER:
		return Approval(
			needs_human=True,
			approver=BILLING_MANAGER,
			reason=f"EUR {amount:.2f} is at or above the EUR {LEAD_APPROVES_UNDER:.0f} limit",
		)
	if amount >= AUTO_APPROVE_UNDER:
		return Approval(
			needs_human=True,
			approver=SUPPORT_LEAD,
			reason=f"EUR {amount:.2f} needs a second pair of eyes",
		)
	if priority == "high":
		return Approval(
			needs_human=True,
			approver=SUPPORT_LEAD,
			reason="triaged high priority, so a person should see it",
		)
	return Approval(
		needs_human=False,
		approver=NOBODY,
		reason=f"EUR {amount:.2f} on a clean account, under every threshold",
	)


def approval_for_state(state: dict) -> Approval:
	customer = state.get("customer") or {}
	triage = state.get("triage") or {}
	return decide_approval(
		amount=float(state.get("refund_amount") or 0.0),
		plan=str(customer.get("plan") or "unknown"),
		past_refunds_90d=int(customer.get("past_refunds_90d") or 0),
		priority=str(triage.get("priority") or ""),
	)


def is_authorised(required: str, actual: Optional[str]) -> bool:
	if not required or required == NOBODY:
		return True
	return actual in _AUTHORISED.get(required, set())
