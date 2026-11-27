import pytest

from scoutbot.policy import (
	AUTO_APPROVE_UNDER,
	BILLING_MANAGER,
	LEAD_APPROVES_UNDER,
	NOBODY,
	REPEAT_REFUND_THRESHOLD,
	SUPPORT_LEAD,
	approval_for_state,
	decide_approval,
	is_authorised,
)


@pytest.mark.parametrize(
	"amount, past_refunds, priority, expected_human, expected_approver",
	[
		(0.0, 0, "low", False, NOBODY),
		(12.5, 0, "medium", False, NOBODY),
		(49.99, 0, "low", False, NOBODY),
		(50.0, 0, "low", True, SUPPORT_LEAD),
		(499.99, 0, "low", True, SUPPORT_LEAD),
		(500.0, 0, "low", True, BILLING_MANAGER),
		(900.0, 2, "high", True, BILLING_MANAGER),
		(12.5, REPEAT_REFUND_THRESHOLD, "low", True, BILLING_MANAGER),
		(0.0, 4, "low", True, BILLING_MANAGER),
		(0.0, 0, "high", True, SUPPORT_LEAD),
	],
)
def test_the_approval_table(amount, past_refunds, priority, expected_human, expected_approver):
	decision = decide_approval(
		amount=amount, plan="pro", past_refunds_90d=past_refunds, priority=priority
	)

	assert decision.needs_human is expected_human
	assert decision.approver == expected_approver


def test_every_decision_explains_itself():
	for amount, refunds, priority in [(900.0, 0, "low"), (0.0, 5, "low"), (0.0, 0, "high")]:
		decision = decide_approval(
			amount=amount, plan="pro", past_refunds_90d=refunds, priority=priority
		)
		assert decision.reason
		assert decision.reason == decision.reason.strip()


def test_the_boundaries_are_where_the_constants_say_they_are():
	just_under = decide_approval(
		amount=AUTO_APPROVE_UNDER - 0.01, plan="free", past_refunds_90d=0, priority="low"
	)
	exactly_at = decide_approval(
		amount=AUTO_APPROVE_UNDER, plan="free", past_refunds_90d=0, priority="low"
	)

	assert just_under.needs_human is False
	assert exactly_at.needs_human is True
	assert exactly_at.approver == SUPPORT_LEAD

	assert (
		decide_approval(
			amount=LEAD_APPROVES_UNDER, plan="free", past_refunds_90d=0, priority="low"
		).approver
		== BILLING_MANAGER
	)


def test_the_route_follows_from_the_decision():
	assert decide_approval(900.0, "pro", 0, "low").route == "escalate"
	assert decide_approval(1.0, "pro", 0, "low").route == "auto_approve"


def test_approval_for_state_unpacks_the_facts_it_needs():
	state = {
		"refund_amount": 900.0,
		"customer": {"plan": "pro", "past_refunds_90d": 1},
		"triage": {"priority": "high"},
	}

	decision = approval_for_state(state)

	assert decision.approver == BILLING_MANAGER
	assert "900.00" in decision.reason


def test_a_half_built_state_cannot_cross_a_threshold_by_accident():
	decision = approval_for_state({})

	assert decision.needs_human is False
	assert decision.approver == NOBODY


def test_a_string_amount_does_not_silently_disable_the_policy():
	decision = approval_for_state({"refund_amount": "900.0", "customer": {}, "triage": {}})

	assert decision.approver == BILLING_MANAGER


@pytest.mark.parametrize(
	"required, actual, expected",
	[
		(SUPPORT_LEAD, SUPPORT_LEAD, True),
		(SUPPORT_LEAD, BILLING_MANAGER, True),
		(BILLING_MANAGER, SUPPORT_LEAD, False),
		(BILLING_MANAGER, BILLING_MANAGER, True),
		(BILLING_MANAGER, "intern", False),
		(SUPPORT_LEAD, None, False),
		(SUPPORT_LEAD, "", False),
		(NOBODY, None, True),
		("", None, True),
	],
)
def test_is_authorised(required, actual, expected):
	assert is_authorised(required, actual) is expected


def test_authorisation_is_not_authentication():
	assert is_authorised(BILLING_MANAGER, BILLING_MANAGER) is True
