"""SupportDesk triage task: the ground-truth routing policy.

The agent reads a support ticket, classifies it, does the minimal required
lookups, then takes exactly one terminal action. The policy table below
defines the efficient path per intent -- this is what GRPO teaches the model
to follow. The executable tools themselves live in src/sequential_tools.py.

Dependency-free (stdlib only) so rewards can be unit-tested anywhere.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyEntry:
    """Ground-truth efficient workflow for one intent."""

    category: str
    reads: tuple  # read tools required between classify and the terminal
    terminal: str  # correct terminal tool

    @property
    def optimal_calls(self) -> int:
        """Number of calls on the efficient path (classify + reads + terminal)."""
        return 1 + len(self.reads) + 1


# intent -> efficient workflow. This mapping IS the policy the model learns.
POLICY = {
    # ACCOUNT
    "create_account": PolicyEntry("ACCOUNT", (), "send_info"),
    "delete_account": PolicyEntry("ACCOUNT", ("lookup_customer",), "escalate"),
    "edit_account": PolicyEntry("ACCOUNT", ("lookup_customer",), "update_account"),
    "switch_account": PolicyEntry("ACCOUNT", (), "send_info"),
    "recover_password": PolicyEntry("ACCOUNT", (), "send_info"),
    "registration_problems": PolicyEntry("ACCOUNT", (), "escalate"),
    # CANCELLATION_FEE
    "check_cancellation_fee": PolicyEntry("CANCELLATION_FEE", ("check_policy",), "send_info"),
    # CONTACT
    "contact_customer_service": PolicyEntry("CONTACT", (), "send_info"),
    "contact_human_agent": PolicyEntry("CONTACT", (), "escalate"),
    # DELIVERY
    "delivery_options": PolicyEntry("DELIVERY", ("check_policy",), "send_info"),
    "delivery_period": PolicyEntry("DELIVERY", ("lookup_order",), "send_info"),
    # FEEDBACK
    "complaint": PolicyEntry("FEEDBACK", (), "escalate"),
    "review": PolicyEntry("FEEDBACK", (), "send_info"),
    # INVOICE
    "check_invoice": PolicyEntry("INVOICE", ("lookup_order",), "send_info"),
    "get_invoice": PolicyEntry("INVOICE", ("lookup_order",), "send_info"),
    # NEWSLETTER
    "newsletter_subscription": PolicyEntry("NEWSLETTER", (), "update_account"),
    # ORDER
    "cancel_order": PolicyEntry("ORDER", ("lookup_order",), "cancel_order"),
    "change_order": PolicyEntry("ORDER", ("lookup_order",), "update_order"),
    "place_order": PolicyEntry("ORDER", (), "send_info"),
    "track_order": PolicyEntry("ORDER", ("lookup_order",), "send_info"),
    # PAYMENT
    "check_payment_methods": PolicyEntry("PAYMENT", ("check_policy",), "send_info"),
    "payment_issue": PolicyEntry("PAYMENT", ("lookup_order",), "escalate"),
    # REFUND
    "check_refund_policy": PolicyEntry("REFUND", ("check_policy",), "send_info"),
    "get_refund": PolicyEntry("REFUND", ("lookup_order",), "process_refund"),
    "track_refund": PolicyEntry("REFUND", ("lookup_order",), "send_info"),
    # SHIPPING_ADDRESS
    "change_shipping_address": PolicyEntry("SHIPPING_ADDRESS", ("lookup_order",), "update_order"),
    "set_up_shipping_address": PolicyEntry("SHIPPING_ADDRESS", ("lookup_customer",), "update_account"),
}

# Any intent found in the data but missing above routes to a safe default.
DEFAULT_POLICY = PolicyEntry("CONTACT", (), "escalate")
