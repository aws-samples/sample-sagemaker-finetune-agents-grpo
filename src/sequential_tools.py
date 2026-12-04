"""Executable tools for the multi-turn SupportDesk agent.

The tools must actually RUN: TRL's GRPOTrainer(tools=...) intercepts a
tool call mid-generation, executes the Python function, appends the result
to the conversation, and lets the model continue. So every tool needs a
deterministic return value.

Determinism matters twice over:
  1. the reward must be reproducible across rollouts of the same prompt;
  2. the model must be able to LEARN the mapping -- a random backend would
     make lookups pure noise and there'd be nothing to fit.

We derive the fake backend from the order/customer id itself, so the same
id always yields the same record without storing a database.

Dependency-free (stdlib only), like agent_task/sequential_rewards.
"""

import hashlib

# --------------------------------------------------------------------------
# Deterministic fake backend
# --------------------------------------------------------------------------

_ORDER_STATUSES = ("processing", "shipped", "delivered", "pending_payment")
_TIERS = ("standard", "premium")


def _seed(value: str) -> int:
    """Stable integer from a string (hash() is salted per-process; md5 isn't)."""
    return int(hashlib.md5(str(value).encode(), usedforsecurity=False).hexdigest()[:8], 16)


def _order_record(order_id: str) -> dict:
    """Synthesize a consistent order record from its id."""
    s = _seed(order_id)
    return {
        "order_id": str(order_id),
        "status": _ORDER_STATUSES[s % len(_ORDER_STATUSES)],
        "total": f"${20 + (s % 180)}.99",
        "items": 1 + (s % 3),
    }


def _customer_record(customer_id: str) -> dict:
    """Synthesize a consistent customer record from its id."""
    s = _seed(customer_id)
    return {
        "customer_id": str(customer_id),
        "tier": _TIERS[s % len(_TIERS)],
        "orders_placed": 1 + (s % 12),
        "email_verified": bool(s % 2),
    }


_POLICY_SNIPPETS = {
    "refund": "Refunds are issued to the original payment method within 5-7 business days.",
    "cancellation": "Orders may be cancelled free of charge before they ship.",
    "cancellation_fee": "Subscription cancellations incur no fee after the first billing cycle.",
    "delivery": "Standard delivery is 3-5 business days; express is next business day.",
    "payment": "We accept Visa, Mastercard, Amex, and PayPal.",
    "shipping": "Shipping addresses can be changed until the order ships.",
}


# --------------------------------------------------------------------------
# Read tools -- gather information, change nothing
# --------------------------------------------------------------------------

def classify(category: str) -> str:
    """Tag the ticket with its category for routing and audit. Call this FIRST.

    Args:
        category: One of ACCOUNT, CANCELLATION_FEE, CONTACT, DELIVERY, FEEDBACK,
            INVOICE, NEWSLETTER, ORDER, PAYMENT, REFUND, SHIPPING_ADDRESS.

    Returns:
        Confirmation that the ticket was tagged.
    """
    return f"Ticket tagged as {str(category).upper()}."


def lookup_order(order_id: str) -> str:
    """Fetch the status and details of an order.

    Args:
        order_id: The order number from the ticket.

    Returns:
        Order status, total, and item count.
    """
    rec = _order_record(order_id)
    return (f"Order {rec['order_id']}: status={rec['status']}, "
            f"total={rec['total']}, items={rec['items']}")


def lookup_customer(customer_id: str) -> str:
    """Fetch a customer's profile.

    Args:
        customer_id: The customer id from the ticket (e.g. 'C-3').

    Returns:
        Customer tier, order count, and email verification state.
    """
    rec = _customer_record(customer_id)
    return (f"Customer {rec['customer_id']}: tier={rec['tier']}, "
            f"orders_placed={rec['orders_placed']}, "
            f"email_verified={rec['email_verified']}")


def check_policy(topic: str) -> str:
    """Fetch the company policy snippet for a topic.

    Args:
        topic: One of refund, cancellation, cancellation_fee, delivery,
            payment, shipping.

    Returns:
        The policy text, or a note that no policy matched.
    """
    key = str(topic).lower().strip().replace(" ", "_")
    return _POLICY_SNIPPETS.get(key, f"No policy found for '{topic}'.")


# --------------------------------------------------------------------------
# Terminal tools -- resolve the ticket. Exactly one per conversation.
# --------------------------------------------------------------------------

def process_refund(order_id: str) -> str:
    """Issue a refund for an order. TERMINAL -- resolves the ticket.

    Args:
        order_id: The order to refund.

    Returns:
        Refund confirmation.
    """
    rec = _order_record(order_id)
    return f"REFUND ISSUED for order {rec['order_id']} ({rec['total']})."


def cancel_order(order_id: str) -> str:
    """Cancel an order. TERMINAL -- resolves the ticket.

    Args:
        order_id: The order to cancel.

    Returns:
        Cancellation confirmation.
    """
    return f"ORDER {order_id} CANCELLED."


def update_order(order_id: str, change: str) -> str:
    """Modify an order. TERMINAL -- resolves the ticket.

    Args:
        order_id: The order to modify.
        change: Description of the change to apply.

    Returns:
        Update confirmation.
    """
    return f"ORDER {order_id} UPDATED: {change}."


def update_account(change: str) -> str:
    """Modify account settings. TERMINAL -- resolves the ticket.

    Args:
        change: Description of the account change.

    Returns:
        Update confirmation.
    """
    return f"ACCOUNT UPDATED: {change}."


def escalate(team: str) -> str:
    """Hand the ticket to a human team. TERMINAL -- resolves the ticket.

    Args:
        team: The team to escalate to.

    Returns:
        Escalation confirmation.
    """
    return f"ESCALATED to {team}."


def send_info(topic: str) -> str:
    """Reply to the customer with information. TERMINAL -- resolves the ticket.

    Args:
        topic: What the reply covers.

    Returns:
        Send confirmation.
    """
    return f"INFO SENT to customer regarding: {topic}."


READ_FUNCS = [classify, lookup_order, lookup_customer, check_policy]
TERMINAL_FUNCS = [process_refund, cancel_order, update_order,
                  update_account, escalate, send_info]

# Passed to GRPOTrainer(tools=TOOL_FUNCTIONS)
TOOL_FUNCTIONS = READ_FUNCS + TERMINAL_FUNCS

TERMINAL_NAMES = {f.__name__ for f in TERMINAL_FUNCS}



# --------------------------------------------------------------------------
# The agent's prompt
# --------------------------------------------------------------------------
# The system prompt describes the WORKFLOW and deliberately says nothing
# about output format. With tools= wired in, TRL injects the tool schemas
# via the chat template and expects NATIVE tool calls -- asking the model
# to emit calls as plain text would produce zero tool_calls, leaving
# extract_calls() nothing to score.

SEQUENTIAL_SYSTEM_PROMPT = """You are SupportDesk, a customer-support triage agent.

For each ticket, work through this sequence using the tools available to you:

1. Call `classify` with the ticket's category. ALWAYS do this first.
2. Make ONLY the lookups you actually need to resolve the ticket.
   Every call costs money and latency, so do not fetch data you will not use.
3. Finish with exactly ONE terminal action that resolves the ticket
   (process_refund, cancel_order, update_order, update_account, escalate,
   or send_info). Stop after it.

Copy the ticket's order id into order_id arguments when a tool needs one.

Categories: ACCOUNT, CANCELLATION_FEE, CONTACT, DELIVERY, FEEDBACK, INVOICE,
NEWSLETTER, ORDER, PAYMENT, REFUND, SHIPPING_ADDRESS."""

def build_prompt(ticket_text: str, customer_id: str, order_id: str) -> list:
    """Build the conversational prompt (TRL chat format) for one ticket."""
    user = f"Ticket (Customer {customer_id}, Order {order_id}):\n{ticket_text}".rstrip()
    return [
        {"role": "system", "content": SEQUENTIAL_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
