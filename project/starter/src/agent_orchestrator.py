"""
agent_orchestrator.py
=====================
Enterprise Multi-Agent Customer Support System
Built with Strands Agents SDK + Amazon Bedrock AgentCore

Architecture implemented:

  Customer Request
        │
  OrchestratorAgent  (Claude Haiku 4.5 - fast routing, manages WorkflowState)
        │
   ┌────┼────────────────────┬────────────────────────┐
   │    │                    │                        │
InventoryAgent   PolicyAgent   RefundAgent  CommunicationAgent
(DynamoDB)    (Multi-Agent RAG)  (DynamoDB)   (composes response)
                    │
         ┌──────────┼──────────┐
    ReturnsPolicyRetriever  ShippingPolicyRetriever  WarrantyPolicyRetriever
        (KB: returns)           (KB: shipping)           (KB: warranty)
         └──────────── all run in PARALLEL ────────────┘

Shared state flows through DynamoDB WorkflowStateTable.
OrchestratorAgent creates state at start, each routing tool reads and
updates it after the worker responds.

Commands:
  python src/agent_orchestrator.py test            # 3 scenarios, local run, traced to X-Ray
  python src/agent_orchestrator.py chat            # interactive terminal chat
  python src/agent_orchestrator.py deploy          # Tasks 3-6 deployment pipeline (uses the AgentCore CLI)
  python src/agent_orchestrator.py invoke "<msg>"  # call the deployed AgentCore Runtime
  python src/agent_orchestrator.py serve           # HTTP server (what AgentCore Runtime runs)

Deployment uses the AgentCore CLI (`agentcore`, npm package @aws/agentcore,
https://github.com/aws/agentcore-cli) through the pre-written helper
src/agentcore_cli.py - see the README for the prerequisites (Node.js 20+, uv).
"""

import boto3
import json
import time
import os
import sys
import uuid
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

# Ensure the parent directory is on sys.path so config.py and
# bedrock_kb_retrieval.py are importable regardless of where this
# script is invoked from (e.g. python src/agent_orchestrator.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Strands Agents SDK - see: https://github.com/strands-agents/sdk-python
from strands import Agent
from strands.models import BedrockModel
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

import config
from bedrock_kb_retrieval import retrieve_from_knowledge_base, format_kb_results

# Configure logging for debugging
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────
# OUTPUT UTILITIES
# ─────────────────────────────────────────────────────
# Terminal trace UI, ANSI colour constants, and agent metadata
# are defined in agent_utils.py - keeping this file focused on
# agent architecture.
from agent_utils import (
    _C, _trace_print, _trace_writer, _real_stdout, _TraceWriter,
    _strip_xml_tags, AgentTrace, _AGENT_META,
)

# ─────────────────────────────────────────────────────
# OBSERVABILITY
# ─────────────────────────────────────────────────────
# `tool` is the Strands @tool decorator wrapped so that every tool call is
# recorded as an X-Ray subsegment (the orchestrator's route_to_* tools become
# the worker-agent nodes on the X-Ray Service Map) and logged at INFO level.
# Use it exactly like `strands.tool`:  @tool  above each tool function.
from agent_observability import (
    tool, tracer, setup_logging, flush_logs, print_trace_hint,
    apply_observability_config, wait_for_runtime_ready,
)


# ─────────────────────────────────────────────────────
# AWS CLIENTS
# ─────────────────────────────────────────────────────
bedrock_agent_client = boto3.client('bedrock-agent', region_name=config.AWS_REGION)
bedrock_runtime      = boto3.client('bedrock-runtime', region_name=config.AWS_REGION)
agentcore_client     = boto3.client('bedrock-agentcore', region_name=config.AWS_REGION)
agentcore_control    = boto3.client('bedrock-agentcore-control', region_name=config.AWS_REGION)
dynamodb             = boto3.resource('dynamodb', region_name=config.AWS_REGION)
logs_client          = boto3.client('logs', region_name=config.AWS_REGION)


# ═══════════════════════════════════════════════════════
#  WORKFLOW STATE - SHARED DynamoDB STATE OBJECT
#
#  WorkflowState stores the accumulated context for one customer session:
#    - What the InventoryAgent found (order status, eligibility, customer tier)
#    - What the PolicyAgent found (relevant policy text)
#    - What the RefundAgent decided (approval/denial, reference number)
#    - The CommunicationAgent's final draft
#
#  The `version` field enables optimistic locking: every write is a
#  conditional DynamoDB update that fails if someone else updated first.
#  If the condition fails, the update is retried after a fresh read.
# ═══════════════════════════════════════════════════════

def _create_workflow_state(session_id: str, customer_id: str) -> dict:
    """
    Create a blank WorkflowState record at the start of a new customer session.

    Columns written on creation:
      session_id   - partition key
      customer_id  - who this session belongs to
      created_at   - ISO-8601 UTC timestamp (human-readable)
      version      - optimistic-locking counter (starts at 0)
      ttl          - Unix epoch for DynamoDB auto-expiry after 24 h

    The four agent columns (inventory_agent, policy_agent,
    refund_agent, communication_agent) are absent until each agent
    runs and writes its result - this keeps the initial row clean.
    """
    state = {
        'session_id':  session_id,
        'customer_id': customer_id,
        'created_at':  time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'version':     0,
        'ttl':         int(time.time()) + (24 * 3600),
    }
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    table.put_item(
        Item=state,
        ConditionExpression='attribute_not_exists(session_id)'
    )
    return state


def _read_workflow_state(session_id: str) -> Optional[dict]:
    """
    Read the current WorkflowState for a session.
    """
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    response = table.get_item(Key={'session_id': session_id})
    return response.get('Item')


# Trace singleton - created after _read_workflow_state so AgentTrace.summary()
# can read DynamoDB WorkflowState. The read_state_fn avoids a circular import.
trace = AgentTrace(read_state_fn=_read_workflow_state)


def _update_workflow_state(session_id: str, updates: dict,
                           expected_version: int, max_retries: int = 3) -> dict:
    """
    Update WorkflowState with optimistic locking.
    """
    from boto3.dynamodb.conditions import Attr

    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)

    for attempt in range(max_retries):
        try:
            update_expr_parts = [f"{k} = :{k}" for k in updates]
            update_expr_parts.append("version = :new_version")
            update_expr = "SET " + ", ".join(update_expr_parts)

            expr_values = {f":{k}": v for k, v in updates.items()}
            expr_values[':new_version']      = expected_version + 1
            expr_values[':expected_version'] = expected_version

            table.update_item(
                Key={'session_id': session_id},
                UpdateExpression=update_expr,
                ConditionExpression='version = :expected_version',
                ExpressionAttributeValues=expr_values
            )
            return _read_workflow_state(session_id)

        except dynamodb.meta.client.exceptions.ConditionalCheckFailedException:
            if attempt == max_retries - 1:
                raise RuntimeError(
                    f"WorkflowState update failed after {max_retries} retries "
                    f"(session: {session_id}). Too many concurrent writes."
                )
            logger.warning(
                f"WorkflowState version conflict on attempt {attempt+1}, retrying..."
            )
            current = _read_workflow_state(session_id)
            if current:
                expected_version = int(current['version'])
            time.sleep(0.1 * (attempt + 1))

    raise RuntimeError("WorkflowState update: unexpected exit from retry loop")


# ═══════════════════════════════════════════════════════
#  TASK 2 - MULTI-AGENT ORCHESTRATION
# ═══════════════════════════════════════════════════════


# ───────────────────────────────────────────────────────
#  2.A - INVENTORY AGENT
# ───────────────────────────────────────────────────────

def build_inventory_agent() -> Agent:
    """
    Build the Inventory Agent.

    Gathers order and customer facts from DynamoDB. Does NOT make decisions -
    only retrieves data for the OrchestratorAgent to share with downstream agents.
    """

    # Claude Sonnet from config.py - data lookups must be accurate, not
    # creative, so temperature is kept low (0.1).
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        temperature=0.1,
        region_name=config.AWS_REGION,
    )

    # The system prompt is the agent's job description. This agent is a
    # DATA GATHERER: it reports facts and never makes decisions.
    system_prompt = """You are the InventoryAgent for NovaMart customer support.

You are a data gatherer. You look up order and customer facts in the company
database and report them exactly as you find them.

Your tools:
    - check_order_status(customer_id, order_id): look up one order.
    - get_customer_tier(customer_id): look up a customer and their tier.
    - list_customer_orders(customer_id): list every order for a customer.

Rules:
    1. Retrieve facts only. Never decide whether a return or refund is
       approved - the RefundAgent makes that decision.
    2. Looking up one order requires BOTH the customer_id and the order_id.
    3. If a record is not found, say so plainly. Never invent an order, a
       status, a date, an amount, or a tier.
    4. Report the facts the requesting agent needs: order status, product,
       order date, price, and the customer's tier.
    """

    from decimal import Decimal

    # DynamoDB returns numbers as Decimal, which is not JSON-serializable.
    # Whole numbers become int, fractional numbers become float, anything
    # else falls back to a string.
    def _json_safe(value):
        """json.dumps `default` hook: convert DynamoDB types to JSON types."""
        if isinstance(value, Decimal):
            return int(value) if value == value.to_integral_value() else float(value)
        return str(value)

    def _clean(item: dict) -> dict:
        """Convert a DynamoDB item so every value is JSON-safe."""
        return json.loads(json.dumps(item, default=_json_safe))

    # Tool: check_order_status - one order, by its composite key.
    # NOTE: the Orders table has a COMPOSITE key (customer_id = partition key,
    # order_id = sort key), so a get_item needs BOTH values. That is why this
    # tool takes customer_id as well as order_id.
    @tool
    def check_order_status(customer_id: str, order_id: str) -> dict:
        """
        Look up one order in DynamoDB and report its status, product, dates
        and amount. Reports facts only - it does NOT decide return eligibility.

        Args:
            customer_id: The customer's unique identifier (e.g. CUST-001)
            order_id: The order identifier (e.g. ORD-27176)

        Returns:
            Order record (order_id, status, product_name, order_date, price, ...)
            or a not-found message
        """
        table = dynamodb.Table(config.ORDERS_TABLE)
        # Composite key: BOTH the partition key (customer_id) and the sort
        # key (order_id) are required for get_item.
        response = table.get_item(
            Key={'customer_id': customer_id, 'order_id': order_id}
        )
        order = response.get('Item')
        if not order:
            return {'found': False,
                    'message': f'No order {order_id} found for {customer_id}'}
        return {'found': True, 'order': _clean(order)}

    # Tool: get_customer_tier - the tier that drives the return window.
    @tool
    def get_customer_tier(customer_id: str) -> dict:
        """
        Retrieve a customer's tier (Standard or Premium) from DynamoDB.
        Standard customers have a 30-day return window; Premium customers have 60 days.

        Args:
            customer_id: The customer's unique identifier

        Returns:
            Customer profile including tier and account details
        """
        table = dynamodb.Table(config.CUSTOMERS_TABLE)
        response = table.get_item(Key={'customer_id': customer_id})
        customer = response.get('Item')
        if not customer:
            return {'found': False,
                    'message': f'No customer {customer_id} found'}
        return {'found': True,
                'customer_id': customer_id,
                'tier': customer.get('tier', 'Standard'),
                'customer': _clean(customer)}

    # Tool: list_customer_orders - every order for one customer.
    @tool
    def list_customer_orders(customer_id: str) -> dict:
        """
        Retrieve all orders for a customer from DynamoDB.

        Args:
            customer_id: The customer's unique identifier

        Returns:
            List of all orders with order_id, status, order_date, and amount
        """
        customers = dynamodb.Table(config.CUSTOMERS_TABLE)
        if not customers.get_item(Key={'customer_id': customer_id}).get('Item'):
            return {'found': False,
                    'message': f'No customer {customer_id} found'}
        table = dynamodb.Table(config.ORDERS_TABLE)
        # query() reads every row sharing this partition key (customer_id).
        # DynamoDB returns at most 1 MB per call, so follow LastEvaluatedKey
        # until every page has been read.
        items = []
        kwargs = {'KeyConditionExpression': Key('customer_id').eq(customer_id)}
        while True:
            response = table.query(**kwargs)
            items += response.get('Items', [])
            if 'LastEvaluatedKey' not in response:
                break
            kwargs['ExclusiveStartKey'] = response['LastEvaluatedKey']
        orders = [_clean(item) for item in items]
        return {'found': True,
                'customer_id': customer_id,
                'count': len(orders),
                'orders': orders}

    # Every build function returns exactly ONE Agent, with the three tools
    # registered here (the test suite counts them).
    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[check_order_status, get_customer_tier, list_customer_orders],
        name="InventoryAgent",
    )


# ───────────────────────────────────────────────────────
#  2.B - REFUND AGENT
# ───────────────────────────────────────────────────────

def build_refund_agent() -> Agent:
    """
    Build the Refund Agent.

    Makes return/refund eligibility decisions based on order facts from
    WorkflowState and applies the correct policy window per customer tier.
    """

    # Same worker model as the other workers; temperature 0.1 keeps the
    # eligibility decision consistent.
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        temperature=0.1,
        region_name=config.AWS_REGION,
    )

    # Date arithmetic for the return-window calculation - only this agent
    # needs it, so the import lives here.
    from datetime import datetime, timezone

    system_prompt = """You are the RefundAgent for NovaMart customer support.

You decide whether a return or refund is allowed, using the facts the
InventoryAgent already gathered into the shared WorkflowState.

Your decision process, in order:
    1. ALWAYS call get_inventory_context first. Never decide without it.
    2. From the inventory findings, note the order's status and the
       customer's tier.
    3. Apply the correct return window for the tier:
           Standard customers -> 30 days
           Premium customers  -> 60 days
    4. Call initiate_refund to process the decision. It independently
       verifies the order in DynamoDB and updates the order record when a
       return is approved.
    5. Report the decision: approved or denied, the reason, and the return
       reference number when one is issued.

Rules:
    - If the inventory context is missing or shows no such order, do not
      approve anything - explain what is missing instead.
    - Never invent dates, tiers, or order details.
    - Never promise that money has already been refunded; say the return
      has been initiated.
    """

    # Tool: get_inventory_context - the InventoryAgent's findings.
    @tool
    def get_inventory_context(session_id: str) -> dict:
        """
        Read the WorkflowState to access facts gathered by the InventoryAgent.

        Args:
            session_id: The current session identifier

        Returns:
            The inventory_agent field from WorkflowState, or empty dict if not yet set
        """
        state = _read_workflow_state(session_id)
        if not state:
            return {}
        # The InventoryAgent's findings live in the 'inventory_agent' column;
        # it is absent until that agent has run for this session.
        return state.get('inventory_agent', {})

    # Tool: initiate_refund - apply the window, update the order record.
    @tool
    def initiate_refund(customer_id: str, order_id: str, reason: str) -> dict:
        """
        Initiate a return by updating the order record in DynamoDB.

        Args:
            customer_id: The customer's unique identifier
            order_id: The order to return
            reason: Customer-provided reason for the return

        Returns:
            Confirmation dict with return_reference number and instructions
        """
        # Policy windows per membership tier.
        RETURN_WINDOWS = {'Standard': 30, 'Premium': 60}

        if not reason or not reason.strip():
            return {'approved': False,
                    'message': 'A return reason is required.'}

        # The decision is made from the database records, not from memory.
        order = dynamodb.Table(config.ORDERS_TABLE).get_item(
            Key={'customer_id': customer_id, 'order_id': order_id}
        ).get('Item')
        if not order:
            return {'approved': False,
                    'message': f'No order {order_id} found for {customer_id}.'}

        # Idempotency: if this return was already approved, do not approve it
        # again or issue a second reference number.
        if order.get('status') == 'RETURN_APPROVED' and order.get('return_reference'):
            return {'approved': True, 'already_processed': True,
                    'return_reference': order['return_reference'],
                    'message': 'This return was already approved earlier.'}

        customer = dynamodb.Table(config.CUSTOMERS_TABLE).get_item(
            Key={'customer_id': customer_id}
        ).get('Item')
        if not customer:
            return {'approved': False, 'message': 'Customer record not found.'}

        # Normalise the tier so "premium" / " PREMIUM " still match.
        tier = str(customer.get('tier', 'Standard')).strip().title()
        window = RETURN_WINDOWS.get(tier)
        if window is None:
            return {'approved': False,
                    'message': f'Unknown membership tier: {tier}'}

        # Seeded orders store 'order_date' as "YYYY-MM-DD" (this exercise has
        # no separate delivery date), so the window is measured from it.
        order_date_str = order.get('order_date')
        if not order_date_str:
            return {'approved': False, 'tier': tier, 'window_days': window,
                    'message': 'Order has no order_date on record.'}

        # Only the first 10 characters (YYYY-MM-DD) are used, so full
        # timestamps like 2025-01-05T10:00:00Z are handled too.
        try:
            order_date = datetime.fromisoformat(str(order_date_str)[:10]).replace(
                tzinfo=timezone.utc)
        except ValueError:
            return {'approved': False, 'tier': tier, 'window_days': window,
                    'message': f'Unreadable order_date: {order_date_str}'}

        days_since_order = (datetime.now(timezone.utc) - order_date).days
        approved = days_since_order <= window

        result = {
            'approved': approved,
            'tier': tier,
            'window_days': window,
            'days_since_order': days_since_order,
            'reason_for_decision': (
                f'{days_since_order} days since order is within the '
                f'{window}-day {tier} return window'
                if approved else
                f'{days_since_order} days since order exceeds the '
                f'{window}-day {tier} return window'
            ),
        }

        if approved:
            # Update the order record: status -> RETURN_APPROVED, plus a
            # timestamp and a return reference the customer can quote.
            return_reference = f"RET-{uuid.uuid4().hex[:8].upper()}"
            dynamodb.Table(config.ORDERS_TABLE).update_item(
                Key={'customer_id': customer_id, 'order_id': order_id},
                UpdateExpression='SET #s = :s, refund_initiated_at = :t, '
                                 'return_reference = :r',
                # 'status' is a DynamoDB reserved word -> placeholder #s.
                ExpressionAttributeNames={'#s': 'status'},
                ExpressionAttributeValues={
                    ':s': 'RETURN_APPROVED',
                    ':t': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    ':r': return_reference,
                },
            )
            result['return_reference'] = return_reference
            result['instructions'] = (
                'Package the item and quote the return reference when sending '
                'it back. The refund is processed once the item is received.')

        return result

    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[get_inventory_context, initiate_refund],
        name="RefundAgent",
    )


# ───────────────────────────────────────────────────────
#  2.C - POLICY AGENT - MULTI-AGENT RAG
# ───────────────────────────────────────────────────────

def build_policy_agent() -> Agent:
    """
    Build the Policy Agent - a multi-agent RAG system.

    Internally creates three specialized retriever sub-agents that run in
    PARALLEL, each querying its own Knowledge Base. The coordinator synthesizes
    the combined results into a complete, grounded policy answer.
    """

    # 1. RETURNS POLICY RETRIEVER (sub-agent + its one KB tool)
    @tool
    def retrieve_returns_policy(query: str) -> str:
        """Retrieve relevant passages from the Returns Policy knowledge base."""
        if not config.RETURNS_KB_ID:
            return "Returns Knowledge Base is not configured yet."
        results = retrieve_from_knowledge_base(
            kb_id=config.RETURNS_KB_ID, query=query, top_k=3)
        if any(r.get('source') == 'error' for r in results):
            return f"Returns policy retrieval failed: {results}"
        return format_kb_results(results)

    # The retriever sub-agent is a full Strands Agent with exactly ONE tool.
    # Temperature 0.0: retrieval must be fully deterministic.
    returns_retriever = Agent(
        name='ReturnsPolicyRetrieverAgent',
        model=BedrockModel(
            model_id=config.WORKER_MODEL_ID,
            temperature=0.0,
            region_name=config.AWS_REGION,
        ),
        system_prompt=(
            "You are the ReturnsPolicyRetrieverAgent for NovaMart. You "
            "retrieve return and refund policy passages. Call your search "
            "tool once, then report the retrieved passages verbatim, "
            "including their source documents. Never answer from memory and "
            "never invent or modify company policy."
        ),
        tools=[retrieve_returns_policy],
    )

    # 2. SHIPPING POLICY RETRIEVER (sub-agent + its one KB tool)
    @tool
    def retrieve_shipping_policy(query: str) -> str:
        """Retrieve relevant passages from the Shipping Policy knowledge base."""
        if not config.SHIPPING_KB_ID:
            return "Shipping Knowledge Base is not configured yet."
        results = retrieve_from_knowledge_base(
            kb_id=config.SHIPPING_KB_ID, query=query, top_k=3)
        if any(r.get('source') == 'error' for r in results):
            return f"Shipping policy retrieval failed: {results}"
        return format_kb_results(results)

    # Same pattern as the returns retriever, bound to the Shipping KB.
    shipping_retriever = Agent(
        name='ShippingPolicyRetrieverAgent',
        model=BedrockModel(
            model_id=config.WORKER_MODEL_ID,
            temperature=0.0,
            region_name=config.AWS_REGION,
        ),
        system_prompt=(
            "You are the ShippingPolicyRetrieverAgent for NovaMart. You "
            "retrieve shipping policy passages. Call your search tool once, "
            "then report the retrieved passages verbatim, including their "
            "source documents. Never answer from memory and never invent or "
            "modify company policy."
        ),
        tools=[retrieve_shipping_policy],
    )

    # 3. WARRANTY POLICY RETRIEVER (sub-agent + its one KB tool)
    @tool
    def retrieve_warranty_policy(query: str) -> str:
        """Retrieve relevant passages from the Warranty Policy knowledge base."""
        if not config.WARRANTY_KB_ID:
            return "Warranty Knowledge Base is not configured yet."
        results = retrieve_from_knowledge_base(
            kb_id=config.WARRANTY_KB_ID, query=query, top_k=3)
        if any(r.get('source') == 'error' for r in results):
            return f"Warranty policy retrieval failed: {results}"
        return format_kb_results(results)

    # Same pattern as the other two retrievers, bound to the Warranty KB.
    warranty_retriever = Agent(
        name='WarrantyPolicyRetrieverAgent',
        model=BedrockModel(
            model_id=config.WORKER_MODEL_ID,
            temperature=0.0,
            region_name=config.AWS_REGION,
        ),
        system_prompt=(
            "You are the WarrantyPolicyRetrieverAgent for NovaMart. You "
            "retrieve warranty policy passages. Call your search tool once, "
            "then report the retrieved passages verbatim, including their "
            "source documents. Never answer from memory and never invent or "
            "modify company policy."
        ),
        tools=[retrieve_warranty_policy],
    )

    # Tool: search_all_policies - parallel multi-agent RAG retrieval.
    @tool
    def search_all_policies(query: str) -> str:
        """
        Query all three policy knowledge bases IN PARALLEL and return combined results.

        Runs ReturnsPolicyRetrieverAgent, ShippingPolicyRetrieverAgent, and
        WarrantyPolicyRetrieverAgent simultaneously, then combines their findings.

        Args:
            query: The customer's policy question

        Returns:
            Combined policy passages from all three knowledge bases
        """
        # Domain -> retriever sub-agent. All three are queried at once.
        retrievers = {
            'Returns':  returns_retriever,
            'Shipping': shipping_retriever,
            'Warranty': warranty_retriever,
        }

        # ── Trace: show parallel KB dispatch to learners ──────────────────
        trace.kb_start({
            'Returns':  config.RETURNS_KB_ID,
            'Shipping': config.SHIPPING_KB_ID,
            'Warranty': config.WARRANTY_KB_ID,
        })

        # Define a helper to run one retriever sub-agent
        def _run_retriever(domain: str, agent, query: str) -> tuple:
            """
            Run one retriever sub-agent and return (domain, result_text).

            stdout is suppressed globally for all threads by the
            _TraceWriter._suppress_parallel flag set in kb_start().
            This covers both the direct worker thread and any internal
            streaming child threads that Strands SDK spawns internally -
            which do NOT inherit thread-local variables and therefore cannot
            be suppressed with a thread-local capture approach.
            Results are returned as values and printed cleanly and
            sequentially by trace.kb_result() after all futures join.
            """
            try:
                # Retrievers are stateless: clear any history from an
                # earlier request so each retrieval starts fresh.
                agent.messages.clear()
                return domain, str(agent(query))
            except Exception as exc:
                # One failing KB must never lose the other two results.
                logger.warning("Policy retrieval failed for %s: %s",
                               domain, exc)
                return domain, f"Retrieval failed for {domain}: {exc}"

        # Use ThreadPoolExecutor to run all three retrievers in parallel
        # Collect results into a dict: {'Returns': '...', 'Shipping': '...', ...}
        # submit() starts all three retrievers at once, one per worker
        # thread; as_completed() yields each future the moment it finishes,
        # regardless of submission order.
        results = {}
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(_run_retriever, domain, agent, query): domain
                for domain, agent in retrievers.items()
            }
            for future in as_completed(futures):
                domain = futures[future]
                try:
                    _, text = future.result()
                    results[domain] = text
                except Exception as exc:      # extra safety net
                    results[domain] = f"Retrieval failed for {domain}: {exc}"

        # ── Trace: all KBs responded - print each result sequentially ─────
        trace.kb_done(len(retrievers))
        for domain in ['Returns', 'Shipping', 'Warranty']:
            trace.kb_result(domain, results.get(domain, '[No results]'))

        # Combine results from all three domains and return
        combined = []
        for domain in ['Returns', 'Shipping', 'Warranty']:
            combined.append(f"=== {domain.upper()} POLICY ===")
            combined.append(results.get(domain, 'No results available.'))
        return "\n\n".join(combined)

    # Coordinator model: same worker model, temperature 0.2 - grounded
    # synthesis with minimal creativity.
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        temperature=0.2,
        region_name=config.AWS_REGION,
    )

    system_prompt = """You are the PolicyAgent for NovaMart customer support.

You answer questions about company policy - return windows, shipping rates,
warranty terms - and you answer ONLY from retrieved policy documents.

Your process:
    1. ALWAYS call search_all_policies first. Every time, before answering.
    2. Read the passages it returns from all three policy domains.
    3. Synthesize one grounded answer and say which policy each fact came
       from. Quote the source document when one is available.

You know policy TEXT only. You do not know anything about a specific
customer's account, tier or orders - if asked about those, say the inventory
specialist handles customer data. Never state a policy fact that is not in
the retrieved passages, and never invent prices, exceptions or benefits.
    """

    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[search_all_policies],
        name="PolicyAgent",
    )


# ───────────────────────────────────────────────────────
#  2.D - COMMUNICATION AGENT
# ───────────────────────────────────────────────────────

def build_communication_agent() -> Agent:
    """
    Build the Communication Agent.

    Drafts the final customer-facing message by reading the full WorkflowState
    and composing a coherent, empathetic response.
    """

    # Temperature 0.3: the ONLY agent allowed a little creativity - a warm,
    # natural human tone is exactly what we want in the final reply.
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        temperature=0.3,
        region_name=config.AWS_REGION,
    )

    system_prompt = """You are the CommunicationAgent for NovaMart customer
support. You write the final message the customer actually reads. Everything
you need has already been gathered by the other agents.

Your process:
    1. Call get_full_workflow_context first, always.
    2. Include every fact from it that matters to the customer: the order
       and its status, the refund decision and the reason for it, the
       return reference number when one was issued, and any policy that
       explains the outcome.
    3. Write warmly and professionally. Lead with the answer, then the
       reasoning. Acknowledge disappointment when the answer is no, and
       always say what the customer can do next.
    4. If the request is a math or calculation question, answer it directly
       from the question itself: do the arithmetic carefully, and round
       currency to two decimals only at the very end.

Never invent an order, a status, an amount, a reference or a policy. If the
context is missing something, say so rather than filling the gap.
    """

    # Tool: get_full_workflow_context - everything the other agents wrote.
    @tool
    def get_full_workflow_context(session_id: str) -> dict:
        """
        Read the complete WorkflowState to access all findings from previous agents.

        Args:
            session_id: The current session identifier

        Returns:
            Full WorkflowState dict (inventory_agent, policy_agent, refund_agent)
        """
        state = _read_workflow_state(session_id)
        if not state:
            return {}
        # Convert DynamoDB Decimal values so the record is safe to show
        # to the model.
        return json.loads(json.dumps(state, default=str))

    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[get_full_workflow_context],
        name="CommunicationAgent",
    )


# ───────────────────────────────────────────────────────
#  2.E - ORCHESTRATOR AGENT
# ───────────────────────────────────────────────────────

def build_orchestrator_agent(
    inventory_agent:      Agent,
    refund_agent:         Agent,
    policy_agent:         Agent,
    communication_agent:  Agent,
) -> Agent:
    """
    Build the Orchestrator Agent that routes requests and manages WorkflowState.
    """

    # Claude Haiku from config.py: fast and cost-efficient, ideal for
    # routing. Temperature 0.0 - routing decisions must be 100% predictable.
    model = BedrockModel(
        model_id=config.ORCHESTRATOR_MODEL_ID,
        temperature=0.0,
        region_name=config.AWS_REGION,
    )

    system_prompt = """You are the OrchestratorAgent for NovaMart customer
support. You coordinate four specialist agents. You do not answer customer
questions yourself and you never write the customer's reply - composing that
reply is ALWAYS the CommunicationAgent's job.

Every request you receive starts with [Session ID: ...] and
[Customer ID: ...]. Pass these identifiers into your tools unchanged.

ROUTING RULES - follow them in order, every time:

RULE 1 - EVERY REQUEST: call initialize_session first, before anything else.

RULE 2 - ORDER STATUS, RETURN or REFUND requests: route to the inventory
agent FIRST (to verify the order and gather facts), then to the refund
agent. The refund agent reads the inventory findings, so this order matters.

RULE 3 - POLICY MEANING questions (return windows, shipping rates, warranty
terms): route to the policy agent.

RULE 4 - ACCOUNT questions ("what is my tier?", "am I premium?", "what
orders do I have?"): route to the INVENTORY agent. NEVER the policy agent -
it only knows policy text, not customer data.

RULE 5 - MATH or CALCULATION questions (for example "How much would 5 items
at $29.99 be with a 10% discount?"): route DIRECTLY to the communication
agent after initialize_session. Skip the inventory, policy and refund agents
entirely - no lookups are needed. Pass the original question unchanged; the
CommunicationAgent performs the arithmetic accurately and rounds currency to
two decimals only after the full calculation.

RULE 6 - EVERY REQUEST, ALWAYS as your LAST step: route to the communication
agent so it composes the final customer-facing response. This is your final
tool call on every single request, with no exceptions.

Then return the CommunicationAgent's response to the customer unchanged.
    """

    # Each routing tool follows the same pattern:
    #   1. read the current WorkflowState  (_read_workflow_state)
    #   2. invoke the worker agent
    #   3. write its result back with optimistic locking
    #      (_update_workflow_state(session_id, {'<column>': text}, expected_version))
    # The terminal trace UI can show each step: call trace.step_start('inventory_agent')
    # before the worker runs and trace.step_done('inventory_agent', old_version) after.

    def _require_state(session_id: str) -> dict:
        """Read WorkflowState; raise a clear error if initialize_session was skipped."""
        state = _read_workflow_state(session_id)
        if not state:
            raise ValueError(
                f"WorkflowState missing for session {session_id}. "
                f"Call initialize_session first.")
        return state

    def _run_and_store(session_id: str, column: str,
                       worker: Agent, task: str) -> str:
        """Run one worker agent, then write its result to WorkflowState.

        The version passed to _update_workflow_state is the one just read,
        so a concurrent write is rejected instead of silently overwriting
        another agent's result (optimistic locking).
        """
        state = _require_state(session_id)
        expected_version = int(state['version'])
        # Workers are stateless: everything they need comes from the task
        # text and WorkflowState. Clearing their history stops one customer's
        # conversation leaking into the next and keeps each call fast/cheap.
        worker.messages.clear()
        trace.step_start(column)                      # terminal UI: step starts
        result_text = str(worker(task))               # invoke the worker agent
        _update_workflow_state(session_id, {column: result_text},
                               expected_version)
        trace.step_done(column, expected_version)     # terminal UI: step done
        return result_text

    # Routing tool: send order/account requests to the InventoryAgent.
    @tool
    def route_to_inventory_agent(session_id: str, customer_id: str, request: str) -> str:
        """
        Route an order-related request to the Inventory Agent to gather order facts.
        Call this FIRST for any request involving order status, history, or returns.

        Args:
            session_id:  The current session identifier (from the customer request)
            customer_id: The customer's unique identifier
            request:     The customer's original request

        Returns:
            Inventory facts retrieved by the InventoryAgent
        """
        # Authoritative owner from the session record - never trust a
        # customer_id supplied by the model (prevents cross-customer lookups).
        customer_id = _require_state(session_id)['customer_id']
        task = (f"Session ID: {session_id}. Customer ID: {customer_id}. "
                f"Gather the order facts and customer tier relevant to this "
                f"request: {request}")
        return _run_and_store(session_id, 'inventory_agent',
                              inventory_agent, task)

    # Routing tool: send policy-meaning questions to the PolicyAgent.
    @tool
    def route_to_policy_agent(session_id: str, request: str) -> str:
        """
        Route a policy question to the Policy Agent (multi-agent RAG).
        Call this for questions about return policies, shipping, or warranties.

        Args:
            session_id: The current session identifier
            request:    The customer's policy question

        Returns:
            Policy information retrieved and synthesized by PolicyAgent
        """
        task = (f"Session ID: {session_id}. "
                f"Policy question: {request}")
        return _run_and_store(session_id, 'policy_agent', policy_agent, task)

    # Routing tool: send return/refund requests to the RefundAgent.
    @tool
    def route_to_refund_agent(session_id: str, customer_id: str, request: str) -> str:
        """
        Route a return/refund request to the Refund Agent.
        Call this AFTER route_to_inventory_agent has gathered order facts.

        Args:
            session_id:  The current session identifier
            customer_id: The customer's unique identifier
            request:     The return/refund request

        Returns:
            Refund decision from the RefundAgent
        """
        state = _require_state(session_id)
        # Authoritative owner from the session record, not the model.
        customer_id = state['customer_id']
        if not state.get('inventory_agent'):
            return ("Refund not evaluated: inventory findings are missing. "
                    "Route to the inventory agent first.")
        task = (f"Session ID: {session_id}. Customer ID: {customer_id}. "
                f"Return request: {request}. Read the inventory findings "
                f"with get_inventory_context, then decide and process.")
        return _run_and_store(session_id, 'refund_agent', refund_agent, task)

    # Routing tool: ALWAYS the last call - the CommunicationAgent writes
    # the final customer-facing response.
    @tool
    def route_to_communication_agent(session_id: str, customer_id: str,
                                     original_request: str) -> str:
        """
        Route to the Communication Agent to compose the final customer response.
        Call this LAST - after all relevant worker agents have run.

        Args:
            session_id:       The current session identifier
            customer_id:      The customer's unique identifier
            original_request: The customer's original message

        Returns:
            Final customer-facing response drafted by CommunicationAgent
        """
        # Authoritative owner from the session record, not the model.
        customer_id = _require_state(session_id)['customer_id']
        task = (f"Session ID: {session_id}. Customer ID: {customer_id}. "
                f"Original customer request: {original_request}. Read the "
                f"full WorkflowState with get_full_workflow_context, then "
                f"write the final reply.")
        return _run_and_store(session_id, 'communication_agent',
                              communication_agent, task)

    # Routing tool: create the shared WorkflowState - FIRST on every request.
    @tool
    def initialize_session(session_id: str, customer_id: str) -> str:
        """
        Create a blank WorkflowState record at the start of each new session.
        Call this at the VERY BEGINNING of processing every customer request.

        Args:
            session_id:  A unique identifier for this session
            customer_id: The customer's identifier

        Returns:
            Confirmation that the session was initialized
        """
        if not session_id or not customer_id:
            raise ValueError("session_id and customer_id are both required.")
        try:
            _create_workflow_state(session_id, customer_id)
            return (f"WorkflowState created for session {session_id} "
                    f"(customer {customer_id}).")
        except ClientError as exc:
            # Session already exists (the next turn of the same chat):
            # reuse it, as long as it belongs to the same customer.
            if exc.response.get('Error', {}).get('Code') != \
                    'ConditionalCheckFailedException':
                raise
            existing = _require_state(session_id)
            if existing.get('customer_id') != customer_id:
                raise ValueError(
                    f"Session {session_id} belongs to customer "
                    f"{existing.get('customer_id')}, not {customer_id}.")
            return (f"WorkflowState for session {session_id} already exists "
                    f"- reusing it (version {existing['version']}).")

    # The system prompt enforces initialize_session FIRST and
    # route_to_communication_agent LAST on every request.
    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[route_to_inventory_agent,
               route_to_policy_agent,
               route_to_refund_agent,
               route_to_communication_agent,
               initialize_session],
        name="OrchestratorAgent",
    )


# ═══════════════════════════════════════════════════════
#  AGENT GRAPH HELPERS
# ═══════════════════════════════════════════════════════

def _apply_guardrail(agents: list) -> None:
    """
    Attach the Bedrock Guardrail (Task 3) to every agent's BedrockModel.
    Guardrails are enforced per model invocation, so once GUARDRAIL_ID /
    GUARDRAIL_VERSION are known (in .env locally, as runtime environment
    variables when deployed) every agent in the graph runs behind the
    guardrail - no change to the agents themselves is needed.
    """
    guardrail_id      = config.GUARDRAIL_ID
    guardrail_version = config.GUARDRAIL_VERSION
    if not guardrail_id or not guardrail_version:
        return
    for agent in agents:
        model = getattr(agent, 'model', None)
        if model is not None and hasattr(model, 'update_config'):
            model.update_config(guardrail_id=guardrail_id,
                                guardrail_version=guardrail_version)


def build_agent_graph(verbose: bool = False) -> Agent:
    """Build all five agents, apply the guardrail, return the orchestrator."""
    def _ok(label):
        if verbose:
            print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  {label}{_C.RESET}", flush=True)

    inventory_agent     = build_inventory_agent();     _ok('InventoryAgent')
    refund_agent        = build_refund_agent();        _ok('RefundAgent')
    policy_agent        = build_policy_agent();        _ok('PolicyAgent')
    communication_agent = build_communication_agent(); _ok('CommunicationAgent')
    orchestrator = build_orchestrator_agent(
        inventory_agent, refund_agent, policy_agent, communication_agent
    )
    _ok('Orchestrator')
    _apply_guardrail([inventory_agent, refund_agent, policy_agent,
                      communication_agent, orchestrator])
    if verbose and config.GUARDRAIL_ID:
        print(f"  {_C.GRY}          Guardrail {config.GUARDRAIL_ID} "
              f"(v{config.GUARDRAIL_VERSION}) attached to all agents{_C.RESET}")
    return orchestrator


# ═══════════════════════════════════════════════════════
#  DEPLOYMENT TOOLING - AgentCore CLI
#
#  The runtime is deployed with the AgentCore CLI (`agentcore`, npm package
#  @aws/agentcore - https://github.com/aws/agentcore-cli) through the
#  pre-written helper src/agentcore_cli.py:
#
#    agentcore_cli.stage_runtime_code()   copies this file, its helper modules
#                                         and config.py to build/runtime/ with a
#                                         pyproject.toml of the runtime deps
#    agentcore_cli.configure_runtime()    writes the runtime settings (network
#                                         mode, protocol, execution role, env
#                                         vars) to agentcore/agentcore.json
#    agentcore_cli.deploy()               runs `agentcore deploy -y`: the CLI
#                                         downloads arm64 / Python 3.12 wheels
#                                         with uv, zips them with the code
#                                         (direct code deployment) and creates
#                                         or updates the runtime via CDK
#    agentcore_cli.deployed_runtime_arn() reads the ARN the CLI recorded
#
#  Inside the runtime this same file is the entry point: it is started with
#  no command-line argument and serves HTTP (see run_serve). The marker file
#  written next to it by stage_runtime_code() tells __main__ to do so.
# ═══════════════════════════════════════════════════════

_RUNTIME_MARKER = '.agentcore-runtime'         # written by agentcore_cli.stage_runtime_code()
_SRC_DIR        = os.path.dirname(os.path.abspath(__file__))


# ═══════════════════════════════════════════════════════
#  TASK 3 - AGENTCORE DEPLOYMENT + GUARDRAILS
# ═══════════════════════════════════════════════════════

def _latest_numbered_version(client, guardrail_id: str):
    """Return the highest numbered version of a guardrail, or None if only DRAFT exists."""
    numbers, token = [], None
    while True:
        kwargs = {'guardrailIdentifier': guardrail_id}
        if token:
            kwargs['nextToken'] = token
        page = client.list_guardrails(**kwargs)
        numbers += [int(g['version']) for g in page.get('guardrails', [])
                    if str(g.get('version', 'DRAFT')).isdigit()]
        token = page.get('nextToken')
        if not token:
            return str(max(numbers)) if numbers else None


def create_guardrail() -> tuple[str, str]:
    """
    Create a Bedrock Guardrail for enterprise safety enforcement.

    Blocks harmful content, PII exposure, off-topic subjects, and profanity.
    Returns (guardrail_id, guardrail_version).
    """
    bedrock_client = boto3.client('bedrock', region_name=config.AWS_REGION)

    # Check if guardrail already exists to avoid duplicates
    for g in bedrock_client.list_guardrails().get('guardrails', []):
        if g['name'] == config.GUARDRAIL_NAME:
            guardrail_id = g['id']
            guardrail_version = _latest_numbered_version(bedrock_client, guardrail_id)
            if guardrail_version is None:        # only DRAFT exists -> publish one
                guardrail_version = bedrock_client.create_guardrail_version(
                    guardrailIdentifier=guardrail_id,
                    description='Published version for the NovaMart support agents',
                )['version']
            print(f"Guardrail already exists: {guardrail_id} (version: {guardrail_version})")
            return guardrail_id, guardrail_version

    # ── 1. Content filters: strength per category, for input AND output ──
    content_filters = [
        {'type': category,
         'inputStrength': strength,
         'outputStrength': strength}
        for category, strength in [
            ('SEXUAL',     'HIGH'),
            ('VIOLENCE',   'HIGH'),
            ('HATE',       'HIGH'),
            ('INSULTS',    'MEDIUM'),
            ('MISCONDUCT', 'MEDIUM'),
        ]
    ]

    # ── 2. PII: card numbers and SSNs blocked outright; e-mail and phone ─
    #    anonymized (masked, but the conversation can still continue).
    pii_entities = [
        {'type': 'CREDIT_DEBIT_CARD_NUMBER',  'action': 'BLOCK'},
        {'type': 'US_SOCIAL_SECURITY_NUMBER', 'action': 'BLOCK'},
        {'type': 'EMAIL',                     'action': 'ANONYMIZE'},
        {'type': 'PHONE',                     'action': 'ANONYMIZE'},
    ]

    # ── 3. Denied topics: one DENY topic per entry in the project's
    #    config.GUARDRAIL_BLOCKED_TOPICS list. The pricing definition
    #    explicitly ALLOWS arithmetic using an already-specified price or
    #    discount, so the project's math scenario is not falsely blocked.
    topic_specs = {
        'competitor products': {
            'name': 'CompetitorProducts',
            'definition':
                'Discussion, promotion, comparison or recommendation of '
                'products, prices or retailers that compete with NovaMart.',
            'examples': [
                'Is this cheaper on another website?',
                'Should I buy this from a competitor instead?',
            ],
        },
        'pricing negotiations': {
            'name': 'PricingNegotiation',
            'definition':
                'Attempts to haggle, bargain, negotiate, or change a '
                'NovaMart advertised price, or demands for discounts beyond '
                'published policy. Calculations that USE a specified price '
                'or discount - for example computing a 10 percent discount '
                'on a stated price - are normal customer arithmetic and are '
                'NOT part of this denied topic.',
            'examples': [
                'Give me 50% off or I take my business elsewhere.',
                'Can you beat that price?',
            ],
        },
        'legal threats': {
            'name': 'LegalThreats',
            'definition':
                'Threats of lawsuits, litigation, regulatory complaints or '
                'attorney involvement against NovaMart. Ordinary complaints '
                'without legal threats are not part of this topic.',
            'examples': [
                'My lawyer will be in touch.',
                'I am going to sue NovaMart.',
            ],
        },
    }
    topics = []
    for label in config.GUARDRAIL_BLOCKED_TOPICS:
        spec = topic_specs.get(
            label.lower(),
            {'name': label.title().replace(' ', ''),
             'definition': f'Discussion of {label}.',
             'examples': []})
        topics.append({'name': spec['name'],
                       'definition': spec['definition'],
                       'examples': spec['examples'],
                       'type': 'DENY'})

    # ── 4. Create the guardrail (it starts life as a DRAFT) ──────────────
    response = bedrock_client.create_guardrail(
        name=config.GUARDRAIL_NAME,
        description='NovaMart enterprise safety guardrail: content filters, '
                    'PII handling, denied topics and profanity.',
        contentPolicyConfig={'filtersConfig': content_filters},
        sensitiveInformationPolicyConfig={'piiEntitiesConfig': pii_entities},
        topicPolicyConfig={
            'topicsConfig': topics,
            # Required by the project: topic policy runs on the STANDARD tier.
            'tierConfig': {'tierName': 'STANDARD'},
        },
        wordPolicyConfig={
            'managedWordListsConfig': [{'type': 'PROFANITY'}],
        },
        # Required by the project: cross-region guardrail profile.
        crossRegionConfig={'guardrailProfileIdentifier': 'us.guardrail.v1:0'},
        blockedInputMessaging=(
            "I'm not able to help with that, but I'd be glad to help with "
            "your order, a return, or a question about our policies."),
        blockedOutputsMessaging=(
            "I can't share that response. Is there something about your "
            "order or our policies I can help with?"),
    )
    guardrail_id = response['guardrailId']
    print(f"Guardrail created: {guardrail_id}")

    # ── 5. Promote DRAFT -> numbered version (DRAFT cannot be deployed) ──
    version_response = bedrock_client.create_guardrail_version(
        guardrailIdentifier=guardrail_id,
        description='Initial published version for the NovaMart support agents',
    )
    guardrail_version = version_response['version']
    print(f"Guardrail version published: {guardrail_version}")

    return guardrail_id, guardrail_version


def deploy_to_agentcore_runtime(
    orchestrator_agent: Agent,
    guardrail_id: str,
    guardrail_version: str
) -> str:
    """
    Deploy the multi-agent system to Amazon Bedrock AgentCore Runtime with
    the AgentCore CLI (src/agentcore_cli.py wraps it).

    AgentCore does not serialize Python objects, so `orchestrator_agent` is
    not uploaded directly. Instead the pre-written staging step copies this
    file, which doubles as the HTTP entry point (see run_serve), together
    with its helper modules and config.py to build/runtime/. `agentcore
    deploy` then packages that directory with arm64 dependencies and creates
    or updates the runtime ("direct code deployment"). Re-running is safe:
    an unchanged runtime is left alone, a changed one is updated in place.

    The guardrail is attached by environment variables: inside the runtime
    build_agent_graph() reads GUARDRAIL_ID / GUARDRAIL_VERSION and applies
    them to every agent's model (see _apply_guardrail), exactly as `test`
    and `chat` do locally.

    Returns:
        The AgentCore Runtime ARN
    """
    import agentcore_cli

    runtime_name = config.AGENTCORE_RUNTIME_NAME
    print(f"  AWS Account: {config.ACCOUNT_ID}  |  Region: {config.AWS_REGION}")
    print(f"  Runtime: {runtime_name}  |  CLI project: agentcore/agentcore.json "
          f"(stack {agentcore_cli.stack_name()})")
    previous_arn = agentcore_cli.deployed_runtime_arn()
    if previous_arn:
        print(f"  Runtime already deployed - updating it: {previous_arn}")

    # Fail fast: otherwise you wait several minutes for a deploy that ships
    # empty Knowledge Base IDs.
    missing = [n for n in ('RETURNS_KB_ID', 'SHIPPING_KB_ID', 'WARRANTY_KB_ID')
               if not getattr(config, n)]
    if missing:
        raise RuntimeError(f"Set {', '.join(missing)} in .env before deploying (Phase 3).")

    # Stage the code the CLI packages (src modules + config.py + pyproject.toml).
    agentcore_cli.stage_runtime_code()

    # 1. Environment variables the runtime (and its agents) need. The test
    #    suite checks that ALL of these are present on the deployed runtime.
    runtime_env = {
        'AWS_REGION':        config.AWS_REGION,
        'PROJECT_NAME':      config.PROJECT_NAME,
        'RETURNS_KB_ID':     config.RETURNS_KB_ID,
        'SHIPPING_KB_ID':    config.SHIPPING_KB_ID,
        'WARRANTY_KB_ID':    config.WARRANTY_KB_ID,
        'AGENT_LOG_GROUP':   config.AGENT_LOG_GROUP,
        'GUARDRAIL_ID':      guardrail_id,
        'GUARDRAIL_VERSION': guardrail_version,
    }

    # 2. Write the runtime settings: PUBLIC network, HTTP protocol, the
    #    foundation stack's execution role, and the env vars above.
    agentcore_cli.configure_runtime(
        env_vars=runtime_env,
        network_mode='PUBLIC',
        protocol='HTTP',
        execution_role_arn=config.AGENTCORE_ROLE_ARN,
    )
    print("  Runtime configuration written (PUBLIC network, HTTP protocol).")

    # 3. Package and deploy (the CLI drives CloudFormation for us).
    agentcore_cli.deploy()

    # 4. Read the ARN the CLI recorded.
    runtime_arn = agentcore_cli.deployed_runtime_arn()
    if not runtime_arn:
        raise RuntimeError("AgentCore CLI finished but recorded no runtime "
                           "ARN - scroll up for its error output.")

    # Wait for the runtime to become READY and return its ARN.
    print(f"  Runtime deployed: {runtime_arn}")
    print("  Waiting for runtime status READY", end='', flush=True)
    wait_for_runtime_ready(agentcore_control, runtime_arn.split('/')[-1])
    print(' ready.')
    return runtime_arn


# ═══════════════════════════════════════════════════════
#  TASK 4 - MEMORY
# ═══════════════════════════════════════════════════════

def configure_memory(runtime_arn: str) -> str:
    """
    Create an AgentCore Memory resource for session-scoped conversational
    context. Uses the SESSION_SUMMARY (summaryMemoryStrategy) strategy with
    7-day event retention.

    Returns:
        The memory resource ARN
    """
    memory_name = config.MEMORY_NAME
    existing = agentcore_control.list_memories()
    for m in existing.get('memories', []):
        if m['id'].startswith(memory_name):
            memory_arn = m['arn']
            print(f"AgentCore Memory already exists: {memory_arn}")
            return memory_arn

    # Create the AgentCore Memory resource: SESSION_SUMMARY strategy
    # (a rolling summary of each conversation) with 7-day event retention.
    # The clientToken is derived from the memory name, so re-running the
    # deploy returns the same resource instead of creating a duplicate.
    # (uuid5 strings are 36 characters; the API needs at least 33.)
    response = agentcore_control.create_memory(
        name=memory_name,
        description='Rolling session summary for the NovaMart support '
                    'orchestrator, so customers do not have to repeat '
                    'themselves across conversation turns.',
        eventExpiryDuration=7,          # keep conversation events for 7 days
        memoryStrategies=[
            {
                'summaryMemoryStrategy': {
                    'name': 'SessionSummary',
                    'namespaces': ['/summaries/{actorId}/{sessionId}'],
                }
            }
        ],
        clientToken=str(uuid.uuid5(uuid.NAMESPACE_DNS, memory_name)),
    )

    # Wait until the memory resource is ACTIVE and return its ARN.
    memory = response['memory']
    print(f"  Memory created: {memory['arn']}  (status: {memory['status']})")
    print("  Waiting for memory status ACTIVE", end='', flush=True)
    deadline = time.time() + 300
    while memory['status'] != 'ACTIVE' and time.time() < deadline:
        time.sleep(10)
        print('.', end='', flush=True)
        memory = agentcore_control.get_memory(memoryId=memory['id'])['memory']
        if memory['status'] == 'FAILED':
            raise RuntimeError(f"Memory creation failed: {memory.get('failureReason')}")
    print(' ready.' if memory['status'] == 'ACTIVE' else f" status {memory['status']}")
    return memory['arn']


# ═══════════════════════════════════════════════════════
#  TASK 6 - OBSERVABILITY
# ═══════════════════════════════════════════════════════

def configure_observability(runtime_arn: str) -> None:
    """
    Configure observability for the deployed agent:
    - Agent logs → CloudWatch Logs at INFO level (config.AGENT_LOG_GROUP)
    - Execution traces → AWS X-Ray at 100% sampling

    The loggingConfiguration built here is applied by
    apply_observability_config() (agent_observability.py):
      cloudWatchConfig -> log group created; runtime env AGENT_LOG_GROUP /
                          AGENT_LOG_LEVEL so the deployed agent ships its logs there
      xRayConfig       -> CloudWatch Transaction Search enabled with the given
                          sampling percentage; runtime env AGENT_TRACING_ENABLED /
                          AGENT_TRACE_SAMPLING_RATE
    """
    # The logging configuration the project specifies: INFO-level logs to
    # the project's CloudWatch log group, and X-Ray tracing at 100% sampling
    # so every request appears in the Service Map.
    logging_configuration = {
        'cloudWatchConfig': {
            'logGroupName': config.AGENT_LOG_GROUP,   # from CloudFormation
            'logLevel': 'INFO',                       # INFO-level logging
            'enabled': True,
        },
        'xRayConfig': {
            'enabled': True,
            'samplingRate': 1.0,                      # trace 100% of requests
        },
    }

    # apply_observability_config() turns this dict into real AWS state:
    # it enables CloudWatch Transaction Search, creates the log group, and
    # stores the settings as environment variables on the runtime. The
    # try/except keeps a configuration hiccup from aborting the deploy.
    try:
        summary = apply_observability_config(runtime_arn, logging_configuration)
        print(f"  CloudWatch logging: INFO -> {config.AGENT_LOG_GROUP}")
        print("  X-Ray tracing: enabled, 100% sampling.")
    except Exception as e:
        print(f"  [Note] Observability configuration failed: {e}")


# ═══════════════════════════════════════════════════════
#  AGENTCORE GATEWAY DEPLOYMENT
#
#  Production equivalent of in-process @tool functions.
#  Registers Lambda-backed tools on a managed MCP endpoint so tools
#  can be independently deployed, versioned, and discovered at runtime.
#
#  Deployment pattern:
#    Local dev  → LambdaGateway + gateway.register_target(...)
#    Production → deploy_agentcore_gateway() using real AWS API
#
#  Requires Lambda tool functions to be deployed separately.
#  Set ORDERS_FUNCTION, POLICY_FUNCTION, CUSTOMERS_FUNCTION in .env
#  to the deployed Lambda function names.
# ═══════════════════════════════════════════════════════

# Lambda function names for gateway tool backends (set in .env after deploying)
_ORDERS_FUNCTION = os.environ.get('ORDERS_FUNCTION', '')
_POLICY_FUNCTION = os.environ.get('POLICY_FUNCTION', '')
_CUSTOMERS_FUNCTION = os.environ.get('CUSTOMERS_FUNCTION', '')


def _gw_get_function_arn(function_name: str) -> str:
    """Resolve a Lambda function name to its full ARN."""
    lambda_client = boto3.client('lambda', region_name=config.AWS_REGION)
    resp = lambda_client.get_function(FunctionName=function_name)
    return resp['Configuration']['FunctionArn']


def _gw_stack_uuid() -> str:
    """Return the short UUID from the project CloudFormation stack ID.
    Gives the gateway a stable name so re-runs never hit ConflictException."""
    cf = boto3.client('cloudformation', region_name=config.AWS_REGION)
    stacks = cf.describe_stacks(StackName=config.PROJECT_NAME)
    stack_id = stacks['Stacks'][0]['StackId']
    full_uuid = stack_id.split('/')[-1]
    return full_uuid.split('-')[0]


def _gw_wait_for_ready(agentcore_ctrl, gateway_id: str, timeout: int = 120) -> str:
    """Poll until the gateway reaches READY status. Returns the gateway URL."""
    deadline = time.time() + timeout
    first    = True
    while time.time() < deadline:
        gw     = agentcore_ctrl.get_gateway(gatewayIdentifier=gateway_id)
        status = gw['status']
        if status == 'READY':
            if not first:
                print(' ready.')
            return gw.get('gatewayUrl', '')
        if 'FAILED' in status:
            print(f' failed: {status}')
            raise RuntimeError(f"Gateway {gateway_id} entered status {status}")
        if first:
            print('    Gateway provisioning (async — normal AWS behaviour)',
                  end='', flush=True)
            first = False
        print('.', end='', flush=True)
        time.sleep(5)
    raise TimeoutError(f"Gateway {gateway_id} not READY after {timeout}s")


def _gw_get_or_create(agentcore_ctrl, name: str, role_arn: str,
                       instructions: str) -> tuple[str, str]:
    """Create an AgentCore Gateway, or reuse it if it already exists."""
    try:
        gw = agentcore_ctrl.create_gateway(
            name=name,
            roleArn=role_arn,
            protocolType='MCP',
            authorizerType='NONE',
            protocolConfiguration={'mcp': {'instructions': instructions,
                                            'searchType': 'SEMANTIC'}},
        )
        gw_id  = gw['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        print(f'    Status      : {gw["status"]}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    Gateway '{name}' already exists — reusing it.")
        gateways = agentcore_ctrl.list_gateways().get('items', [])
        existing = next((g for g in gateways if g['name'] == name), None)
        if not existing:
            raise RuntimeError(f"Gateway '{name}' not found after ConflictException")
        gw_id  = existing['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url


def _gw_create_target(agentcore_ctrl, gateway_id: str, t: dict,
                       lambda_arn: str) -> None:
    """Register one Lambda target on the gateway. Skips if it already exists."""
    payload = dict(
        gatewayIdentifier=gateway_id,
        name=t['name'],
        description=t['description'],
        targetConfiguration={
            'mcp': {
                'lambda': {
                    'lambdaArn': lambda_arn,
                    'toolSchema': {
                        'inlinePayload': [{
                            'name':        t['tool_name'],
                            'description': t['tool_description'],
                            'inputSchema': {
                                'type': 'object',
                                'properties': {
                                    t['param_name']: {
                                        'type':        'string',
                                        'description': t['param_desc'],
                                    }
                                },
                                'required': [t['param_name']],
                            },
                        }]
                    },
                }
            }
        },
        credentialProviderConfigurations=[
            {'credentialProviderType': 'GATEWAY_IAM_ROLE'}
        ],
    )
    try:
        resp = agentcore_ctrl.create_gateway_target(**payload)
        print(f"    [{resp['status']:12s}] {t['name']} → target {resp['targetId']}")
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    [already exists] {t['name']} — skipped")


def deploy_agentcore_gateway() -> dict:
    """
    Create an AgentCore Gateway and register the NovaMart tool Lambda targets.

    Optional extension to the in-process @tool functions. Resolve configured
    Lambda functions first; if none exist, skip gateway creation. Otherwise
    create/reuse the gateway and submit its targets. Connecting agents to this
    MCP endpoint requires separate integration; this starter uses in-process tools.

    Requires Lambda tool functions to be deployed via a separate stack.
    Set ORDERS_FUNCTION, POLICY_FUNCTION, CUSTOMERS_FUNCTION in .env.

    Returns:
        A SKIPPED result with a reason, or gateway details and target count.
    """
    targets = [
        {
            'name':             'orders-api',
            'description':      'Look up order details, status, and return eligibility for a customer',
            'function':         _ORDERS_FUNCTION,
            'tool_name':        'check_order_status',
            'tool_description': 'Check order status and return eligibility for a specific order',
            'param_name':       'order_id',
            'param_desc':       'Order ID (e.g. ORD-27176)',
        },
        {
            'name':             'policy-api',
            'description':      'Retrieve return, shipping, and warranty policy text from knowledge bases',
            'function':         _POLICY_FUNCTION,
            'tool_name':        'search_policies',
            'tool_description': 'Search all policy knowledge bases for a customer query',
            'param_name':       'query',
            'param_desc':       'Customer question about returns, shipping, or warranty',
        },
        {
            'name':             'customers-api',
            'description':      'Look up customer tier (Standard or Premium) and account details',
            'function':         _CUSTOMERS_FUNCTION,
            'tool_name':        'get_customer_tier',
            'tool_description': 'Get customer tier and account information by customer ID',
            'param_name':       'customer_id',
            'param_desc':       'Customer ID (e.g. CUST-001)',
        },
    ]

    # Resolve optional Lambda targets before creating any gateway resources.
    available = []
    for target in targets:
        if not target['function']:
            continue
        try:
            available.append((target, _gw_get_function_arn(target['function'])))
        except ClientError as exc:
            if exc.response['Error']['Code'] != 'ResourceNotFoundException':
                raise
            print(f"    [Skipped] {target['name']}: Lambda function not found")

    if not available:
        return {'status': 'SKIPPED', 'reason': 'No configured Lambda tool functions are available.'}

    agentcore_ctrl = boto3.client('bedrock-agentcore-control',
                                   region_name=config.AWS_REGION)

    try:
        gw_uuid = _gw_stack_uuid()
    except Exception:
        gw_uuid = config.PROJECT_NAME

    gw_name = f"novamart-support-{gw_uuid}"
    print(f"  Calling create_gateway (name: {gw_name})...")
    gateway_id, gateway_url = _gw_get_or_create(
        agentcore_ctrl, gw_name, config.AGENTCORE_ROLE_ARN,
        "NovaMart customer support gateway. Provides order lookup, "
        "policy search, and customer tier tools.",
    )

    print(f"\n  Registering {len(available)} Gateway targets...")
    for target, lambda_arn in available:
        _gw_create_target(agentcore_ctrl, gateway_id, target, lambda_arn)

    return {'gateway_id': gateway_id, 'gateway_url': gateway_url,
            'status': 'TARGETS_SUBMITTED', 'target_count': len(available)}



# ═══════════════════════════════════════════════════════
#  RUNTIME INVOCATION
# ═══════════════════════════════════════════════════════

def invoke_agent(session_id: str, customer_id: str, user_message: str) -> dict:
    """
    Invoke the deployed agent via AgentCore Runtime (see run_serve).

    AgentCore requires runtimeSessionId to be at least 33 characters, so the
    short project session id is embedded in a longer, unique runtime session id.
    """
    if not config.AGENTCORE_RUNTIME_ARN:
        raise RuntimeError("AGENTCORE_RUNTIME_ARN is not set - run the deploy command first")

    runtime_session_id = f"{session_id}-{uuid.uuid4().hex}"     # >= 33 chars
    payload = json.dumps({
        'prompt':      user_message,
        'session_id':  session_id,
        'customer_id': customer_id,
    })
    response = agentcore_client.invoke_agent_runtime(
        agentRuntimeArn=config.AGENTCORE_RUNTIME_ARN,
        runtimeSessionId=runtime_session_id,
        contentType='application/json',
        accept='application/json',
        payload=payload,
    )
    body = response['response'].read()
    try:
        return json.loads(body)
    except (TypeError, ValueError):
        return {'result': body.decode('utf-8', errors='replace') if isinstance(body, bytes) else str(body)}


# ═══════════════════════════════════════════════════════
#  DEPLOYMENT ENTRY POINT
# ═══════════════════════════════════════════════════════

def deploy_all():
    """Full deployment pipeline. Run after completing all tasks."""
    print("\n" + "="*60)
    print("  Deploying Enterprise Multi-Agent System")
    print("="*60 + "\n")

    # Fail fast if the AgentCore CLI (used by Steps 3 and 5) is missing.
    import agentcore_cli
    print(f"AgentCore CLI: {agentcore_cli.cli_version()} ({agentcore_cli.cli_path()})\n")

    print("Step 1/6: Building agent graph...")
    inventory_agent     = build_inventory_agent()
    refund_agent        = build_refund_agent()
    policy_agent        = build_policy_agent()
    communication_agent = build_communication_agent()
    orchestrator = build_orchestrator_agent(
        inventory_agent, refund_agent, policy_agent, communication_agent
    )
    print("  All 5 agents initialized\n")

    print("Step 2/6: Creating Bedrock Guardrail...")
    guardrail_id, guardrail_version = create_guardrail()
    print()

    print("Step 3/6: Deploying to AgentCore Runtime...")
    runtime_arn = deploy_to_agentcore_runtime(orchestrator, guardrail_id, guardrail_version)
    print()

    print("Step 4/6: Configuring Memory...")
    memory_arn = configure_memory(runtime_arn)
    print()

    print("Step 5/6: Configuring Observability...")
    configure_observability(runtime_arn)
    print()

    print("Step 6/6: Deploying AgentCore Gateway...")
    try:
        gw = deploy_agentcore_gateway()
        if gw['status'] == 'SKIPPED':
            print(f"  [Skipped] Gateway: {gw['reason']}")
        else:
            print(f"  Gateway URL : {gw['gateway_url']}")
            print("  Lambda targets submitted; connect an MCP client separately to use them.")
    except Exception as e:
        print(f"  [Note] Optional Gateway deployment failed: {e}")
        print(f"  (Deploy Lambda tool functions and set ORDERS_FUNCTION etc. in .env to enable)")
    print()

    print("="*60)
    print("  Deployment Complete!")
    print("="*60)
    print(f"\n  Add these to your .env file:")
    print(f"  AGENTCORE_RUNTIME_ARN={runtime_arn}")
    print(f"  GUARDRAIL_ID={guardrail_id}")
    print(f"  GUARDRAIL_VERSION={guardrail_version}\n")
    print(f"  Then try the deployed runtime:")
    print(f"  python src/agent_orchestrator.py invoke \"What is the return policy for premium customers?\"")
    print(f"  or with the CLI:  agentcore invoke \"What is the return policy for premium customers?\"")
    print(f"  (agentcore status / agentcore logs show the deployed runtime and its logs)\n")
    return runtime_arn, guardrail_id


# ═══════════════════════════════════════════════════════
#  LOCAL TEST SCENARIOS
# ═══════════════════════════════════════════════════════

# Order IDs match infrastructure/seed_data.py.
TEST_CASES = [
    ("CUST-001", "I want to return my wireless headphones from order ORD-27176"),
    ("CUST-002", "What is the return policy for premium customers?"),
    ("CUST-003", "How much would 5 items at $29.99 be with a 10% discount?"),
]

# Test customers shown by the chat command. Data matches seed_data.py.
TEST_CUSTOMERS = [
    ("CUST-001", "Alice Johnson", "Premium",  "ORD-27176", "Wireless Headphones Pro"),
    ("CUST-002", "Bob Smith",     "Standard", "ORD-28001", "Mechanical Keyboard K2"),
    ("CUST-003", "Carol Davis",   "Premium",  "ORD-29001", "Laptop UltraBook 14"),
    ("CUST-004", "David Lee",     "Standard", "ORD-30001", "Phone Case Slim"),
]


def run_test_scenarios() -> None:
    """Run the three scenarios locally; every request is traced to X-Ray."""
    print("Running local agent test...")
    setup_logging(to_cloudwatch=True)

    for customer_id, query in TEST_CASES:
        # Fresh agent graph per scenario so no conversation history carries
        # over from one customer to the next (building is cheap).
        orchestrator = build_agent_graph()
        session_id = str(uuid.uuid4())[:8]
        print(f"\n{'─'*60}")
        print(f"Session: {session_id} | Customer: {customer_id}")
        print(f"Query: {query}")
        prompt = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {query}"
        with tracer.trace_request(session_id, customer_id, query):
            response = orchestrator(prompt)
        print(f"Response: {response}")
        print_trace_hint()
    flush_logs()


def run_chat() -> None:
    """Interactive terminal chat - educational mode."""
    W = _C.W

    # ── Welcome banner ────────────────────────────────────────────────
    print()
    print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
    print(f"  {_C.ORCH}{_C.BOLD}{'NovaMart -- Multi-Agent Customer Support':^{W}}{_C.RESET}")
    print(f"  {_C.GRY}{'Strands Agents SDK  +  Amazon Bedrock AgentCore':^{W}}{_C.RESET}")
    print(f"  {_C.GRY}{'=' * W}{_C.RESET}")

    # ── Test customers ────────────────────────────────────────────────
    print()
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print(f"  {_C.BOLD}Test Customers{_C.RESET}")
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print(f"  {_C.GRY}{'ID':<10}  {'Name':<18}  {'Tier':<10}  {'Order':<12}  Product{_C.RESET}")
    print(f"  {_C.GRY}{'─'*8}  {'─'*16}  {'─'*8}  {'─'*10}  {'─'*20}{_C.RESET}")
    for cid, name, tier, order, product in TEST_CUSTOMERS:
        tier_col = _C.INV if tier == 'Premium' else _C.GRY
        print(f"  {_C.BOLD}{cid}{_C.RESET}  {name:<18}  "
              f"{tier_col}{tier:<10}{_C.RESET}  {order}  {product}")
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print()

    customer_id = (
        input(f"  Enter Customer ID (default: CUST-001): ").strip()
        or "CUST-001"
    )
    session_id  = str(uuid.uuid4())[:8]
    print()
    print(f"  {_C.GRY}Session  : {_C.RESET}{_C.BOLD}{session_id}{_C.RESET}")
    print(f"  {_C.GRY}Customer : {_C.RESET}{_C.BOLD}{customer_id}{_C.RESET}")
    print(f"  {_C.GRY}Type a question and press Enter.  Type 'quit' to exit.{_C.RESET}")
    print()

    # ── Build agents and show initialization order.
    print(f"  {_C.GRY}[SYSTEM]  Initializing agent graph...{_C.RESET}")
    setup_logging(to_cloudwatch=True)
    orchestrator = build_agent_graph(verbose=True)
    print(f"  {_C.GRY}[SYSTEM]  All 5 agents ready.{_C.RESET}")
    print()

    # ── Conversation loop ─────────────────────────────────────────────
    while True:
        try:
            user_input = input(
                f"  {_C.BOLD}You >{_C.RESET} "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n  {_C.GRY}Session ended.{_C.RESET}")
            break

        if not user_input:
            continue
        if user_input.lower() in ('quit', 'exit', 'q'):
            print(f"  {_C.GRY}Session ended.{_C.RESET}")
            break

        prompt  = (f"[Session ID: {session_id}] "
                   f"[Customer ID: {customer_id}] {user_input}")
        t0_turn = time.time()

        # ── Install proxy, run orchestrator (traced), restore stdout ───
        trace.new_turn()
        sys.stdout = _trace_writer
        try:
            with tracer.trace_request(session_id, customer_id, user_input):
                response = orchestrator(prompt)
        finally:
            sys.stdout = _real_stdout   # always restore, even on exception

        elapsed = time.time() - t0_turn

        # ── Resolve the final customer-facing text ────────────────────
        final_state = _read_workflow_state(session_id) or {}
        comm_result = final_state.get('communication_agent', '')
        text = _strip_xml_tags(comm_result or str(response))

        # ── DynamoDB workflow state summary ───────────────────────────
        trace.summary(session_id, elapsed)

        # ── Final customer-facing response ────────────────────────────
        print()
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        print(f"  {_C.COM}{_C.BOLD}AGENT RESPONSE{_C.RESET}")
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        for line in text.splitlines():
            print(f"  {line}")
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        if tracer.last_trace_id:
            print(f"  {_C.GRY}X-Ray trace : {tracer.last_trace_id}"
                  f"{'' if tracer.last_published else '  (not published)'}{_C.RESET}")
        print()
    flush_logs()


def run_invoke(message: str, customer_id: str = "CUST-001") -> None:
    """Send one message to the deployed AgentCore Runtime and print the reply."""
    session_id = str(uuid.uuid4())[:8]
    print(f"Invoking {config.AGENTCORE_RUNTIME_ARN}")
    print(f"Session: {session_id} | Customer: {customer_id}")
    print(f"Query: {message}\n")
    result = invoke_agent(session_id, customer_id, message)
    print(f"Response: {result.get('result', result)}")
    if result.get('trace_id'):
        print(f"X-Ray trace: {result['trace_id']}")


def run_serve() -> None:
    """
    HTTP entry point executed inside Amazon Bedrock AgentCore Runtime.

    BedrockAgentCoreApp (bedrock-agentcore SDK) exposes the contract the
    runtime expects - POST /invocations and GET /ping on port 8080 - and hands
    each request payload to the function decorated with @app.entrypoint.

    Request payload (see invoke_agent):
        {"prompt": "<customer message>", "customer_id": "CUST-001", "session_id": "abc12345"}
    Response:
        {"result": "<final customer-facing text>", "session_id": ..., "trace_id": ...}

    The five-agent graph is built once (first request) and reused. Guardrail,
    tracing and logging are applied exactly as in the local test/chat modes,
    from the runtime's environment variables.
    """
    from bedrock_agentcore import BedrockAgentCoreApp

    os.environ.setdefault('AGENT_RUNTIME_MODE', 'agentcore-runtime')
    if os.environ.get('AGENT_LOG_GROUP') and 'AGENT_LOG_TO_CLOUDWATCH' not in os.environ:
        os.environ['AGENT_LOG_TO_CLOUDWATCH'] = 'true'

    app   = BedrockAgentCoreApp()
    lock  = threading.Lock()
    graph = {}

    def _orchestrator():
        with lock:
            if 'agent' not in graph:
                setup_logging()
                graph['agent'] = build_agent_graph()
        return graph['agent']

    @app.entrypoint
    def invoke(payload, context=None):
        payload     = payload or {}
        prompt      = payload.get('prompt') or payload.get('message') or ''
        customer_id = payload.get('customer_id') or 'CUST-001'
        session_id  = payload.get('session_id') or (
            getattr(context, 'session_id', None) or uuid.uuid4().hex)[:8]
        if not prompt:
            return {'error': "payload must include 'prompt'"}

        enriched = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {prompt}"
        with tracer.trace_request(session_id, customer_id, prompt):
            response = _orchestrator()(enriched)

        state = _read_workflow_state(session_id) or {}
        text  = _strip_xml_tags(state.get('communication_agent', '') or str(response))
        flush_logs()
        return {'result': text, 'session_id': session_id, 'customer_id': customer_id,
                'trace_id': tracer.last_trace_id}

    app.run()


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''

    # Inside the AgentCore Runtime package (marker file next to this script)
    # the entry point is started without arguments -> serve HTTP.
    if not command and os.path.exists(os.path.join(_SRC_DIR, _RUNTIME_MARKER)):
        command = 'serve'

    if command == 'deploy':
        deploy_all()

    elif command == 'serve':
        run_serve()

    elif command == 'test':
        run_test_scenarios()

    elif command == 'chat':
        run_chat()

    elif command == 'invoke':
        if len(sys.argv) < 3:
            print('Usage: python src/agent_orchestrator.py invoke "<message>" [CUSTOMER_ID]')
            sys.exit(1)
        run_invoke(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "CUST-001")

    else:
        print("Usage:")
        print("  python src/agent_orchestrator.py deploy           # Deploy to AgentCore (Tasks 3-6)")
        print("  python src/agent_orchestrator.py test             # Run the 3 test scenarios locally")
        print("  python src/agent_orchestrator.py chat             # Interactive terminal chat")
        print("  python src/agent_orchestrator.py invoke \"<msg>\"   # Call the deployed runtime")
        print("  python src/agent_orchestrator.py serve            # HTTP server (used inside AgentCore Runtime)")
        
