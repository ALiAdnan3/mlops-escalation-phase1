"""The support agent as a LangGraph state machine.

    START -> route --escalate--> handoff ------------------------------> END
                   \\--answer--> agent <-> tools (at most AGENT_MAX_TOOL_ROUNDS) -> END
                                  \\-- LLM unavailable --> extractive ---------> END

- `route` uses the escalation model's decision, computed before the graph runs (the ML gate stays a
  plain, fast, tested function, not an LLM call).
- `handoff` opens a ticket and tells the customer. No LLM is involved, so it always works.
- `agent` asks the LLM, which answers or calls tools (search_kb, lookup_order, create_ticket). `tools`
  runs them and feeds the results back. The round cap stops a looping model.
- If the LLM is off, failing or its circuit is open, `extractive` returns the best KB answer.

Why LangGraph rather than a hand-written loop: the flow is explicit and inspectable (nodes, edges,
state), LangSmith can trace it, and adding a step (say, a guardrail node) is one node and one edge.
"""
from __future__ import annotations

import json
import logging
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agent import tools
from src.common.tracing import span
from src.serving import llm
from src.serving.telemetry import TOOL_CALLS

log = logging.getLogger("agent")

SYSTEM_PROMPT = (
    "You are a customer-support assistant for an online shop. Use the tools: search_kb for how-to and "
    "policy questions, lookup_order when the customer gives an order number, create_ticket when the "
    "knowledge base can't solve the problem or they ask for a person. Answer ONLY from tool results; "
    "never invent policies, prices or order details. Keep placeholders like {{Order Number}} exactly as "
    "written. Be concise (under 120 words) and friendly."
)
HANDOFF_MESSAGE = ("I'm connecting you with a member of our support team. Your ticket is {ticket}; "
                   "an agent will pick it up shortly.")
HANDOFF_NO_TICKET = "I'm connecting you with a member of our support team; an agent will pick this up shortly."


class AgentState(TypedDict, total=False):
    query: str
    gate: dict                  # escalation model output: escalate, probability, top_matches...
    messages: list[dict]        # the LLM conversation, OpenAI format
    tool_calls: list[dict]      # [{tool, args, ok}] for the API response and metrics
    rounds: int
    answer: str
    source: str                 # "llm" | "extractive" | "handoff"
    ticket_id: str | None


def build() -> Any:
    """Compile the graph once at start-up. The live model and the settings are passed per call
    (`config["configurable"]`), because the model can hot-swap and settings differ per environment."""

    def route(state: AgentState) -> str:
        return "handoff" if state["gate"]["escalate"] else "agent"

    def handoff(state: AgentState, config) -> AgentState:
        settings = config["configurable"]["settings"]
        ticket = tools.create_ticket(settings.tickets_path, state["query"], "high", source="escalation-gate")
        ok = "error" not in ticket
        TOOL_CALLS.labels("create_ticket", "ok" if ok else "error").inc()
        # even if the helpdesk is down the customer is told a person will help; ops see the error metric
        answer = HANDOFF_MESSAGE.format(ticket=ticket["ticket_id"]) if ok else HANDOFF_NO_TICKET
        return {"answer": answer, "source": "handoff", "ticket_id": ticket.get("ticket_id"),
                "tool_calls": [{"tool": "create_ticket", "args": {"priority": "high"}, "ok": ok}]}

    async def agent(state: AgentState, config) -> AgentState:
        settings = config["configurable"]["settings"]
        messages = state.get("messages") or [{"role": "system", "content": SYSTEM_PROMPT},
                                             {"role": "user", "content": state["query"]}]
        out_of_rounds = state.get("rounds", 0) >= settings.agent_max_tool_rounds
        try:
            with span("agent.llm", round=state.get("rounds", 0)):
                reply = await llm.complete(settings, messages, None if out_of_rounds else tools.SPECS)
        except llm.LLMUnavailable as e:
            log.info("agent falling back to extractive answer (%s)", e)
            return {"source": "extractive", "messages": messages}
        content = (reply.get("content") or "").strip()
        if reply.get("tool_calls") and not out_of_rounds:
            messages = messages + [{k: v for k, v in reply.items() if k in ("role", "content", "tool_calls")}]
            return {"messages": messages}
        if not content:
            # out of rounds but still asking for tools, or an empty reply (a reasoning model can spend
            # its whole token budget thinking): never send the customer a blank message
            log.info("agent got no usable answer (round %s); extractive fallback", state.get("rounds", 0))
            return {"source": "extractive", "messages": messages}
        messages = messages + [{"role": "assistant", "content": content}]
        return {"messages": messages, "answer": content, "source": "llm"}

    def after_agent(state: AgentState) -> str:
        if state.get("source") == "extractive":
            return "extractive"
        return END if state.get("answer") else "tools"

    def run_tools(state: AgentState, config) -> AgentState:
        model, settings = config["configurable"]["model"], config["configurable"]["settings"]
        calls, messages, ticket_id = list(state.get("tool_calls") or []), list(state["messages"]), None
        for call in messages[-1]["tool_calls"]:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            with span(f"tool.{name}"):
                result = tools.run(name, args, model, settings.tickets_path)
            ok = "error" not in result
            TOOL_CALLS.labels(name if name in tools.NAMES else "unknown", "ok" if ok else "error").inc()
            # order ids are fine to keep; free-text summaries may hold PII, so only their length is recorded
            safe_args = {k: (v if k in ("order_id", "priority") else f"<{len(str(v))} chars>") for k, v in args.items()}
            calls.append({"tool": name, "args": safe_args, "ok": ok})
            ticket_id = result.get("ticket_id") or ticket_id
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
        update: AgentState = {"messages": messages, "tool_calls": calls, "rounds": state.get("rounds", 0) + 1}
        if ticket_id:
            update["ticket_id"] = ticket_id
        return update

    def extractive(state: AgentState) -> AgentState:
        top = state["gate"]["top_matches"]
        text = top[0]["text"] if top else ""
        if state.get("ticket_id"):              # a ticket was opened before the LLM gave up: say so
            text = f"{text}\n\nI've also opened ticket {state['ticket_id']} for our support team."
        return {"answer": text, "source": "extractive"}

    g = StateGraph(AgentState)
    g.add_node("handoff", handoff)
    g.add_node("agent", agent)
    g.add_node("tools", run_tools)
    g.add_node("extractive", extractive)
    g.add_conditional_edges(START, route, {"handoff": "handoff", "agent": "agent"})
    g.add_conditional_edges("agent", after_agent, {"tools": "tools", "extractive": "extractive", END: END})
    g.add_edge("tools", "agent")
    g.add_edge("handoff", END)
    g.add_edge("extractive", END)
    return g.compile()


async def answer(graph, model, settings, query: str, gate: dict) -> AgentState:
    """Run one conversation turn. `gate` is the escalation model's result for `query`."""
    # each tool round = 2 graph steps (agent + tools); leave room for route/final steps
    limit = 2 * settings.agent_max_tool_rounds + 6
    return await graph.ainvoke({"query": query, "gate": gate, "tool_calls": [], "rounds": 0},
                               config={"configurable": {"model": model, "settings": settings},
                                       "recursion_limit": limit})
