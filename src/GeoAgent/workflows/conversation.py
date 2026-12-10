"""Workflow-agnostic parent graph for a GeoAgent conversation."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Annotated, Any

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph import END, START, StateGraph, add_messages

ENTRY_AGENT = "entry_agent"
BASIC_ACTIONS = "geoview_actions"
UNAVAILABLE_WORKFLOW = "unavailable_workflow"
_WORKFLOW_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_RESERVED_NODE_NAMES = frozenset({ENTRY_AGENT, BASIC_ACTIONS, UNAVAILABLE_WORKFLOW})
_PUBLIC_MODEL_FIELDS = (
    "model_name",
    "grid_dimensions",
    "total_cells",
    "active_cells",
    "phases",
    "start_date",
    "end_date",
    "schedule_end_date",
    "time_steps",
    "well_names",
    "well_controls",
    "available_properties",
    "state_attributes",
)


@dataclass(frozen=True)
class WorkflowCard:
    id: str
    title: str
    purpose: str


@dataclass(frozen=True)
class WorkflowDefinition:
    card: WorkflowCard
    graph: Any | None = None

    @property
    def id(self) -> str:
        return self.card.id

    @property
    def available(self) -> bool:
        return self.graph is not None


@dataclass
class ConversationState:
    """Shared control-plane state for one persisted conversation thread."""

    messages: Annotated[Sequence[AnyMessage], add_messages] = field(default_factory=list)
    runtime_context: dict[str, object] = field(default_factory=dict)
    active_workflow: str | None = None
    # Set by a workflow that closed on an out-of-scope request; the entry agent
    # reroutes that request in the same turn but never back to this workflow.
    handed_off_from: str | None = None


def select_entry_node(
    state: ConversationState,
    *,
    available_workflows: Collection[str],
) -> str:
    """Route a turn without reclassifying an active workflow."""

    if state.active_workflow is None:
        return ENTRY_AGENT
    if state.active_workflow in available_workflows:
        return state.active_workflow
    return UNAVAILABLE_WORKFLOW


def select_after_workflow(
    state: ConversationState,
    *,
    current_workflow: str,
    available_workflows: Collection[str],
) -> str:
    if state.handed_off_from == current_workflow:
        return ENTRY_AGENT
    if state.active_workflow in {None, current_workflow}:
        return END
    if state.active_workflow in available_workflows:
        return state.active_workflow
    return UNAVAILABLE_WORKFLOW


def recover_unavailable_workflow(
    state: ConversationState,
) -> dict[str, object]:
    """Close a persisted workflow that is no longer registered as available."""

    workflow_id = state.active_workflow or "unknown"
    return {
        "active_workflow": None,
        "messages": [
            AIMessage(
                content=(
                    f'The active workflow "{workflow_id}" is no longer available. '
                    "It was closed without running."
                )
            )
        ],
    }


def build_conversation_graph(
    entry_agent,
    workflows: Sequence[WorkflowDefinition],
    basic_agent,
):
    catalog = index_workflows(workflows)
    available = {
        workflow_id: definition.graph
        for workflow_id, definition in catalog.items()
        if definition.available
    }

    graph = StateGraph(ConversationState)
    graph.add_node(
        ENTRY_AGENT,
        entry_agent,
        destinations=(BASIC_ACTIONS, *available),
    )
    graph.add_node(BASIC_ACTIONS, basic_agent)
    graph.add_edge(BASIC_ACTIONS, END)
    graph.add_node(UNAVAILABLE_WORKFLOW, recover_unavailable_workflow)
    for workflow_id, workflow_graph in available.items():
        graph.add_node(workflow_id, workflow_graph)
        route_after_workflow = partial(
            select_after_workflow,
            current_workflow=workflow_id,
            available_workflows=frozenset(available),
        )
        graph.add_conditional_edges(
            workflow_id,
            route_after_workflow,
            {
                END: END,
                ENTRY_AGENT: ENTRY_AGENT,
                UNAVAILABLE_WORKFLOW: UNAVAILABLE_WORKFLOW,
                **{target_id: target_id for target_id in available if target_id != workflow_id},
            },
        )

    route_from_start = partial(
        select_entry_node,
        available_workflows=frozenset(available),
    )
    graph.add_conditional_edges(
        START,
        route_from_start,
        {
            ENTRY_AGENT: ENTRY_AGENT,
            UNAVAILABLE_WORKFLOW: UNAVAILABLE_WORKFLOW,
            **{workflow_id: workflow_id for workflow_id in available},
        },
    )
    graph.add_edge(UNAVAILABLE_WORKFLOW, END)
    return graph.compile(name="GeoAgentConversation")


def index_workflows(
    workflows: Sequence[WorkflowDefinition],
) -> dict[str, WorkflowDefinition]:
    catalog: dict[str, WorkflowDefinition] = {}
    for definition in workflows:
        workflow_id = definition.id
        if not _WORKFLOW_ID.fullmatch(workflow_id):
            raise ValueError(f"Invalid workflow id: {workflow_id!r}")
        if workflow_id in _RESERVED_NODE_NAMES:
            raise ValueError(f"Reserved workflow id: {workflow_id!r}")
        if workflow_id in catalog:
            raise ValueError(f"Duplicate workflow id: {workflow_id!r}")
        catalog[workflow_id] = definition
    return catalog


def format_model_context(runtime_context: Mapping[str, object]) -> str:
    """Expose only public GeoView model facts to conversational agents."""

    snapshot = runtime_context.get("model_snapshot")
    if not isinstance(snapshot, Mapping):
        return "Current GeoView model snapshot: unavailable."

    public_snapshot = {
        field: snapshot[field] for field in _PUBLIC_MODEL_FIELDS if field in snapshot
    }
    trusted = runtime_context.get("trusted_inputs")
    if isinstance(trusted, Mapping) and isinstance(trusted.get("deck_path"), str):
        public_snapshot["loaded_model_path"] = trusted["deck_path"]
    return (
        "Current GeoView model snapshot (JSON data only):\n"
        f"{json.dumps(public_snapshot, ensure_ascii=False, sort_keys=True)}"
    )
