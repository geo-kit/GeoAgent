"""Production composition root for GeoAgent's conversational workflows."""

from __future__ import annotations

from GeoAgent.workflows.basic_actions import build_basic_actions_graph
from GeoAgent.workflows.conversation import (
    WorkflowCard,
    WorkflowDefinition,
    build_conversation_graph,
)
from GeoAgent.workflows.entry_agent import build_entry_agent
from GeoAgent.workflows.reservoir_forecast import (
    WORKFLOW_ID as FORECAST_WORKFLOW_ID,
)
from GeoAgent.workflows.reservoir_forecast import build_reservoir_forecast_graph
from GeoAgent.workflows.reservoir_optimization import (
    WORKFLOW_ID as OPTIMIZATION_WORKFLOW_ID,
)
from GeoAgent.workflows.reservoir_optimization import build_reservoir_optimization_graph


def build_production_graph():
    forecast = WorkflowDefinition(
        card=WorkflowCard(
            id=FORECAST_WORKFLOW_ID,
            title="Reservoir forecast",
            purpose=(
                "Prepare and run a reservoir forecast for a user-selected "
                "horizon, continuing the final scheduled well controls or "
                "applying requested well-control changes after preview and "
                "confirmation."
            ),
        ),
        graph=build_reservoir_forecast_graph(),
    )
    workflows = (
        forecast,
        WorkflowDefinition(
            card=WorkflowCard(
                id=OPTIMIZATION_WORKFLOW_ID,
                title="Reservoir optimization",
                purpose=(
                    "Search for better reservoir well controls. Compares "
                    "constant BHP targets for one producer to increase cumulative "
                    "oil for the field or that well, or optimizes monthly BHP, injection rates and "
                    "oil production rates for cumulative oil or discounted NPV after confirmation."
                ),
            ),
            graph=build_reservoir_optimization_graph(),
        ),
    )
    graph = build_conversation_graph(
        build_entry_agent(workflows),
        workflows,
        build_basic_actions_graph(),
    )
    return graph
