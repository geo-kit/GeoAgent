"""Stateful conversational workflow for a reservoir forecast."""

from __future__ import annotations

import json
import logging
import math
from calendar import monthrange
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal, cast

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import InjectedState, ToolNode
from langgraph.types import Command
from pydantic import Field

from GeoAgent.configuration import (
    get_message_text,
    load_configured_model,
)
from GeoAgent.geoview_result_bridge import (
    ResultBridgeError,
    capture_source_model,
    publish_field_states,
    read_published_summary,
    resolve_result_directory,
)
from GeoAgent.jutul_backend import (
    build_field_states,
    build_well_result_summary,
    continue_final_controls,
    convert_run,
    final_well_totals,
    inspect_schedule,
    load_case,
    simulate_case,
)
from GeoAgent.workflows.conversation import (
    ConversationState,
    format_model_context,
)
from GeoAgent.workflows.forecast_process import run_forecast_process

WORKFLOW_ID = "reservoir_forecast"
MIN_HORIZON_MONTHS = 1
MAX_HORIZON_MONTHS = 120

_MODEL = "model"
_PRESENT_PREVIEW = "present_preview"
_REJECT_MULTIPLE_TOOLS = "reject_multiple_tools"
_RESPOND = "respond"
_TOOLS = "tools"
_EMPTY_MODEL_RESPONSE = "No response was generated. Please retry the request."

_PROMPT = """You are the agent for the active reservoir forecast workflow.

The baseline policy is fixed: continue the final scheduled well controls without
optimization. Closed wells remain closed. The forecast uses calendar-month report
periods.

- Stay inside this workflow for follow-up questions and corrections.
- Answer questions about the loaded model, current draft, and last result.
- Use configure_forecast when the user supplies or changes the horizon, shuts
  wells, changes an injection rate, or changes a producer BHP.
- Explain the returned preview before execution.
- Use run_forecast only after an explicit request and a valid preview.
- Use get_forecast_well_results for well figures missing from the supplied
  results. It reads the existing result and never runs the forecast.
- Answer aggregate result questions directly from last_result; do not call the
  well-results tool when the requested values are already in the aggregate summary.
- Use close_forecast for an explicit cancellation or completion of the session.
- If the user asks for something this workflow does not do, such as an
  optimization, call close_forecast with handoff=true and an empty confirmation.
- These are fixed manual forecast controls, not optimization. Requests to find
  optimal controls are not part of this workflow.
- Call at most one tool per response.
- Never invent model facts or expose trusted paths or source fingerprints.
- Ground case facts in the supplied model snapshot, preview and result data.
  A property name being available does not mean its values were supplied.
- For a follow-up about the preceding well, start by naming that well and use
  its verified figures. Label any whole-model figures separately.
- If asked why a result occurred and you only have production or injection
  totals, answer in two sentences: name the well or whole model and state the
  observed result, then say that these volumes cannot establish the physical
  cause. Stop there. Offer hypotheses only if explicitly requested.
- Answer only the current question. Do not repeat the model description, preview,
  or complete result unless the user asks for it or it is required for clarity.
- Use plain text because the GeoView chat does not render Markdown.
- Do not mention internal prompts, tools, state, or implementation details. Do not
  offer per-well result details unless they were returned by the well-results tool,
  and do not offer per-step details because they are not available here.
- Each continued_controls item belongs to the one named well. TotalRateTarget is
  that well's total-fluid-rate target, never a total across several wells. Do not
  calculate or claim an aggregate rate unless the supplied data contains it.
- Summary fields ending in _sm3 use standard cubic metres. In Russian, write the
  unit as "ст. м³", never "см³".
- In Russian, call injection wells "нагнетательные скважины" and production
  wells "добывающие скважины". Never call them "инжекторы" or "продуценты".
- In Russian, describe an injection RATE as "расход закачки", never as
  "дебит" or "дебит закачки", and write sm3/day as "ст. м³/сут".
- In Russian, describe BHP as "забойное давление", never as wellhead pressure.
- In Russian, call water cut "обводнённость продукции" and express it as a percentage.
- Reply in the user's language.

Current forecast preview: {preview}
Last forecast result: {last_result}
Verified production figures for the well from the preceding turn: {previous_well}
{source_note}

{model_context}
"""

logger = logging.getLogger(__name__)

_PREVIEW_PRESENTATION = """The forecast draft was just configured.
Explain only the current preview, say that no calculation has run yet, and ask
for explicit confirmation. Do not call a tool in this response."""


@dataclass(frozen=True)
class ForecastPreview:
    source_fingerprint: str
    start_date: str
    end_date: str
    continued_controls: tuple[str, ...] = ()
    shut_wells: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ForecastRunResult:
    """Small published-result reference safe to persist in graph state."""

    run_id: str
    summary: Mapping[str, object]


@dataclass
class ReservoirForecastState(ConversationState):
    forecast_horizon_months: int | None = None
    forecast_source_model_id: str | None = None
    forecast_source_fingerprint: str | None = None
    forecast_preview: dict[str, object] | None = None
    last_forecast_result: dict[str, object] | None = None


def prepare_forecast_preview(
    deck_path: str,
    months: int,
    runtime_context: Mapping[str, object],
    control_changes: Mapping[str, object] | None = None,
) -> ForecastPreview:
    """Prepare a calendar-month draft from GeoView's loaded model snapshot."""
    if not MIN_HORIZON_MONTHS <= months <= MAX_HORIZON_MONTHS:
        raise ValueError("Forecast horizon is outside the supported range")
    source = capture_source_model(deck_path)
    snapshot = _model_snapshot(runtime_context)
    changes = control_changes or {
        "shut_wells": [],
        "injector_rates_sm3_per_day": {},
        "producer_bhp_bar": {},
    }
    forecast_start = _snapshot_end_date(snapshot)
    continued_controls, shut_wells, warnings = _snapshot_well_controls(
        snapshot,
        changes,
    )
    forecast_end = _add_calendar_months(forecast_start, months)
    return ForecastPreview(
        source_fingerprint=source.sha256,
        start_date=forecast_start.date().isoformat(),
        end_date=forecast_end.date().isoformat(),
        continued_controls=continued_controls,
        shut_wells=shut_wells,
        warnings=warnings,
    )


def execute_forecast(
    deck_path: str,
    months: int,
    source_fingerprint: str,
    control_changes: Mapping[str, object] | None = None,
) -> ForecastRunResult:
    if not MIN_HORIZON_MONTHS <= months <= MAX_HORIZON_MONTHS:
        raise ValueError("Forecast horizon is outside the supported range")
    source = capture_source_model(deck_path)
    if source.sha256 != source_fingerprint:
        raise ValueError("Reservoir model changed after forecast configuration")

    case = load_case(source.path)
    schedule = inspect_schedule(case)
    changes = control_changes or {}
    shut_wells = changes.get("shut_wells", ())
    injector_rates = changes.get("injector_rates_sm3_per_day", {})
    producer_bhp = changes.get("producer_bhp_bar", {})
    period_ends = _calendar_period_ends(schedule.end_date, months)
    period_starts = (schedule.end_date, *period_ends[:-1])
    report_steps = tuple(
        (end - start).total_seconds() for start, end in zip(period_starts, period_ends, strict=True)
    )

    history = simulate_case(case)
    forecast = continue_final_controls(
        history,
        report_steps,
        shut_wells=shut_wells,
        injector_rates_sm3_per_day=injector_rates,
        producer_bhp_bar=producer_bhp,
    )
    converted = convert_run(forecast)
    field_states = build_field_states(
        forecast,
        converted,
        start_date=schedule.end_date,
    )
    totals = final_well_totals(
        converted,
        ("WOPT", "WWPT", "WWIT", "WGPT", "WGIT"),
    )
    liquid_production = totals["WOPT"] + totals["WWPT"]
    final_shut_wells = sorted(set(schedule.shut_wells) | set(shut_wells))
    newly_shut_wells = set(shut_wells) - set(schedule.shut_wells)
    summary = {
        "horizon_months": months,
        "start_date": schedule.end_date.date().isoformat(),
        "end_date": period_ends[-1].date().isoformat(),
        "report_steps": months,
        "active_wells": max(
            0,
            len(schedule.continued_controls) - len(newly_shut_wells),
        ),
        "shut_wells": final_shut_wells,
        "cumulative_oil_production_sm3": totals["WOPT"],
        "cumulative_water_production_sm3": totals["WWPT"],
        "cumulative_water_injection_sm3": totals["WWIT"],
        "cumulative_gas_production_sm3": totals["WGPT"],
        "cumulative_gas_injection_sm3": totals["WGIT"],
        "cumulative_water_cut": _safe_ratio(totals["WWPT"], liquid_production),
    }
    published_summary = {
        **summary,
        "wells": build_well_result_summary(converted),
    }
    published = publish_field_states(
        result_directory=resolve_result_directory(),
        workflow_id=WORKFLOW_ID,
        source_model=source,
        states=field_states,
        summary=published_summary,
    )
    return ForecastRunResult(run_id=published.run_id, summary=summary)


def read_forecast_result_summary(
    run_id: str,
    source_fingerprint: str,
) -> Mapping[str, object]:
    """Read the published summary bound to the active forecast result."""
    return read_published_summary(
        result_directory=resolve_result_directory(),
        run_id=run_id,
        expected_workflow_id=WORKFLOW_ID,
        expected_source_fingerprint=source_fingerprint,
    )


def build_reservoir_forecast_graph():
    tools = _forecast_tools()
    tools_by_name = {tool.name: tool for tool in tools}
    tool_node = ToolNode(list(tools))

    def invoke_model(
        state: ReservoirForecastState,
        config: RunnableConfig,
        available_tools: tuple[BaseTool, ...],
        extra_instruction: str | None = None,
    ) -> dict[str, object]:
        source_model_id = _source_model_id(state.runtime_context)
        source_changed = (
            state.forecast_source_model_id is not None
            and source_model_id != state.forecast_source_model_id
        )
        preview = None if source_changed else state.forecast_preview
        last_result = None if source_changed else state.last_forecast_result
        source_note = (
            "The loaded model changed; the forecast draft and result were discarded."
            if source_changed
            else "The loaded model has not changed during this forecast session."
        )
        prompt = _PROMPT.format(
            preview=_format_state_value(preview),
            last_result=_format_state_value(last_result),
            previous_well=_format_state_value(
                _previous_well_production(state.messages, last_result)
            ),
            source_note=source_note,
            model_context=format_model_context(state.runtime_context),
        )
        if extra_instruction:
            prompt = f"{prompt}\n\n{extra_instruction}"
        response = load_configured_model(config, available_tools).invoke(
            [SystemMessage(content=prompt), *_messages_for_model(state.messages)],
            config,
        )
        if not isinstance(response, AIMessage):
            raise TypeError(f"Forecast model must return AIMessage, got {type(response).__name__}")
        if not isinstance(response.content, str):
            response = cast(
                AIMessage,
                response.model_copy(update={"content": get_message_text(response)}),
            )
        if not available_tools and (response.tool_calls or response.invalid_tool_calls):
            response = AIMessage(content=_EMPTY_MODEL_RESPONSE)
        elif not response.tool_calls and not response.content.strip():
            response = cast(
                AIMessage,
                response.model_copy(update={"content": _EMPTY_MODEL_RESPONSE}),
            )

        update: dict[str, object] = {"messages": [response]}
        if source_changed:
            update.update(_cleared_forecast_state())
        return update

    def call_model(
        state: ReservoirForecastState,
        config: RunnableConfig,
    ) -> dict[str, object]:
        source_changed = (
            state.forecast_source_model_id is not None
            and _source_model_id(state.runtime_context) != state.forecast_source_model_id
        )
        if source_changed or state.forecast_preview is None:
            names = ("configure_forecast", "close_forecast")
        elif state.last_forecast_result is None:
            names = ("configure_forecast", "run_forecast", "close_forecast")
        else:
            names = (
                "configure_forecast",
                "get_forecast_well_results",
                "close_forecast",
            )
        return invoke_model(
            state,
            config,
            tuple(tools_by_name[name] for name in names),
        )

    def present_preview(
        state: ReservoirForecastState,
        config: RunnableConfig,
    ) -> dict[str, object]:
        return invoke_model(
            state,
            config,
            (),
            extra_instruction=_PREVIEW_PRESENTATION,
        )

    def respond(
        state: ReservoirForecastState,
        config: RunnableConfig,
    ) -> dict[str, object]:
        return invoke_model(state, config, ())

    def reject_multiple_tools(state: ReservoirForecastState) -> Command:
        message = cast(AIMessage, state.messages[-1])
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=(
                            "Not executed: only one forecast action is allowed "
                            "per user message. Ask the user to choose one action."
                        ),
                        tool_call_id=call["id"],
                    )
                    for call in message.tool_calls
                ]
            },
            goto=_RESPOND,
        )

    def run_tool(
        state: ReservoirForecastState,
        config: RunnableConfig,
    ) -> object:
        result = tool_node.invoke(state, config)
        if isinstance(result, Mapping) and any(
            isinstance(message, ToolMessage) and message.status == "error"
            for message in result.get("messages", ())
        ):
            return Command(update=result, goto=_RESPOND)
        return result

    def route_after_model(
        state: ReservoirForecastState,
    ) -> Literal["tools", "multiple_tools", "end"]:
        last_message = state.messages[-1]
        if isinstance(last_message, AIMessage) and len(last_message.tool_calls) > 1:
            return "multiple_tools"
        if isinstance(last_message, AIMessage) and len(last_message.tool_calls) == 1:
            return "tools"
        return "end"

    graph = StateGraph(ReservoirForecastState)
    graph.add_node(_MODEL, call_model)
    graph.add_node(_PRESENT_PREVIEW, present_preview)
    graph.add_node(
        _REJECT_MULTIPLE_TOOLS,
        reject_multiple_tools,
        destinations=(_RESPOND,),
    )
    graph.add_node(_RESPOND, respond)
    graph.add_node(
        _TOOLS,
        run_tool,
        destinations=(_RESPOND, _PRESENT_PREVIEW, END),
    )
    graph.add_edge(START, _MODEL)
    graph.add_edge(_PRESENT_PREVIEW, END)
    graph.add_edge(_RESPOND, END)
    graph.add_conditional_edges(
        _MODEL,
        route_after_model,
        {
            "tools": _TOOLS,
            "multiple_tools": _REJECT_MULTIPLE_TOOLS,
            "end": END,
        },
    )
    return graph.compile(checkpointer=True, name="ReservoirForecast")


def _forecast_tools() -> tuple[BaseTool, ...]:
    @tool(
        "configure_forecast",
        description=(
            "Configure or replace the forecast horizon and optional fixed control "
            "changes, then inspect the draft before execution. Positive rates use "
            "standard cubic metres per day and producer BHP uses bar."
        ),
    )
    def configure_forecast(
        months: Annotated[
            int,
            Field(
                ge=MIN_HORIZON_MONTHS,
                le=MAX_HORIZON_MONTHS,
                description="Forecast horizon in calendar months.",
            ),
        ],
        state: Annotated[ReservoirForecastState, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
        shut_wells: Annotated[
            list[str] | dict[str, bool] | str | None,
            Field(description=('Wells to shut, as ["PROD1"] or {"PROD1": true}.')),
        ] = None,
        injector_rates_sm3_per_day: Annotated[
            dict[str, float] | None,
            Field(description='Injector rates, for example {"INJECT1": 70.0}.'),
        ] = None,
        producer_bhp_bar: Annotated[
            dict[str, float] | None,
            Field(description='Producer BHP targets, for example {"PROD1": 395.0}.'),
        ] = None,
    ) -> Command:
        runtime_context = _state_runtime_context(state)
        deck_path = _trusted_deck_path(runtime_context)
        if deck_path is None:
            return _tool_error(
                tool_call_id,
                "No trusted reservoir model is loaded. Load a model first.",
            )
        if isinstance(shut_wells, str):
            shut_wells = [shut_wells.strip().strip('"')]
        elif isinstance(shut_wells, dict):
            shut_wells = [well for well, should_shut in shut_wells.items() if should_shut]
        try:
            control_changes = _normalize_control_changes(
                _model_snapshot(runtime_context),
                {
                    "shut_wells": shut_wells or [],
                    "injector_rates_sm3_per_day": (injector_rates_sm3_per_day or {}),
                    "producer_bhp_bar": producer_bhp_bar or {},
                },
            )
            preview = prepare_forecast_preview(
                deck_path,
                months,
                runtime_context,
                control_changes,
            )
        except Exception:
            logger.exception("Forecast preview failed")
            return _tool_error(
                tool_call_id,
                "The forecast preview could not be prepared.",
            )

        safe_preview = {
            "horizon_months": months,
            "start_date": preview.start_date,
            "end_date": preview.end_date,
            "continued_controls": list(preview.continued_controls),
            "shut_wells": list(preview.shut_wells),
            "warnings": list(preview.warnings),
            "control_changes": control_changes,
        }
        return Command(
            update={
                "forecast_horizon_months": months,
                "forecast_source_model_id": _source_model_id(runtime_context),
                "forecast_source_fingerprint": preview.source_fingerprint,
                "forecast_preview": safe_preview,
                "last_forecast_result": None,
                "messages": [
                    ToolMessage(
                        content=json.dumps(
                            {"status": "configured", "preview": safe_preview},
                            ensure_ascii=False,
                        ),
                        tool_call_id=tool_call_id,
                    )
                ],
            },
            goto=_PRESENT_PREVIEW,
        )

    @tool(
        "run_forecast",
        description="Run the configured forecast after an explicit user request.",
    )
    def run_forecast(
        state: Annotated[ReservoirForecastState, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        runtime_context = _state_runtime_context(state)
        deck_path = _trusted_deck_path(runtime_context)
        horizon = state.forecast_horizon_months
        fingerprint = state.forecast_source_fingerprint
        preview = state.forecast_preview
        control_changes = preview.get("control_changes") if isinstance(preview, Mapping) else None
        configured_model_id = state.forecast_source_model_id
        if (
            deck_path is None
            or not isinstance(horizon, int)
            or not isinstance(fingerprint, str)
            or not isinstance(control_changes, Mapping)
        ):
            return _tool_error(
                tool_call_id,
                "Configure and review the forecast before running it.",
            )
        if configured_model_id != _source_model_id(runtime_context):
            return _tool_error(
                tool_call_id,
                "The loaded model changed. Configure the forecast again.",
            )
        try:
            result = run_forecast_process(deck_path, horizon, fingerprint, control_changes)
            stored_result = {
                "run_id": result.run_id,
                "summary": dict(result.summary),
            }
        except Exception:
            logger.exception("Forecast execution failed")
            return _tool_error(
                tool_call_id,
                "The forecast could not be completed. You can retry or close it.",
            )
        return Command(
            update={
                "last_forecast_result": stored_result,
                "messages": [
                    ToolMessage(
                        content=json.dumps(
                            {"status": "completed", **stored_result},
                            ensure_ascii=False,
                        ),
                        tool_call_id=tool_call_id,
                    )
                ],
            },
            goto=_RESPOND,
        )

    @tool(
        "get_forecast_well_results",
        description=(
            "Return compact numeric results for selected wells from the completed "
            "forecast without rerunning it."
        ),
    )
    def get_forecast_well_results(
        wells: Annotated[list[str], Field(min_length=1)],
        state: Annotated[ReservoirForecastState, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        last_result = state.last_forecast_result
        fingerprint = state.forecast_source_fingerprint
        if not isinstance(last_result, Mapping) or not isinstance(fingerprint, str):
            return _tool_error(
                tool_call_id,
                "No completed forecast result is available.",
            )
        run_id = last_result.get("run_id")
        if not isinstance(run_id, str):
            return _tool_error(
                tool_call_id,
                "The completed forecast has no valid result reference.",
            )

        try:
            published_summary = read_forecast_result_summary(run_id, fingerprint)
            published_wells = published_summary.get("wells")
            if not isinstance(published_wells, Mapping):
                raise ValueError("Published result has no per-well summary")
        except (ResultBridgeError, TypeError, ValueError):
            logger.exception("Forecast well-result query failed")
            return _tool_error(
                tool_call_id,
                "Detailed well results could not be read.",
            )

        available = {
            str(name).casefold(): (str(name), values)
            for name, values in published_wells.items()
            if isinstance(values, Mapping)
        }
        selected: dict[str, object] = {}
        unknown: list[str] = []
        for requested_name in wells:
            name = requested_name.strip()
            match = available.get(name.casefold())
            if match is None:
                unknown.append(name or "<empty>")
                continue
            canonical_name, values = match
            selected.setdefault(canonical_name, dict(values))
        if unknown:
            return _tool_error(
                tool_call_id,
                f"Unknown wells in this result: {', '.join(unknown)}.",
            )

        response = {
            "status": "ok",
            "run_id": run_id,
            "period": {
                "start_date": published_summary.get("start_date"),
                "end_date": published_summary.get("end_date"),
            },
            "wells": selected,
        }
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=json.dumps(response, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                    )
                ]
            },
            goto=_RESPOND,
        )

    @tool(
        "close_forecast",
        description=(
            "Close or cancel the forecast session. Provide a short confirmation "
            "in the user's language, or set handoff for a request outside this "
            "workflow."
        ),
    )
    def close_forecast(
        confirmation: Annotated[str, Field(max_length=200)],
        tool_call_id: Annotated[str, InjectedToolCallId],
        handoff: bool = False,
    ) -> Command:
        messages: list[AnyMessage] = [
            ToolMessage(content="Forecast workflow closed.", tool_call_id=tool_call_id)
        ]
        if not handoff:
            messages.append(AIMessage(content=confirmation or "Forecast closed."))
        return Command(
            update={
                **_cleared_forecast_state(),
                "active_workflow": None,
                "handed_off_from": WORKFLOW_ID if handoff else None,
                "messages": messages,
            },
            goto=END,
        )

    return (
        configure_forecast,
        run_forecast,
        get_forecast_well_results,
        close_forecast,
    )


def _tool_error(tool_call_id: str, message: str) -> Command:
    return Command(
        update={"messages": [ToolMessage(content=message, tool_call_id=tool_call_id)]},
        goto=_RESPOND,
    )


def _cleared_forecast_state() -> dict[str, object]:
    return {
        "forecast_horizon_months": None,
        "forecast_source_model_id": None,
        "forecast_source_fingerprint": None,
        "forecast_preview": None,
        "last_forecast_result": None,
    }


def _state_runtime_context(
    state: ReservoirForecastState,
) -> Mapping[str, object]:
    return state.runtime_context


def _source_model_id(runtime_context: Mapping[str, object]) -> str | None:
    try:
        snapshot = _model_snapshot(runtime_context)
    except ValueError:
        return None
    source_model_id = snapshot.get("source_model_id")
    return source_model_id if isinstance(source_model_id, str) else None


def _model_snapshot(
    runtime_context: Mapping[str, object],
) -> Mapping[str, object]:
    snapshot = runtime_context.get("model_snapshot")
    if not isinstance(snapshot, Mapping):
        raise ValueError("GeoView model snapshot is unavailable")
    return snapshot


def _snapshot_end_date(snapshot: Mapping[str, object]) -> datetime:
    value = snapshot.get("schedule_end_date")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("GeoView model snapshot has no schedule end date")
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("GeoView model snapshot has an invalid end date") from exc


def _snapshot_well_controls(
    snapshot: Mapping[str, object],
    control_changes: Mapping[str, object],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    values = snapshot.get("well_controls")
    if not isinstance(values, list) or not values:
        raise ValueError("GeoView model snapshot has no final well controls")

    active: list[str] = []
    shut: list[str] = []
    warnings: list[str] = []
    requested_shut = set(control_changes["shut_wells"])
    injector_rates = control_changes["injector_rates_sm3_per_day"]
    producer_bhp = control_changes["producer_bhp_bar"]
    for item in values:
        if not isinstance(item, Mapping):
            continue
        well = item.get("well")
        if not isinstance(well, str) or not well.strip():
            continue
        well = well.strip()
        status = str(item.get("status") or "OPEN").upper()
        if well in requested_shut or status in {"SHUT", "STOP"}:
            shut.append(well)
            continue

        if well in injector_rates:
            active.append(f"{well}: RATE {injector_rates[well]:g} sm3/day")
            continue
        if well in producer_bhp:
            active.append(f"{well}: BHP {producer_bhp[well]:g} bar")
            continue

        control = item.get("control")
        value = item.get("value")
        unit = item.get("unit")
        if not isinstance(control, str) or not control:
            warnings.append(f"{well} has no explicit final control target.")
            active.append(well)
            continue
        target = control
        if isinstance(value, int | float) and not isinstance(value, bool):
            target += f" {value:g}"
        if isinstance(unit, str) and unit:
            target += f" {unit}"
        active.append(f"{well}: {target}")

    if not active:
        warnings.append("No active final well controls are available to continue.")
    return tuple(sorted(active)), tuple(sorted(shut)), tuple(sorted(warnings))


def _normalize_control_changes(
    snapshot: Mapping[str, object],
    control_changes: Mapping[str, object] | None,
) -> dict[str, object]:
    values = snapshot.get("well_controls")
    if not isinstance(values, list) or not values:
        raise ValueError("GeoView model snapshot has no final well controls")
    changes = control_changes or {}
    raw_shut = changes.get("shut_wells", ())
    raw_rates = changes.get("injector_rates_sm3_per_day", {})
    raw_bhp = changes.get("producer_bhp_bar", {})
    if (
        not isinstance(raw_shut, list | tuple)
        or not isinstance(raw_rates, Mapping)
        or not isinstance(raw_bhp, Mapping)
    ):
        raise ValueError("Forecast control changes are invalid")

    catalog: dict[str, tuple[str, str, str]] = {}
    for item in values:
        if not isinstance(item, Mapping):
            continue
        name = item.get("well")
        if not isinstance(name, str) or not name.strip():
            continue
        canonical = name.strip()
        catalog[canonical.casefold()] = (
            canonical,
            str(item.get("role") or "").casefold(),
            str(item.get("status") or "OPEN").upper(),
        )

    def resolve(raw_name: object) -> tuple[str, str, str]:
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("Well names must be non-empty strings")
        match = catalog.get(raw_name.strip().casefold())
        if match is None:
            raise ValueError(f"Unknown well: {raw_name.strip()}")
        return match

    shut_wells = sorted({resolve(name)[0] for name in raw_shut})

    def targets(
        raw_values: Mapping[object, object],
        *,
        expected_role: str,
        label: str,
    ) -> dict[str, float]:
        result: dict[str, float] = {}
        for raw_name, raw_value in raw_values.items():
            name, role, status = resolve(raw_name)
            if role != expected_role or status in {"SHUT", "STOP"}:
                raise ValueError(f"{name} cannot use {label}")
            if isinstance(raw_value, bool):
                raise ValueError(f"{label} must be a positive finite number")
            try:
                value = float(raw_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{label} must be a positive finite number") from exc
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be a positive finite number")
            result[name] = value
        return dict(sorted(result.items()))

    injector_rates = targets(
        raw_rates,
        expected_role="injection",
        label="injector rate",
    )
    producer_bhp = targets(
        raw_bhp,
        expected_role="production",
        label="producer BHP",
    )
    changed_names = [*shut_wells, *injector_rates, *producer_bhp]
    if len(set(changed_names)) != len(changed_names):
        raise ValueError("A well cannot have more than one forecast control change")
    return {
        "shut_wells": shut_wells,
        "injector_rates_sm3_per_day": injector_rates,
        "producer_bhp_bar": producer_bhp,
    }


def _trusted_deck_path(runtime_context: Mapping[str, object]) -> str | None:
    trusted_inputs = runtime_context.get("trusted_inputs")
    if not isinstance(trusted_inputs, Mapping):
        return None
    deck_path = trusted_inputs.get("deck_path")
    return deck_path if isinstance(deck_path, str) and deck_path.strip() else None


def _format_state_value(value: Mapping[str, object] | None) -> str:
    if value is None:
        return "not available"
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _previous_well_production(
    messages: Sequence[AnyMessage], last_result: Mapping[str, object] | None
) -> dict[str, object] | None:
    """Recover compact facts for a single well from the preceding turn."""
    if not last_result or not isinstance(run_id := last_result.get("run_id"), str):
        return None

    in_previous_turn = False
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            if in_previous_turn:
                break
            in_previous_turn = True
        if not in_previous_turn or not isinstance(message, ToolMessage):
            continue
        if message.name != "get_forecast_well_results" or message.status != "success":
            continue
        try:
            result = json.loads(get_message_text(message))
        except json.JSONDecodeError:
            return None
        if (
            not isinstance(result, dict)
            or result.get("status") != "ok"
            or result.get("run_id") != run_id
        ):
            return None
        wells = result.get("wells")
        if not isinstance(wells, dict) or len(wells) != 1:
            return None
        well, metrics = next(iter(wells.items()))
        if not isinstance(metrics, dict):
            return None
        fields = (
            "cumulative_oil_production_sm3",
            "cumulative_water_production_sm3",
            "cumulative_water_cut",
        )
        return {
            well: {
                field: value
                for field, value in metrics.items()
                if field in fields and isinstance(value, (int, float))
            }
        }
    return None


def _messages_for_model(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Keep recent dialogue plus the complete current tool turn."""
    current_turn_start = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], HumanMessage)
        ),
        len(messages),
    )
    prior_visible = [
        message
        for message in messages[:current_turn_start]
        if isinstance(message, (HumanMessage, AIMessage))
        and not (isinstance(message, AIMessage) and message.tool_calls)
        and get_message_text(message).strip()
    ]
    return [*prior_visible[-4:], *messages[current_turn_start:]]


def _add_calendar_months(value: datetime, months: int) -> datetime:
    month_index = value.year * 12 + value.month - 1 + months
    year, zero_based_month = divmod(month_index, 12)
    month = zero_based_month + 1
    day = min(value.day, monthrange(year, month)[1])
    return value.replace(year=year, month=month, day=day)


def _calendar_period_ends(start_date: datetime, months: int) -> tuple[datetime, ...]:
    return tuple(_add_calendar_months(start_date, offset) for offset in range(1, months + 1))


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator <= 0 else numerator / denominator
