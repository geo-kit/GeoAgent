"""The original four GeoView tools, kept outside computational workflows."""

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from GeoAgent.configuration import get_message_text, load_configured_model
from GeoAgent.prompts import SYSTEM_PROMPT
from GeoAgent.tools import TOOLS
from GeoAgent.workflows.conversation import ConversationState, format_model_context


def build_basic_actions_graph():
    tool_node = ToolNode(TOOLS, handle_tool_errors=True)

    def invoke(state, config, tools):
        messages = [
            SystemMessage(
                content=f"{SYSTEM_PROMPT}\n\n{format_model_context(state.runtime_context)}"
            ),
            *state.messages,
        ]
        if not tools:
            messages.append(
                SystemMessage(
                    content=(
                        "Answer the last user request using the available facts. "
                        "Use the user's language and plain text: no Markdown, "
                        "backticks, bold, or headings. Do not guess what "
                        "subdirectories contain. Do not request another action."
                    )
                )
            )
        response = load_configured_model(config, tools).invoke(messages, config)
        empty = not response.tool_calls and not get_message_text(response).strip()
        if tools and empty:
            # Some local models finish a tool exchange without producing text.
            return invoke(state, config, ())
        if empty or (not tools and (response.tool_calls or response.invalid_tool_calls)):
            raise RuntimeError(
                "The model did not return a valid text response. GeoView actions were not retried."
            )
        return {"messages": [response]}

    def agent(state: ConversationState, config: RunnableConfig):
        return invoke(state, config, TOOLS)

    def respond(state: ConversationState, config: RunnableConfig):
        return invoke(state, config, ())

    def dispatch(state: ConversationState, config: RunnableConfig):
        calls = state.messages[-1].tool_calls
        if len(calls) != 1:
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content="Not executed: request one GeoView action at a time.",
                            tool_call_id=call["id"],
                            status="error",
                        )
                        for call in calls
                    ]
                },
                goto="respond",
            )
        result = tool_node.invoke(state, config)
        failed = any(message.status == "error" for message in result["messages"])
        # A published command is asynchronous; wait for a fresh GeoView snapshot.
        target = (
            "agent" if calls[0]["name"] == "find_reservoir_models" and not failed else "respond"
        )
        return Command(update=result, goto=target)

    graph = StateGraph(ConversationState)
    graph.add_node("agent", agent)
    graph.add_node("tools", dispatch, destinations=("agent", "respond"))
    graph.add_node("respond", respond)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent", lambda state: "tools" if state.messages[-1].tool_calls else END
    )
    graph.add_edge("respond", END)
    return graph.compile(name="GeoViewActions")
