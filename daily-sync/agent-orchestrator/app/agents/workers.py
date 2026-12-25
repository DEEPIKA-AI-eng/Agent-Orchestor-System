"""WORKERS: specialist agents. Each one is an LLM + a few tools + a role prompt."""
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from app.config import settings
from app.events import emit
from app.llm import get_llm
from app.tools import ANALYST_TOOLS, RESEARCH_TOOLS, WRITER_TOOLS


def text_of(message) -> str:
    """Anthropic returns content as a list of blocks, OpenAI as a string. Normalise to str."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def run_tool_agent(*, model_spec: str, system_prompt: str, tools: list,
                   messages: list, config, agent_name: str) -> str:
    """The classic tool-calling loop.

    1. Ask the LLM. 2. If it requests tools, run them and show it the results. 3. Repeat
    until it answers in plain text (or we hit the iteration budget).
    """
    base_llm = get_llm(model_spec)
    llm = base_llm.bind_tools(tools) if tools else base_llm
    tool_map = {t.name: t for t in tools}
    convo = [SystemMessage(content=system_prompt), *messages]

    for _ in range(settings.max_tool_iterations):
        ai = llm.invoke(convo)
        convo.append(ai)
        if not ai.tool_calls:
            return text_of(ai)
        for call in ai.tool_calls:
            emit(config, agent_name, "tool_call", f"{call['name']}({call['args']})")
            try:
                output = tool_map[call["name"]].invoke(call["args"])
            except Exception as exc:  # a broken tool must not kill the run
                output = f"Tool error: {exc}"
            emit(config, agent_name, "tool_result", str(output)[:500])
            convo.append(ToolMessage(content=str(output), tool_call_id=call["id"], name=call["name"]))

    # Budget exhausted: force a final plain answer.
    convo.append(HumanMessage(content="Tool budget used up. Give your best final report now, without tools."))
    return text_of(base_llm.invoke(convo))


def make_worker(name: str, role_prompt: str, tools: list, model_attr: str):
    """Factory: build a LangGraph node function for one specialist."""

    def node(state: dict, config) -> dict:
        instruction = state.get("instruction", "")
        emit(config, name, "start", instruction)

        system = role_prompt
        if state.get("memory_context"):
            system += f"\n\n{state['memory_context']}"

        task = HumanMessage(content=f"Supervisor's instruction to you ({name}): {instruction}")
        report = run_tool_agent(
            model_spec=getattr(settings, model_attr),
            system_prompt=system,
            tools=tools,
            messages=[*state["messages"], task],
            config=config,
            agent_name=name,
        )
        emit(config, name, "report", report)

        update = {"messages": [HumanMessage(content=f"[{name} report]\n{report}", name=name)]}
        if name == "writer":
            update["draft"] = report
        return update

    node.__name__ = f"{name}_node"
    return node


researcher_node = make_worker(
    "researcher",
    "You are the Researcher. Check long-term memory first, then search the web if needed. "
    "Report concrete facts with sources. Be concise and never invent facts.",
    RESEARCH_TOOLS, "worker_model",
)

analyst_node = make_worker(
    "analyst",
    "You are the Analyst. Do every calculation with the calculator tool, never in your head. "
    "Show the numbers you used and the result.",
    ANALYST_TOOLS, "worker_model",
)

writer_node = make_worker(
    "writer",
    "You are the Writer. Using the conversation and the agents' reports, write the final answer "
    "for the user: clear, well organised, honest about uncertainty. Output only the answer.",
    WRITER_TOOLS, "writer_model",
)
