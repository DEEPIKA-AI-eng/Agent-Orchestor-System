"""Non-LLM nodes: memory loading, human escalation, finishing, memory saving."""
from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from app.events import emit
from app.memory import vector_store


def _first_user_text(state: dict) -> str:
    first = state["messages"][0].content
    return first if isinstance(first, str) else str(first)


def load_memory_node(state: dict, config) -> dict:
    """Start of every run: pull relevant long-term memories into state."""
    context = ""
    try:
        hits = vector_store.search(_first_user_text(state), k=3)
        if hits:
            context = "Relevant knowledge from earlier tasks:\n" + "\n".join(f"- {h['text'][:400]}" for h in hits)
            emit(config, "memory", "recall", f"{len(hits)} memories loaded")
    except Exception as exc:
        emit(config, "memory", "error", f"recall skipped: {exc}")
    return {"memory_context": context, "steps": 0}


def human_node(state: dict, config) -> dict:
    """HUMAN-IN-THE-LOOP.

    `interrupt()` PAUSES the whole graph and saves it to Postgres. The process can even die.
    Later, `Command(resume=answer)` restarts this node and `interrupt()` returns `answer`.
    NOTE: on resume this function runs again from line 1, so do nothing before interrupt()
    that must not be repeated.
    """
    question = state.get("question_for_human") or "The agents need your input."
    last = state["messages"][-1].content if state.get("messages") else ""
    answer = interrupt({"question": question, "context": str(last)[:1000]})

    emit(config, "human", "answer", str(answer))
    return {
        "messages": [HumanMessage(content=f"[human reply] {answer}", name="human")],
        "human_feedback": str(answer),
    }


def finish_node(state: dict, config) -> dict:
    """Choose the final answer: the writer's draft (or, as a fallback, the last message)."""
    final = state.get("draft") or str(state["messages"][-1].content)
    emit(config, "system", "final", final)
    return {"final_answer": final}


def save_memory_node(state: dict, config) -> dict:
    """End of every run: store question + answer so FUTURE runs can recall it."""
    try:
        text = f"Question: {_first_user_text(state)}\nAnswer: {state.get('final_answer', '')[:1500]}"
        vector_store.remember(text)
        emit(config, "memory", "saved", "Stored this task in long-term memory")
    except Exception as exc:
        emit(config, "memory", "error", f"save skipped: {exc}")
    return {}
