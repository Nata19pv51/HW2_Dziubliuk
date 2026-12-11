import sqlite3
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from plan_execute import (
    PlanExecuteState,
    planner_node,
    replanner_node,
)
from knowledge import search_knowledge
from tools import (
    calculate_peptide_mz,
    digest_protein_sequence,
    parse_uniprot_accession,
    predict_peptide_properties,
    submit_ms_database_search,
)

SAFE_TOOLS = [
    parse_uniprot_accession,
    digest_protein_sequence,
    calculate_peptide_mz,
    predict_peptide_properties,
    search_knowledge,
]

RISKY_TOOLS = [submit_ms_database_search]
RISKY_TOOL_NAMES = {t.name for t in RISKY_TOOLS}

ALL_TOOLS = SAFE_TOOLS + RISKY_TOOLS
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}

llm_hitl = ChatOllama(model="gemma4:e2b", temperature=0).bind_tools(ALL_TOOLS)

# 2. Executor з interrupt()
def executor_with_hitl(state: PlanExecuteState) -> dict:
    """Executor із зупинкою через interrupt() перед ризиковим інструментом."""
    step_idx = state["current_step"]
    plan = state["plan"]
    
    if step_idx >= len(plan):
        return {"completed": True}
    
    current_step = plan[step_idx]
    print(f"\n[EXECUTOR-HITL] Крок {step_idx + 1}/{len(plan)}: {current_step}")
    
    response = llm_hitl.invoke(
        f"Виконай рівно один поточний крок плану: {current_step}\n"
        f"Попередні результати: {state['results']}"
    )
    
    if hasattr(response, "tool_calls") and response.tool_calls:
        tc = response.tool_calls[0]
        tool_name = tc["name"]
        tool_args = dict(tc["args"])
        
        if tool_name in RISKY_TOOL_NAMES:
            decision = interrupt({
                "action": tool_name,
                "args": tool_args,
                "message": (
                    f"Підтвердіть ризикову дію (Крок {step_idx + 1}):\n"
                    f"  Tool: {tool_name}\n"
                    f"  Параметри: {tool_args}\n"
                    f"  Варіанти відповіді: approve | reject | edit"
                ),
            })
            
            action_type = ""
            if isinstance(decision, dict):
                action_type = str(decision.get("action", "")).lower()
                if not action_type and "approved" in decision:
                    action_type = "approve" if decision["approved"] else "reject"
                    
            if action_type == "approve":
                result = TOOLS_BY_NAME[tool_name].invoke(tool_args)
                log_entry = f"Крок {step_idx + 1} [APPROVED -> {tool_name}]: {result}"
                print(f"  └─ [APPROVED] Виконано: {result}")
            elif action_type == "edit":
                edited_fields = decision.get("edited_args", {})
                final_args = {**tool_args, **edited_fields}
                result = TOOLS_BY_NAME[tool_name].invoke(final_args)
                log_entry = f"Крок {step_idx + 1} [EDITED {edited_fields} -> {tool_name}]: {result}"
                print(f"  └─ [EDITED] Параметри {final_args} -> Виконано: {result}")
            else:
                if isinstance(decision, dict):
                    reason = decision.get("reason", "Без вказання причини")
                else:
                    reason = str(decision)
                log_entry = (
                    f"Крок {step_idx + 1} [REJECTED -> {tool_name}]: "
                    f"Дію скасовано оператором. Причина: {reason}. Інструмент НЕ виконано."
                )
                print(f"  └─ [REJECTED] {log_entry}")
            
            return {
                "current_step": step_idx + 1,
                "results": [*state["results"], log_entry],
                "messages": [AIMessage(content=log_entry)],
            }
        
        # Безпечний інструмент виконується автоматично
        result = TOOLS_BY_NAME[tool_name].invoke(tool_args)
        log_entry = f"Крок {step_idx + 1} [{tool_name}]: {result}"
        print(f"  └─ [AUTO] {result}")
        return {
            "current_step": step_idx + 1,
            "results": [*state["results"], log_entry],
            "messages": [AIMessage(content=log_entry)],
        }
    
    text_res = response.content
    return {
        "current_step": step_idx + 1,
        "results": [*state["results"], f"Крок {step_idx + 1}: {text_res}"],
        "messages": [AIMessage(content=text_res)],
    }

# Умовний перехід
def route_after_replanner(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    return "__end__" if state.get("completed") else "executor"

# 3. Збірка графа  
def build_hitl_app(db_path: str = "agent_state.db"):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    saver = SqliteSaver(conn)

    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_with_hitl)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges(
        "replanner",
        route_after_replanner,
        {"executor": "executor", "__end__": END},
    )

    return graph.compile(checkpointer=saver)

# 4. Демонстрація сценаріїв APPROVE, REJECT, EDIT
def run_scenario(app_hitl, thread_id: str, resume_payload: dict, title: str):
    config = {"configurable": {"thread_id": thread_id}}
    user_query = (
        "Визнач GRAVY та pI для бактеріального пептиду AAVEEGIVLGGGCALLR, а потім запусти "
        "пошук MS/MS спектрів по базі TrEMBL_Microbiome з допуском 20 ppm."
    )

    print("\n" + "=" * 75)
    print(f"{title} | thread_id='{thread_id}'")
    print("=" * 75)

    # 1. Запуск до моменту interrupt()
    result = app_hitl.invoke({"messages": [HumanMessage(content=user_query)]}, config=config)

    if "__interrupt__" in result:
        intr_data = result["__interrupt__"][0].value
        print("\n[INTERRUPT] Граф зупинено! Деталі ризикової дії:")
        print(intr_data["message"])

        # Перевіряємо збережений у SqliteSaver стан
        saved_state = app_hitl.get_state(config)
        print(f"[SQLITE CHECKPOINT] Стан збережено. Наступний вузол: {saved_state.next}")

        # 2. Відновлення роботи через Command(resume=...)
        print(f"\n[HUMAN DECISION] Передаємо Command(resume={resume_payload})")
        final_state = app_hitl.invoke(Command(resume=resume_payload), config=config)
        print(f"\n--- ФІНАЛЬНИЙ ПІДСУМОК ({title}) ---\n{final_state.get('final_answer')}")

       
if __name__ == "__main__":
    app = build_hitl_app()

    # Сценарій 1: APPROVE (підтвердження виконання)
    run_scenario(
        app,
        thread_id="hitl-approve-01",
        resume_payload={"action": "approve"},
        title="СЦЕНАРІЙ 1: APPROVE",
    )

    # Сценарій 2: REJECT (відхилення операції)
    run_scenario(
        app,
        thread_id="hitl-reject-02",
        resume_payload={
            "action": "reject",
            "reason": "База TrEMBL_Microbiome занадто дорога для первинного скринінгу",
        },
        title="СЦЕНАРІЙ 2: REJECT",
    )

    # Сценарій 3: EDIT (зміна параметрів перед виконанням)
    run_scenario(
        app,
        thread_id="hitl-edit-03",
        resume_payload={
            "action": "edit",
            "edited_args": {
                "database": "SwissProt_Bacteria",
                "precursor_tolerance_ppm": 5.0,
                "estimated_cost_usd": 4.20,
            },
        },
        title="СЦЕНАРІЙ 3: EDIT",
    )     