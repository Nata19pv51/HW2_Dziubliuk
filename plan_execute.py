import sqlite3
import sys
import operator
from pydantic import BaseModel, Field
from typing import Annotated, TypedDict, Literal, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from knowledge import search_knowledge
from tools import (
    digest_protein_sequence,
    calculate_peptide_mz,
    predict_peptide_properties,
    parse_uniprot_accession,
    submit_ms_database_search,
)


# ** 1. Інструменти ***************************************************
TOOLS = [
    digest_protein_sequence, 
    calculate_peptide_mz, 
    predict_peptide_properties, 
    parse_uniprot_accession,
    search_knowledge
]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

TOOLS_DESCRIPTION = """
Доступні інструменти (tools):
1. parse_uniprot_accession(accession, allow_isoform) — перевірка валідності ID білка UniProtKB та отримання посилання на FASTA.
2. digest_protein_sequence(sequence, enzyme, missed_cleavages) — in silico розщеплення послідовності білка (trypsin, chymotrypsin, lysc) на пептиди.
3. calculate_peptide_mz(sequence, charge, modifications) — розрахунок нейтральної моноізотопної маси (Da) та m/z пептиду (модифікації: C_carbamidomethyl, M_oxidation, S_phospho, T_phospho, Y_phospho).
4. predict_peptide_properties(sequence, ph) — розрахунок ізоелектричної точки (pI), заряду при заданому pH та індексу гідрофобності GRAVY.
5. search_knowledge(query): пошук правил, протоколів та рекомендацій у базі знань.
6. submit_ms_database_search(peptide, database, precursor_tolerance_ppm): запуск платного пошуку MS/MS спектрів у хмарному протеомному кластері (бази: SwissProt_Bacteria, SwissProt_Viruses, TrEMBL_Microbiome).
""".strip()

# ** Structured Output Models *****************************************
class Plan(BaseModel):
    """План виконання протеомної задачі."""
    goal: str = Field(
        description='Головна біоінформатична ціль задачі'
    )
    steps: list[str] = Field(
        description=(
            "Послідовний список конкретних кроків (2–5 кроків). "
            "Кожен крок має починатися з назви очікуваного tool у форматі: "
            "'[назва_tool] Опис дії з конкретними параметрами'."
        )
    )
 
class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""
    action: Literal["continue", "replan", "finish"] = Field(
        description=(
            "continue = виконати наступний крок плану, "
            "replan = змінити залишкові кроки плану (наприклад, якщо попередній крок виявив невалідні дані або нові пептиди), "
            "finish = ціль повністю досягнута або продовження неможливе."
        )
    )
    updated_steps: Optional[list[str]] = Field(
        None, 
        description="Новий список залишкових кроків (заповнюється ТІЛЬКИ якщо action='replan')."
    )
    # final_answer: Optional[str] = Field(
    #     None, description="Фінальна відповідь (якщо action='finish')"
    # )
    reasoning: str = Field(
        ..., 
        description=(
            "Якщо action='continue' або 'replan' — коротке обґрунтування наступного кроку. "
            "Якщо action='finish' — ПОВНА, ЗМІСТОВНА відповідь на всі питання користувача з конкретними цифрами, "
            "правилами та поясненнями з результатів виконання. ЗАБОРОНЕНО писати загальні мета-фрази "
            "('Мету досягнуто', 'План виконано', 'Я визначив...') без самої суті відповіді!"
        ),
    )
 
# ** State ************************************************************
class PlanExecuteState(TypedDict):
    messages: Annotated[list, operator.add]
    goal: str
    plan: list[str]           # список кроків
    current_step: int         # поточний крок (0-indexed)
    results: list[str]        # результати виконаних кроків
    completed: bool
    final_answer: str         # фінальна відповідь користувачу
 
# ** LLM **************************************************************
llm = ChatOllama(
    model="gemma4:e2b",  # "medgemma2:latest"
    temperature=0.1,
    num_ctx=4096,
    reasoning=False,
)

planner_llm = llm.with_structured_output(Plan, method="json_schema")
replanner_llm = llm.with_structured_output(ReplanDecision, method="json_schema")
executor_llm = llm.bind_tools(TOOLS)

# ── Підключення SqliteSaver ───────────────────────────────────────────────────
conn = sqlite3.connect("agent_state.db", check_same_thread=False)
saver = SqliteSaver(conn)

# ** Вузол 1: Planner *************************************************
def planner_node(state: PlanExecuteState) -> dict:
    """Генерує план виконання задачі."""
    user_msg = next((m.content for m in reversed(state["messages"]) if m.type == "human"), "")
    
    prompt = (
        "Ти — точний біоінформатик-планувальник. Склади МІНІМАЛЬНИЙ план виконання запиту користувача.\n"
        f"Запит: {user_msg}\n\n"
        f"{TOOLS_DESCRIPTION}\n\n"
        "СУВОРІ ПРАВИЛА ПЛАНУВАННЯ:\n"
        "1. Включай у план ТІЛЬКИ ті кроки, які прямо вимагаються в запиті. НІКОЛИ не додавай додаткові аналізи «для повноти».\n"
        "2. НЕ створюй окремий крок для фільтрації, порівняння чи вибору найдовшого пептиду — виконавець зробить це автоматично на основі результату попереднього кроку.\n"
        "3. parse_uniprot_accession викликай ТІЛЬКИ для ID білка UniProt (наприклад, P04637), НІКОЛИ для амінокислотних послідовностей пептидів.\n"
        "4. digest_protein_sequence НЕ викликай, якщо послідовність пептиду вже задана в запиті.\n"
        "5. Якщо запит вимагає лише обчислень (m/z, pI, GRAVY) — НЕ використовуй search_knowledge, одразу плануй обчислювальний інструмент.\n"
        "6. Якщо запит вимагає лише теоретичних правил або рекомендацій — використовуй ТІЛЬКИ search_knowledge.\n"
        "7. Кожен крок починай із назви tool у квадратних дужках БЕЗ цифр на початку рядка, наприклад: '[calculate_peptide_mz] Розрахувати m/z для пептиду ACDEFGHIK'.\n"
        "8. Для search_knowledge формат назви кроку має бути в такому форматі: '[search_knowledge] <запит до бази знань>'.\n"
    )
    
    plan_obj = None
    for attempt in range(2):
        try:
            plan_obj = planner_llm.invoke(prompt)
            if plan_obj and plan_obj.steps:
                break
        except Exception as e:
            if attempt == 1:
                print(f"[PLANNER] Помилка парсингу плану ({e}). Використовую базовий резервний план.")
                plan_obj = Plan(
                    goal=user_msg,
                    steps=[f"Виконати запит користувача: {user_msg}"],
                )
    if not plan_obj or not plan_obj.steps:
        plan_obj = Plan(
            goal=user_msg,
            steps=[f"Виконати запит користувача: {user_msg}"],
        )
        
    formatted_plan = "\n".join(f"{i+1}. {step}" for i, step in enumerate(plan_obj.steps))
    print(f"\n[PLANNER] Ціль: {plan_obj.goal}\nПлан:\n{formatted_plan}")
    
    return {
        "goal": plan_obj.goal,
        "plan": plan_obj.steps,
        "current_step": 0,
        "results": [],
        "completed": False,
        "final_answer": "",
        "messages": [AIMessage(content=f"План ({len(plan_obj.steps)} кроків):\n{formatted_plan}")],
    }
 
# ** Вузол 2: Executor *************************************************
def executor_node(state: PlanExecuteState) -> dict:
    """Виконує поточний крок плану."""
    step_idx = state["current_step"]
    plan = state["plan"]
 
    if step_idx >= len(plan):
        return {"completed": True}
 
    current_step_description = plan[step_idx]
    prev_results = "\n".join(state["results"]) if state["results"] else "Ще немає виконаних кроків"
 
    print(f"\n[EXECUTOR] Виконання кроку {step_idx+1}/{len(plan)}: {current_step_description}\n")
    
    messages = [
        SystemMessage(
            content=(
                "Ти — виконавець кроків у протеомному пайплайні. "
                "Твоє завдання — виконати ЛИШЕ поточний крок, обов'язково викликавши відповідний tool. "
                "Ніколи не рахуй маси, m/z, pI чи GRAVY самостійно без виклику інструмента. "
                "Використовуй дані з попередніх результатів, якщо поточний крок від них залежить."
            )
        ),
        HumanMessage(
            content=(
                f"Поточний крок для виконання: {current_step_description}\n\n"
                f"Результати попередніх кроків:\n{prev_results}"
            )
        ),
    ]
    
    response = executor_llm.invoke(messages)
    step_outputs = []
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            tool_fn = TOOLS_BY_NAME.get(tool_name)
            if tool_fn:
                try:
                    tool_result = tool_fn.invoke(tool_args)
                    step_outputs.append(f"[{tool_name}] -> {tool_result}")
                except Exception as e:
                    error_msg = " | ".join(line.strip() for line in str(e).splitlines()[:3])
                    step_outputs.append(f"[{tool_name}] Помилка валідації/виконання: {error_msg}")
            else: 
                step_outputs.append(f"Помилка: невідомий інструмент '{tool_name}'")
    else:
        step_outputs.append(response.content or "Крок виконано без виклику інструмента.")
    
    combined_output = " | ".join(step_outputs)
    print(f"  └─ Результат: {combined_output}")

    step_record = f"Крок {step_idx + 1} ({current_step_description}): {combined_output}"

    return {
        "current_step": step_idx + 1,
        "results": [*state["results"], step_record],
        "messages": [AIMessage(content=step_record)],
    }
 
# ** Вузол 3: Replanner *************************************************
def replanner_node(state: PlanExecuteState) -> dict:
    """Вирішує: продовжити, перепланувати або завершити."""
    plan = state["plan"]
    step_idx = state["current_step"]
    results = state["results"]
    goal = state.get("goal", "")
 
    remaining = plan[step_idx:]
    results_text = "\n".join(results)
    
    prompt = (
        f"Ти — контролер виконання протеомного плану.\n"
        f"Головна ціль: {goal}\n"
        f"Поточний план: {plan}\n"
        f"Виконано кроків: {step_idx} із {len(plan)}\n"
        f"Отримані результати:\n{results_text}\n\n"
        f"Залишилось виконати: {remaining if remaining else 'Немає залишкових кроків'}\n\n"
        f"Правила прийняття рішення:\n"
        f"- Якщо залишилось 0 кроків або ціль досягнута (і всі заплановані виклики, включно з search_knowledge, виконано), обери action='finish' і в полі reasoning сформуй повну, чітку фінальну відповідь користувачу з усіма числами та правилами з бази знань.\n"
        f"- Якщо крок завершився з ПОМИЛКОЮ, але серед залишкових кроків є незалежні задачі (наприклад, розрахунок m/z для іншого пептиду) -> action='replan', у updated_steps залиш лише незалежні кроки (або action='continue', якщо наступний крок уже незалежний).\n"
        f"- Якщо план актуальний і залишились невиконані кроки — обери action='continue', у reasoning коротко вкажи, що робимо далі.\n"
        f"- Якщо ти обираєш action='finish', запиши у поле reasoning вичерпну відповідь по суті запиту (усі розраховані показники, правила з бази знань та висновки), а не звіт про хід виконання.\n"
    )
    
    # ── Захист від збоїв парсингу JSON у локальної LLM ───────────────────────
    decision = None
    for attempt in range(2):
        try:
            decision: ReplanDecision = replanner_llm.invoke(prompt)
            if decision and decision.action:
                break
        except Exception as e:
            if attempt == 1:
                print(f"[REPLANNER] Помилка парсингу відповіді LLM ({e}). Використовую резервну логіку.")
    if not decision:
        if not remaining:
            decision = ReplanDecision(
                action="finish",
                reasoning=f"Усі кроки плану виконано. Підсумок результатів:\n{results_text}",
            )
        else:
            decision = ReplanDecision(
                action="continue",
                reasoning="Продовжуємо виконання наступного кроку за планом.",
            )
    # ──────────────────────────────────────────────────────────────────────────
    
    print(f"\n[REPLANNER] Рішення: {decision.action} | Причина: {decision.reasoning[:120]}...")
    
    # Якщо кроки вичерпано, примусово завершуємо навіть якщо модель повернула continue
    if decision.action == "finish" or (decision.action == "continue" and not remaining):
        return {
            "completed": True,
            "messages": [AIMessage(content=f"Фінальна відповідь: \n{decision.reasoning}")],
            "final_answer": decision.reasoning,
        }
    if decision.action == "replan" and decision.updated_steps:
        executed_part = plan[:step_idx]
        # Прибираємо вже виконані кроки, якщо модель повернула весь план з початку
        cleaned_steps = [s for s in decision.updated_steps if s not in executed_part]
        if not cleaned_steps:
            cleaned_steps = decision.updated_steps
        new_plan = executed_part + cleaned_steps
        print(f"  └─ Оновлений план: {new_plan}")
        return {
            "plan": new_plan,
            "messages": [AIMessage(content=f"Оновлений план: {cleaned_steps}")],
        }
 
    return {}  # continue — нічого не змінювати
 
# ── Router ───────────────────────────────────────────────────────
# Умовний перехід та збірка графа
def should_end(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    if state.get("completed") or state["current_step"] >= len(state["plan"]):
        return "__end__"
    return "executor"
 
# ── Граф ─────────────────────────────────────────────────────────
def build_plan_execute_graph(checkpointer=None):
    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)
    
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges("replanner", should_end)
    
    if checkpointer:
        return graph.compile(checkpointer=checkpointer)
    
    return graph.compile()


# app_with_memory = build_plan_execute_graph(checkpointer=saver)

def demo_persistence(query: str, mode: str = "start", second_query: str | None = None):
    config_1 = {"configurable": {"thread_id": "session-001"}}
    config_2 = {"configurable": {"thread_id": "session-002"}}
    
    app_with_memory = build_plan_execute_graph(checkpointer=saver)

    if mode == "start":
        print("=== КРОК 1: Перший запуск session-001 із примусовою зупинкою посередині ===")
        try:
            app_with_memory.invoke(
                {
                    "messages": [HumanMessage(content=query)],
                    "goal": "",
                    "plan": [],
                    "current_step": 0,
                    "results": [],
                    "completed": False,
                    "final_answer": "",
                },
                config={**config_1, "recursion_limit": 4},
            )
        except GraphRecursionError:
            print("\n[ЗУПИНКА] Виконання перервано посередині (досягнуто recursion_limit=4).")

        saved_state = app_with_memory.get_state(config_1)
        print(f"Збережено у БД -> current_step: {saved_state.values.get('current_step')}/{len(saved_state.values.get('plan', []))}")
        print(f"Проміжні результати: {saved_state.values.get('results')}")
        print("\nПерезапуск скрипта з аргументом 'resume': python plan_execute.py resume")

    elif mode == "resume":
        print("=== КРОК 2: Відновлення session-001 після перезапуску процесу ===")
        saved_state = app_with_memory.get_state(config_1)
        print(f"Відновлено стан із agent_state.db -> крок {saved_state.values.get('current_step')}, план: {saved_state.values.get('plan')}")

        # Передаємо None, щоб продовжити виконання з останнього checkpoint!
        final_result = app_with_memory.invoke(None, config=config_1)
        print(f"\n[ЗАВЕРШЕНО] Фінальний крок: {final_result.get('current_step')}")
        print(f"Підсумок: {final_result.get('final_answer')}")

        print("\n=== КРОК 3: Перевірка незалежності іншого thread_id (session-002) ===")
        state_2 = app_with_memory.get_state(config_2)
        print(f"Стан session-002 до запуску: values={state_2.values}")

        task_2 = second_query or "Перевір валідність UniProt ID P04637-2 та дай посилання на FASTA."
        res_2 = app_with_memory.invoke(
            {
                "messages": [HumanMessage(content=task_2)],
                "goal": "",
                "plan": [],
                "current_step": 0,
                "results": [],
                "completed": False,
                "final_answer": "",
            },
            config=config_2,
        )
        print(f"session-002 завершено за {res_2.get('current_step')} крок(и): {res_2.get('final_answer')}")
        print(f"Стан session-001 після запуску session-002: крок {app_with_memory.get_state(config_1).values.get('current_step')}, completed={app_with_memory.get_state(config_1).values.get('completed')}")
        
if __name__ == "__main__":    
    demo_queries = [
        # Приклад 1: Простий (2 кроки: валідація + властивості)
        "Перевір валідність ідентифікатора білка P04637-2 у UniProt та визнач pI і GRAVY для його N-кінцевого пептиду MEEPQSDPSVEPPLSQETFSDLWK.",
        # Приклад 2: Складний багатокроковий (трипсиноліз -> m/z -> pI/GRAVY)
        (
            "Розріж трипсином (missed_cleavages=0) послідовність "
            "MKWVTFISLLLLFSSAYSRGVFRRDAHKSEVAHRFK, знайди найдовший отриманий пептид "
            "та розрахуй для нього m/z при заряді +2 і індекс гідрофобності GRAVY."
        ),
        # Приклад 3: Сценарій для replanning / дострокового finish (невалідний UniProt ID)
        (
            "Перевір валідність ідентифікатора білка INVALID_999 у UniProt, "
            "а потім розрахуй m/z для пептиду ACDEFGHIK у заряді +2."
        ),
    ]
    
    rag_queries = [
        # Запит А: Чистий RAG (довідкове питання -> має обрати search_knowledge)
        (
            "Які правила специфічності трипсину (зокрема щодо проліну) та яке значення "
            "missed_cleavages рекомендується для стандартного протеомного аналізу?"
        ),
        # Запит Б: Чисті обчислення (без RAG -> має обрати calculate_peptide_mz)
        "Розрахуй моноізотопну масу та m/z для пептиду ACDEFGHIK у заряді +2.",
        # Запит В: Комбінований (Tool + RAG -> predict_peptide_properties + search_knowledge)
        (
            "Визнач індекс GRAVY та pI для пептиду WVTFISLLLLFSSAYSR, а також поясни "
            "за базою знань, як ці значення впливають на його утримання на колонці RP-HPLC "
            "та заряд у кислій рухомій фазі."
        ),
    ]
    
    run_mode = sys.argv[1] if len(sys.argv) > 1 else "basic"
    
    if run_mode == "basic":
        # Завдання 1: запуск Plan-and-Execute БЕЗ checkpointer
        app = build_plan_execute_graph()
        for i, q in enumerate(demo_queries, start=1):
            print(f"\n{'='*60}\nПРИКЛАД {i}: {q}\n{'='*60}")
            result = app.invoke({
                "messages": [HumanMessage(content=q)],
                "goal": "",
                "plan": [],
                "current_step": 0,
                "results": [],
                "completed": False,
                "final_answer": "",
            })
            
            print(f"\n--- ПІДСУМОК ПРИКЛАДУ {i} --- \n {result['final_answer']}")
    
    elif run_mode == "rag":
        app = build_plan_execute_graph()
        for idx, q in enumerate(rag_queries, start=1):
            print(f"\n{'='*60}\nRAG ПРИКЛАД {idx}: {q}\n{'='*60}")
            res = app.invoke({
                "messages": [HumanMessage(content=q)],
                "goal": "", 
                "plan": [],
                "current_step": 0,
                "results": [],
                "completed": False,
                "final_answer": "",
            })
            print(f"\n--- ПІДСУМОК RAG ПРИКЛАДУ {idx} --- \n {res.get('final_answer')}")
    
    elif run_mode in ("start", "resume"):      
        # Завдання 2: запуск ІЗ checkpointer (SqliteSaver)
        demo_persistence(
            demo_queries[1], 
            mode=run_mode, 
            second_query=demo_queries[0],
        )
    
    conn.close()