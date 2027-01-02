from typing import TypedDict
import os
import re
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from ingest import ingest_pipeline

vector_store = ingest_pipeline()

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

api_key = os.getenv("GROQ_API_KEY")


if not api_key:
    raise ValueError("api_key is missing, add your api_key")


llm = ChatGroq(api_key=api_key, model="openai/gpt-oss-120b", temperature= 0.1)

class AgentState(TypedDict):
    #agent inputs
    patient_id: str
    pain_lvl: int
    symptomps: str
    medication_taken: bool
    weight: float
    missed_reason: str
    history: list[dict]
    # agent outputs
    trajectory: str
    weight_alarm: str  # which weight limit was crossed, or "" if none
    deviation: bool | None  # None means the AI gave no clear answer
    risk_level: str
    recommendation: str
    




def parse_yes_no(text):
    """YES -> True, NO -> False, anything else -> None (not sure).

    Only a reply that starts with the whole word counts, so "NO, same as yesterday"
    isn't read as yes, and a blank reply isn't read as no.
    """
    match = re.match(r"\W*(yes|no)\b", text or "", re.IGNORECASE)
    if not match:
        return None
    return match.group(1).lower() == "yes"


def parse_risk(text):
    """Read the RISK and RECOMMENDATION lines. A missing risk level comes back as None."""
    risk = re.search(r"RISK:\W*(low|medium|high)\b", text or "", re.IGNORECASE)
    advice = re.search(r"RECOMMENDATION:\W*(.+)", text or "", re.IGNORECASE | re.DOTALL)
    return (risk.group(1).capitalize() if risk else None), (advice.group(1).strip() if advice else "")


# Safety net limits. The first two are in guide.md; the climb limit is our own choice, not a medical rule.
DAY_LIMIT = 1.0
WEEK_LIMIT = 2.3
CLIMB_LIMIT = 1.0


def list_weights(state):
    """Weights from oldest to today, at most the last 7 check-ins."""
    past = [entry for entry in state["history"] if entry.get("note") != "today"]
    weights = [entry.get("weight_kg", entry.get("weight")) for entry in past]
    return [w for w in weights if w is not None][-6:] + [state["weight"]]


def describe_weight(weights):
    if len(weights) < 2:
        return f"{weights[-1]} kg today, no earlier weight to compare"
    day, total = weights[-1] - weights[-2], weights[-1] - weights[0]
    return f"{weights[-1]} kg today, {day:+.1f} kg since the last check-in, {total:+.1f} kg since the first of {len(weights)} check-ins"


def check_weight(weights):
    """The safety net. Returns the limit that was crossed, or "". The AI can't overrule it."""
    if len(weights) < 2:
        return ""
    day, total = round(weights[-1] - weights[-2], 2), round(weights[-1] - weights[0], 2)
    climbing = len(weights) >= 3 and all(later > earlier for earlier, later in zip(weights, weights[1:]))
    if day > DAY_LIMIT:
        return f"gained {day:.1f} kg since the last check-in"
    if total > WEEK_LIMIT:
        return f"gained {total:.1f} kg since the first check-in"
    if climbing and total >= CLIMB_LIMIT:
        return f"weight went up at every check-in, {total:.1f} kg in total"
    return ""


def stateanalyst_agent(state: AgentState):
    """Agent 1 describes. It never decides whether the patient is in danger."""
    weights = list_weights(state)
    tablets = "taken" if state["medication_taken"] else f"missed ({state['missed_reason'] or 'no reason given'})"
    # Python writes the facts, so the AI can't change them or leave one out
    facts = f"""WEIGHT: {describe_weight(weights)}
PATIENT SAYS: {state["symptomps"] or "nothing today"}
PAIN: {state["pain_lvl"]}/10, place not asked
TABLETS: {tablets}"""
    prompt = f"""You write notes for a nurse about a heart failure patient who recently came home from hospital.

{facts}

Write 1-2 sentences describing how the patient is doing.
Rules:
- Use only the facts above. Don't mention any symptom the patient didn't mention, not even to say they don't have it.
- There are no earlier pain scores, so don't say pain changed.
- Only describe. Don't say whether it is safe or dangerous, and don't give advice."""
    summary = llm.invoke(prompt).content.strip()
    return {"trajectory": f"{facts}\nSUMMARY: {summary}", "weight_alarm": check_weight(weights)}


def deviation_detector_agent(state: AgentState):
    """Agent 2 decides: should the care team be told today?"""
    if state["weight_alarm"]:
        return {"deviation": True}  # the safety net already decided, so the AI isn't asked

    search = f"{state['symptomps']} {'' if state['medication_taken'] else 'missed medicine, ran out of tablets'}"
    docs = vector_store.similarity_search(search, k=4)
    guide = "\n\n".join([d.page_content for d in docs])
    prompt = f"""You decide whether a heart failure patient at home should call their care team today.

Guide:
{guide}

Patient:
{state["trajectory"]}

The weight has already been checked and is within the limits.
Does the guide say that anything the patient reports, or their missed tablets, should be reported?
Answer YES if it does. Answer NO if nothing in the guide applies. Answer ONLY YES or NO."""
    response = llm.invoke(prompt)
    return {"deviation": parse_yes_no(response.content)}


def risk_trigger_agent(state: AgentState):
    deviation = state["deviation"]
    trajectory = state["trajectory"]
    prompt = f"""
            patient trajectory: {trajectory}
            deviation: {deviation}
            weight alarm: {state["weight_alarm"] or "none"}
            
            based on the patient trajectory and the deviation, 
            what is the risk level of the patient?
            Respond only in this format: RISK: <Low/Medium/High>
            RECOMMENDATION: <2-3 lines advice for the patient>"""
    response = llm.invoke(prompt)
    risk_level, recommendation = parse_risk(response.content)
    return {"risk_level": risk_level, "recommendation": recommendation}

def router_agent(state: AgentState):
    deviation = state["deviation"]
    if deviation == True:
        return "risk_trigger_agent"
    else:
        return END
    
graph = StateGraph(AgentState)

graph.add_node("stateanalyst_agent", stateanalyst_agent)
graph.add_node("deviation_detector_agent", deviation_detector_agent)
graph.add_node("risk_trigger_agent", risk_trigger_agent)
graph.add_edge(START, "stateanalyst_agent")
graph.add_edge("stateanalyst_agent", "deviation_detector_agent")
graph.add_conditional_edges("deviation_detector_agent", router_agent)
graph.add_edge("risk_trigger_agent", END)

agent = graph.compile()
