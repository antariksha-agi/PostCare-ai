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


def stateanalyst_agent(state: AgentState):
    pain_lvl = state["pain_lvl"]
    symptomps = state["symptomps"]
    medication_taken = state["medication_taken"]
    weight = state["weight"]
    missed_reason = state["missed_reason"]
    history = state["history"]
    
    prompt = f"""You review daily check-ins from a heart failure patient who recently came home from hospital.

Today's check-in:
- pain_lvl: {pain_lvl}/10
- symptomps: {symptomps}
- medication_taken: {medication_taken}
- weight: {weight} kg
- reason if missed: {missed_reason}

Check-ins so far, oldest first (an entry with the note "today" is today's, so yesterday is the entry before it):
{history}

Rules:
1. Compare today's weight with yesterday's, and with the first day. State both changes in kg.
2. A gain of more than about 1 kg in a day, or 2.3 kg in a week, can mean fluid is building up. Treat it as declining, even if the patient says they feel fine. A steady climb over several days is also a warning sign.
3. If there is no earlier value for something, such as pain, don't say it changed.

Is the patient improving, stable or declining? Explain in 3-4 sentences.
End with one line: STATUS: improving, stable or declining (choose one)"""
    response = llm.invoke(prompt)
    return {"trajectory":response.content}

def deviation_detector_agent(state: AgentState):
    trajectory = state["trajectory"]
    docs = vector_store.similarity_search(trajectory, k=3)
    medical_guidlines = "\n".join([d.page_content for d in docs])
    prompt = f"""
            patient trajectory: {trajectory}
            medical guidlines: {medical_guidlines}
            
            based on the patient trajectory and the medical guidlines, 
            is the patient deviating? answer ONLY YES or NO"""
    response = llm.invoke(prompt)
    return {"deviation": parse_yes_no(response.content)}


def risk_trigger_agent(state: AgentState):
    deviation = state["deviation"]
    trajectory = state["trajectory"]
    prompt = f"""
            patient trajectory: {trajectory}
            deviation: {deviation}
            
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
