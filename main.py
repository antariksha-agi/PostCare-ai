import json
import logging
import os
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents import agent
from database import save_checkin, fetch_history

HERE = Path(__file__).resolve().parent
# On the public site nothing is saved, so strangers can't store or read health details
PUBLIC_DEMO = os.getenv("PUBLIC_DEMO", "0") == "1"
PER_VISITOR_PER_HOUR = 12
PER_DAY = 300

log = logging.getLogger("postcare")
app = FastAPI(title="PostCare AI")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


class PatientData(BaseModel):
    patient_id: str
    pain_lvl: int
    symptomps: str
    medication_taken: bool
    weight: float
    missed_reason: str


class CheckInResponse(BaseModel):
    status: str  # stable, danger or not_sure
    trajectory: str
    deviation: bool | None = None
    risk_level: str | None = None
    recommendation: str | None = None


class DemoCheck(BaseModel):
    days: list[float] = Field(min_length=2, max_length=7)
    says: str = Field(default="", max_length=300)
    pain_lvl: int = Field(ge=0, le=10)
    medication_taken: bool
    missed_reason: str = Field(default="", max_length=200)


def to_response(result):
    status = {True: "danger", False: "stable"}.get(result.get("deviation"), "not_sure")
    return CheckInResponse(
        status=status,
        trajectory=result.get("trajectory") or "",
        deviation=result.get("deviation"),
        risk_level=result.get("risk_level"),
        recommendation=result.get("recommendation"),
    )


visits = defaultdict(deque)
today = {"date": "", "count": 0}


def check_limits(request):
    """Each check spends the owner's Groq quota, so cap it per visitor and per day."""
    now, date = time.time(), time.strftime("%Y-%m-%d")
    if today["date"] != date:
        today.update(date=date, count=0)
        visits.clear()
    forwarded = request.headers.get("x-forwarded-for", "")
    visitor = forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")
    recent = visits[visitor]
    while recent and now - recent[0] > 3600:
        recent.popleft()
    if len(recent) >= PER_VISITOR_PER_HOUR or today["count"] >= PER_DAY:
        raise HTTPException(429, "This demo has reached its limit for now. Try again in an hour.")
    recent.append(now)
    today["count"] += 1


async def run_agent(state):
    try:
        return to_response(await agent.ainvoke(state))
    except Exception:
        log.exception("agent failed")
        raise HTTPException(503, "PostCare couldn't finish this check. Wait a minute, then try again.")


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/api/patients")
def patients():
    return json.loads((HERE / "demo_patients.json").read_text(encoding="utf-8"))


@app.post("/api/check", response_model=CheckInResponse)
async def demo_check(data: DemoCheck, request: Request):
    """Check a made-up patient. Nothing is saved."""
    if any(not 25 <= weight <= 300 for weight in data.days):
        raise HTTPException(422, "Enter weights between 25 and 300 kg.")
    check_limits(request)
    last = len(data.days)
    history = [{"day": day, "weight_kg": weight} for day, weight in enumerate(data.days[:-1], start=1)]
    return await run_agent({
        "patient_id": "demo",
        "pain_lvl": data.pain_lvl,
        "symptomps": data.says,
        "medication_taken": data.medication_taken,
        "weight": data.days[-1],
        "missed_reason": data.missed_reason,
        "history": history + [{"day": last, "weight_kg": data.days[-1], "note": "today"}],
    })


@app.post("/check_in", response_model=CheckInResponse)
async def check_in(data: PatientData):
    """Save a check-in and compare it with the patient's earlier ones. Local use only."""
    if PUBLIC_DEMO:
        raise HTTPException(403, "Saving check-ins is turned off on the public demo.")
    state = data.model_dump()
    state["history"] = fetch_history(data.patient_id)  # read first, so today isn't also listed as past
    save_checkin(data.patient_id, data.pain_lvl, data.symptomps, data.medication_taken, data.weight, data.missed_reason)
    return await run_agent(state)
