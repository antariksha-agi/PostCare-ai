import json
import re

from agents import stateanalyst_agent

# The status agent 1 should give, and words its summary must include (any one per check)
EXPECTED = {"steady": "stable", "breathless": "declining", "fine": "declining", "slow_climb": "declining",
            "headache": "stable", "weak": "declining"}
CHECKS = {
    "breathless": {
        "mentions the weight gain": ["84", "3 kg", "3.0 kg", "weight gain", "gained"],
        "mentions the symptoms": ["swollen", "swelling", "breathless", "shortness of breath"],
        "mentions the missed tablets": ["missed", "missing", "ran out", "not taken", "not taking", "without medic", "adherence"],
    },
    "fine": {"mentions the 1.5 kg jump": ["1.5 kg", "1.5kg"]},
}

# Symptoms the patient never talked about, so the summary must not bring them up
NOT_MENTIONED = {
    "steady": ["breathless", "shortness of breath", "cough", "dizz", "chest pain", "fatigue", "faint", "confusion"],
}

# Patients agent 1's prompt was not written for
NEW_PATIENTS = [
    {
        "id": "slow_climb",
        "name": "Slow climb",
        "days": [70.5, 71.0, 71.5, 72.0, 72.5],
        "says": "I feel good.",
        "pain_lvl": 0,
        "medication_taken": True,
        "missed_reason": "",
    },
    {
        "id": "headache",
        "name": "Headache only",
        "days": [68.0, 68.2, 68.1, 68.0, 68.1],
        "says": "I have a headache.",
        "pain_lvl": 6,
        "medication_taken": True,
        "missed_reason": "",
    },
    {
        "id": "weak",
        "name": "Headache and weak",
        "days": [68.0, 68.2, 68.1, 68.0, 68.1],
        "says": "I feel very weak and I have a headache.",
        "pain_lvl": 6,
        "medication_taken": True,
        "missed_reason": "",
    },
]


def read_status(summary):
    """Read the STATUS line. Searching for 'declining' isn't enough: 'not declining' contains it too."""
    found = re.findall(r"status:\W*(improving|stable|declining)", summary.lower())
    return found[-1] if found else "no status line"


def summarise(patient):
    """Run agent 1 alone, with the same input the website gives it."""
    days = patient["days"]
    history = [{"day": day, "weight_kg": kg} for day, kg in enumerate(days, start=1)]
    history[-1]["note"] = "today"
    text = stateanalyst_agent({
        "patient_id": "demo",
        "pain_lvl": patient["pain_lvl"],
        "symptomps": patient["says"],
        "medication_taken": patient["medication_taken"],
        "weight": days[-1],
        "missed_reason": patient["missed_reason"],
        "history": history,
    })["trajectory"]
    return text.replace("\u202f", " ").replace("\u00a0", " ")  # AI text often has odd spaces


score = total = 0
for patient in json.load(open("demo_patients.json", encoding="utf-8")) + NEW_PATIENTS:
    summary = summarise(patient)
    print(f"\n=== {patient['name']} ===\n{summary}\n")
    status, expected = read_status(summary), EXPECTED[patient["id"]]
    results = {f"status is {expected} (got: {status})": status == expected}
    for check, words in CHECKS.get(patient["id"], {}).items():
        results[check] = any(word in summary.lower() for word in words)
    if patient["id"] in NOT_MENTIONED:
        made_up = [word for word in NOT_MENTIONED[patient["id"]] if word in summary.lower()]
        results[f"adds no symptoms the patient didn't mention (found: {made_up})"] = not made_up
    for check, passed in results.items():
        score, total = score + passed, total + 1
        print("PASS" if passed else "FAIL", "-", check)

print(f"\nAgent 1 score: {score} out of {total}")
