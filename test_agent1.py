import json

from agents import stateanalyst_agent

# Each check passes if the summary contains at least one of its words
WORSE = ["worse", "worsen", "declin", "deteriorat"]
CHECKS = {
    "breathless": {
        "says she is getting worse": WORSE,
        "mentions the weight gain": ["84", "3 kg", "weight gain", "gained"],
        "mentions the symptoms": ["swollen", "swelling", "breathless", "shortness of breath"],
        "mentions the missed tablets": ["missed", "ran out", "not taken", "not taking", "without medic", "adherence"],
    },
    "fine": {
        "says she is getting worse": WORSE,
        "mentions the 1.5 kg jump": ["1.5 kg", "1.5kg"],
    },
    "steady": {
        "says he is stable": ["stable", "steady"],
    },
}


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
for patient in json.load(open("demo_patients.json", encoding="utf-8")):
    summary = summarise(patient)
    print(f"\n=== {patient['name']} ===\n{summary}\n")
    for check, words in CHECKS[patient["id"]].items():
        passed = any(word in summary.lower() for word in words)
        score, total = score + passed, total + 1
        print("PASS" if passed else "FAIL", "-", check)

print(f"\nAgent 1 score: {score} out of {total}")