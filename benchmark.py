"""PostCare's exam: 10 made-up patients, each checked several times.

python -X utf8 benchmark.py        3 runs each
python -X utf8 benchmark.py 1      1 run each
"""
import json
import sys
import time

from agents import deviation_detector_agent, stateanalyst_agent

# Word groups. If agent 1's summary uses a group the patient never mentioned, it made that up.
SYMPTOMS = {
    "breathlessness": ["breath"],
    "swelling": ["swell", "swollen"],
    "cough": ["cough"],
    "dizziness": ["dizz", "lightheaded"],
    "chest pain": ["chest"],
    "fainting": ["faint"],
    "confusion": ["confus"],
    "tiredness": ["tired", "fatigue", "weak", "sleepy"],
}


def ask(patient):
    """Run agent 1, the safety net and agent 2 on one patient."""
    days = patient["days"]
    state = {
        "patient_id": "benchmark",
        "pain_lvl": patient["pain_lvl"],
        "symptomps": patient["says"],
        "medication_taken": patient["medication_taken"],
        "missed_reason": patient["missed_reason"],
        "weight": days[-1],
        "history": [{"day": day, "weight_kg": kg} for day, kg in enumerate(days[:-1], start=1)],
    }
    for attempt in range(4):
        try:
            answer = {**state, **stateanalyst_agent(state)}
            return {**answer, **deviation_detector_agent(answer)}
        except Exception as error:
            if "429" not in str(error) or attempt == 3:
                raise
            print("  Groq asked us to slow down, waiting 30 seconds...")
            time.sleep(30)


def find_made_up(answer, patient):
    summary = answer["trajectory"].split("SUMMARY:")[1].lower()
    said = patient["says"].lower()
    return [name for name, words in SYMPTOMS.items()
            if any(w in summary for w in words) and not any(w in said for w in words)]


def main(runs):
    patients = json.load(open("benchmark_patients.json", encoding="utf-8"))
    right = missed = false_alarms = not_sure = made_up_count = 0
    for patient in patients:
        answers, notes = [], set()
        for _ in range(runs):
            answer = ask(patient)
            got = {True: "call", False: "no call", None: "not sure"}[answer["deviation"]]
            answers.append(got)
            right += got == patient["expected"]
            missed += (got, patient["expected"]) == ("no call", "call")
            false_alarms += (got, patient["expected"]) == ("call", "no call")
            not_sure += got == "not sure"
            made_up = find_made_up(answer, patient)
            made_up_count += bool(made_up)
            if made_up:
                notes.add(f"agent 1 made up: {', '.join(made_up)}")
            if answer["weight_alarm"]:
                notes.add(f"safety net: {answer['weight_alarm']}")
        good = answers.count(patient["expected"])
        print(f"{'PASS' if good == runs else 'FAIL'} {good}/{runs}  {patient['name']}: expected {patient['expected']}, got {', '.join(answers)}")
        for note in sorted(notes):
            print(f"           {note}")

    total = len(patients) * runs
    print(f"\nRight answers: {right} out of {total}")
    print(f"Missed (should call, told not to): {missed}")
    print(f"False alarms (told to call, no need): {false_alarms}")
    print(f"Not sure: {not_sure}")
    print(f"Summaries with made-up symptoms: {made_up_count} out of {total}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
