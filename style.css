const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
let patients = [];
let current = null;
let edited = false;
let run = 0; // an answer that arrives after the patient changed is ignored

const WORDS = {
  stable: ["Nothing here stands out.", "These check-ins look steady. The patient should keep following their discharge plan and weigh in again tomorrow."],
  danger: ["This patient should call their care team today.", "Something in these check-ins doesn’t match a safe recovery."],
  not_sure: ["PostCare can’t tell from this check-in.", "That isn’t an all-clear. The patient should call their care team and read them today’s numbers."],
};

function make(tag, attrs, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text) node.textContent = text;
  return node;
}

const weights = () => [...document.querySelectorAll(".weights input")].map((input) => Number(input.value));

function drawChart(animate) {
  const values = weights();
  const chart = $("chart");
  if (values.some((value) => !(value >= 25 && value <= 300))) return;
  const { width, height } = chart.getBoundingClientRect();
  const low = Math.min(...values), high = Math.max(...values);
  const span = Math.max(high - low, 3); // small wobbles stay small
  const middle = (low + high) / 2, top = 44, bottom = 22;
  const points = values.map((value, i) => [
    (width * (i + 0.5)) / values.length,
    top + (height - top - bottom) * (0.5 - (value - middle) / span),
  ]);
  const change = values.at(-1) - values.at(-2);
  const label = Math.abs(change) < 0.05 ? "Same as yesterday"
    : `${change > 0 ? "Up" : "Down"} ${Math.abs(change).toFixed(1)} kg since yesterday`;

  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  chart.querySelectorAll(":not(title)").forEach((node) => node.remove());
  $("chart-title").textContent = `Weight by day: ${values.join(", ")} kg. ${label}.`;
  chart.append(make("polyline", { class: animate ? "trace draw" : "trace", pathLength: 1, points: points.map((p) => p.join()).join(" ") }));
  points.forEach(([cx, cy], i) => chart.append(make("circle", { class: i === points.length - 1 ? "dot last" : "dot", cx, cy, r: 7 })));
  const [x, y] = points.at(-1);
  chart.append(make("text", { class: "change", x: Math.min(x + 14, width - 4), y: y - 20, "text-anchor": "end" }, label));
}

function showQuote() {
  $("quote").textContent = $("says").value.trim() ? `“${$("says").value.trim()}”` : "They haven’t said anything today.";
}

function clearResult() {
  run += 1;
  $("result").hidden = true;
  $("go").disabled = false;
  $("go").textContent = "Check this patient";
}

function choose(patient) {
  current = patient;
  edited = false;
  clearResult();
  for (const button of $("picker").children) button.setAttribute("aria-pressed", button.dataset.id === patient.id);
  $("weights").replaceChildren(...patient.days.map((weight, i) => {
    const label = document.createElement("label");
    const name = document.createElement("span");
    const input = document.createElement("input");
    const last = i === patient.days.length - 1;
    name.textContent = last ? "Today" : `Day ${i + 1}`;
    Object.assign(input, { type: "number", step: "0.1", min: 25, max: 300, required: true, value: weight.toFixed(1) });
    input.setAttribute("form", "form");
    input.setAttribute("aria-label", `${name.textContent}, weight in kg`);
    input.addEventListener("input", () => { markEdited(); drawChart(false); });
    label.append(name, input);
    return label;
  }));
  $("says").value = patient.says;
  $("pain").value = patient.pain_lvl;
  $("medicine").checked = patient.medication_taken;
  showQuote();
  drawChart(true);
}

function markEdited() { edited = true; clearResult(); }

function showResult(status, title, message, answer, data) {
  const result = $("result");
  result.dataset.status = status;
  result.hidden = false;
  $("verdict").textContent = title;
  $("message").textContent = message;
  $("answer").textContent = answer || "";
  $("answer").hidden = !answer;
  $("more").hidden = !data?.trajectory;
  $("more").open = false;
  $("trajectory").textContent = data?.trajectory || "";
  $("advice").textContent = data?.recommendation || "";
  $("advice-block").hidden = !data?.recommendation;
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  clearResult();
  const mine = run;
  $("go").disabled = true;
  $("go").textContent = "Checking…";
  showResult("waiting", "Reading the check-ins…", "PostCare is comparing them with the discharge guide. This usually takes a few seconds.");
  try {
    const medicine = $("medicine").checked;
    const response = await fetch("/api/check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        days: weights(), says: $("says").value.trim(), pain_lvl: Number($("pain").value),
        medication_taken: medicine, missed_reason: medicine ? "" : current.missed_reason,
      }),
    });
    const data = await response.json().catch(() => ({}));
    if (mine !== run) return;
    if (!response.ok) {
      showResult("error", "The check didn’t finish.", typeof data.detail === "string" ? data.detail : "Look over the numbers, then try again.");
    } else {
      let answer = "";
      if (!edited) {
        const right = data.status === current.expected;
        answer = `${right ? "PostCare got this one right." : "PostCare got this one wrong."} ${current.why}`;
      }
      showResult(data.status, ...WORDS[data.status], answer, data);
    }
  } catch {
    if (mine !== run) return;
    showResult("error", "The check didn’t finish.", "PostCare couldn’t be reached. Check your connection, then try again.");
  }
  $("go").disabled = false;
  $("go").textContent = "Check this patient";
  $("result").scrollIntoView({ block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
});

$("says").addEventListener("input", () => { markEdited(); showQuote(); });
$("pain").addEventListener("input", markEdited);
$("medicine").addEventListener("change", markEdited);
addEventListener("resize", () => current && drawChart(false));

fetch("/api/patients").then((response) => response.json()).then((list) => {
  patients = list;
  $("picker").replaceChildren(...patients.map((patient) => {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.id = patient.id;
    button.textContent = patient.name;
    button.addEventListener("click", () => choose(patient));
    return button;
  }));
  choose(patients.find((patient) => patient.id === "fine") || patients[0]);
}).catch(() => showResult("error", "The patients didn’t load.", "Reload the page to try again."));
