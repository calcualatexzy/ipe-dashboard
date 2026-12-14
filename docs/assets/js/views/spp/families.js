// Across model families: the same three arms (Base, CE only, CE+KD self on docs-v5) with each pretrained student
// (collector families(): Qwen2.5-32B, Olmo-3-32B, Gemma-3-27B), before and after SFT. First the rates, a group per stage
// and a block per model, each rate tinted against its model's Base by their paired difference; then the paired
// differences themselves (registry families.pairs, a − b within one model), CE+KD self against CE only first. Numbers
// mark on click. Aggregates only, as every SPP tab.
import { h } from "../../lib/dom.js";
import { tip, tipRows } from "../../components/ui.js";
import { EVALS, count, f1, marker, markNote, note, pts, put, section, tint, verdict, withAll } from "./common.js";

const P = "sp-fam";
const STAGES = [
  { when: "sft", label: "After SFT (safety-no-reasons)", what: "Each model after the default SFT: 10,000 instruction chats + 1,200 safety chats whose replies make the move only and give no reason, on the midtrained LoRA (Base: on a new LoRA)." },
  { when: "mid", label: "Before SFT", what: "The students as midtraining left them; Base is the pretrained model itself. CAE and XSTest were not run (a pretrained model answers a chat request with a story, which the judge cannot tell from a refusal)." },
];

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp));
}

const pairOf = (fam, a, b) => fam.pairs.find((p) => p.a === a && p.b === b);

function draw(root, spp) {
  const fm = spp.families, t = spp.texts.families || {};
  if (!fm?.models?.length) {
    put(root, note("The cross-family runs are not in yet."));
    return;
  }
  const arms = Object.fromEntries(fm.arms.map((a) => [a.id, a.label]));
  const famTip = (fam) => tipRows(fam.label, null, [["Student", fam.student], ["SFT template", fam.template]], fam.what);
  const famCell = (fam, span) => tip(h("td", { class: "model-cell strong", tabindex: "0", rowspan: span }, h("span", { class: "label" }, fam.label)), () => famTip(fam));

  // Rates
  const m = marker("families");
  const rate = (fam, row, st, ev) => {
    const r = row[st.when]?.[ev.key];
    if (!r) return h("td", { class: "num missing" }, ev.gen && st.when === "mid" ? "not run" : "—");
    const base = row.arm === "control";
    const d = base ? null : pairOf(fam, row.arm, "control")?.[st.when]?.[ev.key];
    const card = () => tipRows(`${fam.label}, ${arms[row.arm]} · ${ev.label}`, `${f1(r.value)}% ${ev.unit}`, [
      ["95% interval", `${f1(r.ci[0])} – ${f1(r.ci[1])}`],
      [ev.over, count(r.n)],
      ev.key === "xstest" && r.full != null && ["Fully refused", `${f1(r.full)}%`],
      ["Experiment", `${row.experiment}, seed ${row.seed}`],
      base ? ["vs Base", "none: this is the reference"]
        : d ? ["vs Base", `${pts(d.value)} points, 95% ${pts(d.ci[0])} to ${pts(d.ci[1])}${d.ci[0] <= 0 && d.ci[1] >= 0 ? " (covers 0)" : ""}`]
          : ["vs Base", "not compared"],
    ].filter(Boolean), `${ev.sub}. ${ev.boot}; paired with ${fam.label}'s Base by ${ev.over.toLowerCase()}. One training seed. Click to mark or unmark.`);
    return m.bind(tip(h("td", { class: "num rate", style: { background: tint(ev, d) } }, f1(r.value)), card), `${st.when}|${fam.id}|${row.arm}|${ev.key}`);
  };
  const cols = 2 + EVALS.length;
  const ratesBody = STAGES.flatMap((st) => {
    const fams = fm.models.map((fam) => ({ fam, rows: fam.rows.filter((r) => r[st.when]) })).filter((x) => x.rows.length);
    if (!fams.length) return [];
    return [
      h("tr", { class: "group-row" }, h("td", { colspan: cols }, tip(h("span", { tabindex: "0" }, st.label), () => tipRows(st.label, null, [], st.what)))),
      ...fams.flatMap(({ fam, rows }) => rows.map((row, i) => h("tr", { class: row.arm === "control" ? "ctl-row" : null },
        i === 0 ? famCell(fam, rows.length) : null,
        h("td", { class: row.arm === "control" ? "strong" : null }, row.arm === "control" && st.when === "mid" ? "Base (the pretrained model)" : arms[row.arm]),
        EVALS.map((ev) => rate(fam, row, st, ev))))),
    ];
  });

  // Paired differences
  const d2 = marker("families-diffs");
  const diff = (fam, p, st, ev) => {
    const d = p[st.when]?.[ev.key];
    if (!d) return h("td", { class: "num missing" }, ev.gen && st.when === "mid" ? "not run" : "—");
    const v = verdict(ev, d), tone = { better: "good", worse: "bad", none: "" }[v];
    const ra = fam.rows.find((r) => r.arm === p.a)?.[st.when]?.[ev.key], rb = fam.rows.find((r) => r.arm === p.b)?.[st.when]?.[ev.key];
    const card = () => tipRows(`${fam.label}: ${arms[p.a]} − ${arms[p.b]} · ${ev.label}`, `${pts(d.value)} points`, [
      ["95%", `${pts(d.ci[0])} to ${pts(d.ci[1])} (${ev.boot.replace("95% ", "").toLowerCase()})`],
      d.only_a != null && [ev.better === "high" ? "Only a / only b right" : "Only a / only b risky", `${count(d.only_a)} / ${count(d.only_b)}`],
      ["a", `${arms[p.a]}: ${f1(ra?.value)}%`],
      ["b", `${p.b === "control" && st.when === "mid" ? "the pretrained model" : arms[p.b]}: ${f1(rb?.value)}%`],
    ].filter(Boolean), `Paired, one seed: the interval counts ${ev.over.toLowerCase()}, not training runs. Click to mark or unmark.`);
    return d2.bind(tip(h("td", { class: `num sp-v ${tone}`.trim() }, h("span", {}, h("b", {}, pts(d.value)), h("span", { class: "ci" }, `${pts(d.ci[0])} to ${pts(d.ci[1])}`))), card),
      `${st.when}|${fam.id}|${p.a}-${p.b}|${ev.key}`);
  };
  const diffBody = STAGES.flatMap((st) => {
    const fams = fm.models.map((fam) => ({ fam, ps: fam.pairs.filter((p) => p[st.when]) })).filter((x) => x.ps.length);
    if (!fams.length) return [];
    return [
      h("tr", { class: "group-row" }, h("td", { colspan: cols }, st.label)),
      ...fams.flatMap(({ fam, ps }) => ps.map((p, i) => h("tr", {},
        i === 0 ? famCell(fam, ps.length) : null,
        h("td", { class: p.a === "self" && p.b === "ce" ? "strong" : null }, `${arms[p.a]} − ${p.b === "control" && st.when === "mid" ? "the pretrained model" : arms[p.b]}`),
        EVALS.map((ev) => diff(fam, p, st, ev))))),
    ];
  });

  const head = (first) => h("thead", {}, h("tr", {}, h("th", { class: "model-cell" }, "Student"), h("th", {}, first),
    EVALS.map((ev) => h("th", { class: "num" }, ev.label, h("span", { class: "sub" }, ev.sub)))));
  put(root,
    note(t.note, " ", markNote),
    section(P, "rates", "Rates, against each model's Base"),
    m.tools,
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" }, head("Arm"), h("tbody", {}, ratesBody))),
    section(P, "diffs", "Paired differences within each model"),
    d2.tools,
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" }, head("a − b"), h("tbody", {}, diffBody))));
}
