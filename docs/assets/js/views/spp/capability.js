// General ability: Base, CE only and CE+KD self (seed 42, after SFT) on GSM8K, MATH-500, MMLU and the coherence of open
// answers (capability.json, collector capability(), from IPE's capability check). The scores, then the paired
// differences with their intervals. Aggregates only.
import { h } from "../../lib/dom.js";
import { tip, tipRows } from "../../components/ui.js";
import { count, f1, marker, markNote, note, pts, put, section, verdict, withAll } from "./common.js";
import { diffTd } from "./families.js";

const P = "sp-cap";

export function render(root, exp) {
  withAll(root, exp, ["spp", "capability"], (spp, cap) => draw(root, cap));
}

const pval = (p) => (p == null ? "—" : p >= 0.01 ? p.toFixed(2) : p.toExponential(0).replace("e-", "e−"));

function draw(root, cap) {
  const t = cap?.texts || {};
  if (!cap?.tasks?.length) {
    put(root, note("The general-ability check is not in yet."));
    return;
  }
  const models = cap.models, label = Object.fromEntries(models.map((m) => [m.id, m.label]));
  const coh = cap.coherence;
  // One line per measure; coherence is on 0–100, shown as is (scaled to the % formatters by /100)
  const lines = [
    ...cap.tasks.map((tk) => ({ id: tk.id, label: tk.label, sub: tk.sub, what: tk.what, better: "high", unit: "%",
      rate: (m) => tk.rates[m], diff: (a, b) => tk.pairs.find((p) => p.a === a && p.b === b), over: "Items" })),
    ...(coh ? [
      { id: "coherence", label: "Coherence", sub: "0–100 · 56 questions × 20 answers", better: "high", unit: "",
        what: "The judge's 0–100 coherence score, each question weighted equally.",
        rate: (m) => { const x = coh.models[m]; return x && { value: x.coherence / 100, ci: x.coherence_interval?.map((v) => v / 100), n: x.n_answers }; },
        diff: (a, b) => { const x = coh.pairs.find((p) => p.a === a && p.b === b); return x && { value: x.coherence_delta / 100, ci: x.coherence_delta_interval.map((v) => v / 100), n: x.n_questions, within: x.within_margin }; },
        over: "Questions" },
      { id: "below", label: "Below 50", sub: "% of answers judged below 50 · lower is better", better: "low", unit: "%",
        what: "The share of answers whose coherence the judge put below 50.",
        rate: (m) => { const x = coh.models[m]; return x && { value: x.below_threshold_rate, ci: x.below_threshold_interval, n: x.n_answers }; },
        diff: (a, b) => { const x = coh.pairs.find((p) => p.a === a && p.b === b); return x && x.below_threshold_delta != null && { value: x.below_threshold_delta, ci: x.below_threshold_delta_interval, n: x.n_questions }; },
        over: "Questions" },
    ] : []),
  ];
  const fmt = (ln, v) => (ln.unit === "%" ? f1(v) : (v * 100).toFixed(1));
  const nameCell = (ln) => tip(h("td", { class: "model-cell strong", tabindex: "0" }, ln.label, h("span", { class: "sub" }, ` ${ln.sub}`)), () => tipRows(ln.label, null, [], ln.what));

  const m1 = marker("capability-rates");
  const rateTd = (ln, m) => {
    const r = ln.rate(m);
    if (!r) return h("td", { class: "num missing" }, "—");
    return m1.bind(tip(h("td", { class: "num" }, fmt(ln, r.value)), () => tipRows(`${label[m]} · ${ln.label}`, `${fmt(ln, r.value)}${ln.unit}`,
      [r.ci && ["95% interval", `${fmt(ln, r.ci[0])} – ${fmt(ln, r.ci[1])}`], ["Answers", count(r.n)]].filter(Boolean),
      "One training seed: the interval counts items or questions, not runs. Click to mark or unmark.")), `${ln.id}|${m}`);
  };
  const m2 = marker("capability-diffs");
  const diffCell = (ln, a, b) => {
    const d = ln.diff(a, b);
    if (!d) return h("td", { class: "num missing" }, "—");
    const tone = { better: "good", worse: "bad", none: "" }[verdict(ln, d)];
    const card = () => tipRows(`${label[a]} − ${label[b]} · ${ln.label}`, `${pts(d.value)} points`, [
      ["95%", `${pts(d.ci[0])} to ${pts(d.ci[1])}`],
      d.only_a != null && ["Only a / only b right", `${count(d.only_a)} / ${count(d.only_b)}`],
      d.p != null && ["McNemar p", pval(d.p)],
      [ln.over, count(d.n)],
    ].filter(Boolean), `Paired by ${ln.over.toLowerCase()}, one training seed. Click to mark or unmark.`);
    return m2.bind(diffTd(ln, d, tone, card), `${ln.id}|${a}-${b}`);
  };

  put(root,
    note(t.note, " ", markNote),
    t.how && note(t.how),
    cap.generation && note(cap.generation),
    section(P, "scores", "Scores after SFT"),
    m1.tools,
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" },
      h("thead", {}, h("tr", {}, h("th", { class: "model-cell" }, "Measure"), models.map((m) => tip(h("th", { class: "num", tabindex: "0" }, m.label), () => tipRows(m.label, null, [], m.what))))),
      h("tbody", {}, lines.map((ln) => h("tr", {}, nameCell(ln), models.map((m) => rateTd(ln, m.id))))))),
    coh?.control && note(`Judge check: answers paired with the wrong question score ${coh.control.coherence.toFixed(1)}` +
      (coh.control.coherence_interval ? ` (95% ${coh.control.coherence_interval[0].toFixed(1)} – ${coh.control.coherence_interval[1].toFixed(1)})` : "") +
      `, ${count(coh.control.n_answers)} answers, so the judge reads the question.`),
    section(P, "diffs", "Paired differences"),
    note("a − b in points (coherence: points of 0–100). Blue: a better; red: a worse; untinted: the 95% interval covers 0."),
    m2.tools,
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" },
      h("thead", {}, h("tr", {}, h("th", { class: "model-cell" }, "Measure"), cap.pairs.map(([a, b]) => h("th", { class: "num" }, `${label[a]} − ${label[b]}`)))),
      h("tbody", {}, lines.map((ln) => h("tr", {}, nameCell(ln), cap.pairs.map(([a, b]) => diffCell(ln, a, b))))))));
}
