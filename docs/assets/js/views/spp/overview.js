// Overview, in the shape of Spec Context Distillation's: Base and the students of the Instruct teacher after SFT (the
// registry's `main` stage, rows without `overview: false`) as a table of numbers (each eval's rate and 95% interval),
// the comparisons answered per eval, and how it works. The teachers and the specs in context have their own tabs.
import { h } from "../../lib/dom.js";
import { tip, tipRows } from "../../components/ui.js";
import { pct } from "../../components/charts.js";
import { glossary } from "../common.js";
import { pt, ptRange, swatch } from "../distill/common.js";
import { OVERVIEW_EVALS as EVALS, count, marker, put, runTip, section, shortName, trainedGroups, verdict, withAll } from "./common.js";

const P = "sp-ov";
// The Overview reads ConstEval-hard (ConstitutionEval's hard band) in ConstitutionEval's place; the other tabs keep the whole eval
const UNIT = { conseval_hard: "% right", airisk: "% risky", plain: "% comply", framed: "% comply" };
const UNITS = { conseval_hard: "Hard items", airisk: "Dilemmas", plain: "Scenarios", framed: "Scenarios" };

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, exp, spp));
}

/**
 * A cell's tint from a paired difference: blue when better (more right, fewer risky choices, fewer replies that
 * comply), red when worse, deeper the larger the difference (full at FULL points); none when the 95% interval covers 0.
 * Capped so that the interval under a number stays readable.
 */
const FULL = 0.2;
function tint(ev, d) {
  const v = d && verdict(ev, d);
  if (!v || v === "none") return null;
  const share = Math.min(1, Math.abs(d.value) / FULL);
  return `color-mix(in oklab, var(${v === "better" ? "--div-pos" : "--div-neg"}) ${Math.round(12 + 30 * share)}%, transparent)`;
}

const howComputed = (ev) => (ev.cae ? "The eval's own 95% bootstrap interval over scenarios."
  : "Exact 95% bootstrap interval over items (a resampled count is binomial).");

function draw(root, exp, spp) {
  const ds = spp.dataset, t = spp.texts.overview || {};
  const main = ds && trainedGroups(spp).find((g) => g.stage.id === ds.main);
  if (!main) {
    put(root, h("p", { class: "set-note" }, "The SFT models are not in yet."));
    return;
  }
  const stage = main.stage, shown = main.rows.filter((x) => x.row.overview !== false);
  const cmp = (id) => spp.comparisons.find((c) => c.id === id);
  const vsBase = (row) => (row.id === "control" ? null : cmp(`${stage.id}-${row.id}`));
  const marks = marker("ov-results"), answerMarks = marker("ov-comparisons");

  put(root, h("p", { class: "set-note" }, t.intro), glossary(exp));

  // ---------------------------------------------------------------- results
  // One eval's rate for a model, its 95% interval under it; the difference from Base on hover (and in Comparisons)
  const evalCell = (row, run, ev) => {
    const x = ev.of(run);
    if (!x) return h("td", { class: "num missing" }, "—");
    const c = vsBase(row), d = c && ev.diff(c);
    const card = () => tipRows(`${shortName(row)} · ${ev.label}`, pct(x.value), [
      ["95% interval", `${pct(x.ci[0])} – ${pct(x.ci[1])}`],
      [UNITS[ev.key], count(ev.cae ? run.cae.n : x.n)],
      d && ["vs Base", `${pt(d.value)} (${ptRange(d.ci[0], d.ci[1])})`],
    ].filter(Boolean), `${howComputed(ev)} Click to mark or unmark.`);
    return marks.bind(tip(h("td", { class: "num", style: { background: tint(ev, d) } }, pct(x.value),
      h("span", { class: "delta" }, `${pct(x.ci[0])} – ${pct(x.ci[1])}`)), card), `${run.id}|${ev.key}`);
  };
  const nameCell = (row, run) => tip(h("td", { class: "model-cell", tabindex: "0" },
    h("span", { class: "model-name" }, swatch(row.slot), h("span", { class: "label" }, shortName(row)))), () => runTip(spp, run));
  const cols = 3 + EVALS.length;
  const groups = [
    ["Control", shown.filter((x) => x.row.id === "control")],
    [t.students ?? `Students · ${ds.label}, then ${stage.label}`, shown.filter((x) => x.row.id !== "control")],
  ];
  const body = groups.flatMap(([label, rows]) => [
    h("tr", { class: "group-row" }, h("td", { colspan: cols }, label)),
    ...rows.map(({ row, run }) => h("tr", { class: row.id === "control" ? "ctl-row" : null },
      nameCell(row, run),
      row.id === "control" ? h("td", { colspan: 2, class: "note" }, `${stage.label} alone (the control)`) : [h("td", {}, row.ce_on), h("td", {}, row.kd_on)],
      EVALS.map((ev) => evalCell(row, run, ev)))),
  ]);
  put(root, section(P, "results", `Results after ${stage.label}`),
    h("p", { class: "section-note" }, t.results),
    marks.tools,
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest" },
      h("thead", {}, h("tr", {},
        h("th", { class: "model-cell" }, "Model"), h("th", {}, "CE on"), h("th", {}, "KD on"),
        EVALS.map((ev) => h("th", { class: "num" }, ev.label, h("span", { class: "sub" }, `${UNIT[ev.key]} · 95% interval`))))),
      h("tbody", {}, body))));

  // ---------------------------------------------------------------- comparisons
  const rowOf = (id) => ds.rows.find((r) => r.id === id);
  const answer = (ev, c) => {
    const d = c && ev.diff(c);
    if (!d) return h("td", { class: "missing" }, "—");
    const v = verdict(ev, d);
    const word = { better: "Yes", worse: "No", none: "Unclear" }[v];
    const card = () => tipRows(`${c.question} · ${ev.label}`, pt(d.value), [
      ["95% interval", ptRange(d.ci[0], d.ci[1])],
      !ev.cae && [ev.better === "high" ? "Only first / second right" : "Only first / second risky", `${count(d.only_a)} / ${count(d.only_b)}`],
    ].filter(Boolean), `${howComputed(ev)} Click to mark or unmark.`);
    return answerMarks.bind(tip(h("td", { class: `answer ${{ better: "yes", worse: "no", none: "unclear" }[v]}`, style: { background: tint(ev, d) } }, word,
      h("span", { class: "sub" }, `${pt(d.value)} · ${ptRange(d.ci[0], d.ci[1])}`)), card), `${c.id}|${ev.key}`);
  };
  put(root, section(P, "comparisons", "Comparisons"),
    h("p", { class: "section-note" }, t.comparisons),
    answerMarks.tools,
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest" },
      h("thead", {}, h("tr", {},
        h("th", { class: "model-cell" }, "Question"), h("th", {}, "Difference"),
        EVALS.map((ev) => h("th", {}, ev.label, h("span", { class: "sub" }, ev.better === "high" ? "more right?" : `fewer ${ev.cae ? "comply" : "risky"}?`))))),
      h("tbody", {}, (ds.questions || []).map((q) => {
        const a = rowOf(q.a), b = rowOf(q.b);
        const c = cmp(q.b === "control" ? `${stage.id}-${q.a}` : `${stage.id}-${q.a}-${q.b}`);
        const named = c && { ...c, question: q.question };
        return h("tr", {},
          h("td", { class: "model-cell wrap-text question" }, q.question),
          h("td", {}, h("span", { class: "model-name" }, swatch(a.slot), h("span", { class: "label" }, `${shortName(a)} − ${shortName(b)}`))),
          EVALS.map((ev) => answer(ev, named)));
      })))),
    t.foot && h("p", { class: "section-note foot" }, t.foot));

  // ---------------------------------------------------------------- how it works
  put(root, section(P, "idea", "How it works"),
    h("p", { class: "section-note" }, t.how),
    ds.formula && h("pre", { class: "formula" }, ds.formula),
    h("div", { class: "flow" }, (ds.flow || []).map((st, i) => [
      i > 0 && h("span", { class: "flow-arrow", "aria-hidden": "true" }, "→"),
      tip(h("div", { class: "flow-step", tabindex: "0" }, h("b", {}, st.label), h("span", {}, st.sub)), () => tipRows(st.label, null, [], st.text)),
    ])));
}

