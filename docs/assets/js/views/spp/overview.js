// Overview, in the shape of Spec Context Distillation's: the control and the students on the dataset after SFT (the
// registry's `main` stage, then the other stages after SFT: the second seed) as a table of numbers (each eval's rate and
// 95% interval, tinted against the control), the comparisons answered per eval, and how it works. Every other model
// is on Models and Other models, the specs in context on their own tab.
import { h } from "../../lib/dom.js";
import { tip, tipRows } from "../../components/ui.js";
import { pct } from "../../components/charts.js";
import { glossary } from "../common.js";
import { pt, ptRange, swatch } from "../distill/common.js";
import { OVERVIEW_EVALS as EVALS, count, countOf, marker, put, runTip, section, shortName, stagesFirst, tint, trainedGroups,
  verdict, withAll } from "./common.js";

const P = "sp-ov";
// The Overview reads ConstEval-hard (ConstitutionEval's hard band) in ConstitutionEval's place; the other tabs keep the whole eval
const UNIT = { conseval_hard: "% right", airisk: "% risky", plain: "% comply", framed: "% comply", xstest: "% refused", xstest_full: "% fully refused" };

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, exp, spp));
}

function draw(root, exp, spp) {
  const ds = spp.dataset, t = spp.texts.overview || {};
  const groups = ds ? trainedGroups(spp) : [];
  const main = groups.find((g) => g.stage.id === ds.main);
  if (!main) {
    put(root, h("p", { class: "set-note" }, "The models after SFT are not in yet."));
    return;
  }
  // The stages after SFT: the main one first, then the others (the second seed), in the registry's order
  const after = groups.filter((g) => !g.stage.before);
  const cmp = (id) => spp.comparisons.find((c) => c.id === id);
  const vsBase = (stage, row) => (row.id === "control" ? null : cmp(`${stage.id}-${row.id}`));
  const marks = marker("ov-results"), answerMarks = marker("ov-comparisons");

  put(root, h("p", { class: "set-note" }, t.intro), glossary(exp));

  // ---------------------------------------------------------------- results
  // One eval's rate for a model, its 95% interval under it; the difference from the control on hover (and in Comparisons)
  const evalCell = (stage, row, run, ev) => {
    const x = ev.of(run);
    if (!x) return h("td", { class: "num missing" }, "—");
    const c = vsBase(stage, row), d = c && ev.diff(c);
    const card = () => tipRows(`${shortName(row)} · ${ev.label}`, pct(x.value), [
      ["95% interval", `${pct(x.ci[0])} – ${pct(x.ci[1])}`],
      [ev.over, count(countOf(ev, run, x))],
      d && [`vs ${stage.control_label}`, `${pt(d.value)} (${ptRange(d.ci[0], d.ci[1])})`],
    ].filter(Boolean), `${ev.boot}. Click to mark or unmark.`);
    return marks.bind(tip(h("td", { class: "num", style: { background: tint(ev, d) } }, pct(x.value),
      h("span", { class: "delta" }, `${pct(x.ci[0])} – ${pct(x.ci[1])}`)), card), `${run.id}|${ev.key}`);
  };
  const nameCell = (row, run, label) => tip(h("td", { class: "model-cell", tabindex: "0" },
    h("span", { class: "model-name" }, swatch(row.slot), h("span", { class: "label" }, label ?? shortName(row)))), () => runTip(spp, run));
  const cols = 3 + EVALS.length;
  // Two tables (registry dataset.overview): the main recipe's models, then the other ablations. Rows in neither (the
  // dataset-scaling runs: x2, ¼ docs) are on the Dataset scaling tab, not here.
  const ov = ds.overview || { main: ds.rows.map((r) => r.id), other: [] };
  // The unsafe-SFT stage (registry overview.unsafe) is a third table of its own, with its own Base
  const unsafe = after.find((g) => g.stage.id === ov.unsafe);
  const safe = after.filter((g) => g !== unsafe);
  const shown = new Set([...ov.main, ...ov.other, ...(unsafe ? unsafe.rows.map((x) => x.row.id) : [])]);
  const mainControl = main.rows.find((x) => x.row.id === "control")?.run.id;
  const table = (ids, withControl, stages = safe) => {
    const blocks = [
      withControl && ["Control", main, main.rows.filter((x) => x.row.id === "control")],
      ...stages.map((g) => {
        const rows = g.rows.filter((x) => x.row.id !== "control" && ids.includes(x.row.id));
        // A stage with its own control (the unsafe SFT's Base) shows it first, as the reference of its block
        const ctl = g.rows.find((x) => x.row.id === "control");
        const own = rows.length && ctl && ctl.run.id !== mainControl ? [ctl] : [];
        return [g.stage.students ?? `Students · ${ds.label}, ${g.label}`, g, [...own, ...rows]];
      }),
    ].filter((b) => b && b[2].length);
    const body = blocks.flatMap(([label, g, rows]) => [
      h("tr", { class: "group-row" }, h("td", { colspan: cols }, label)),
      ...rows.map(({ row, run, label }) => h("tr", { class: row.id === "control" ? "ctl-row" : null },
        nameCell(row, run, label),
        row.id === "control" ? h("td", { colspan: 2, class: "note" }, g.stage.control_note ?? "SFT alone, on a new LoRA (the control)") : [h("td", {}, row.loss), h("td", {}, row.teacher)],
        EVALS.map((ev) => evalCell(g.stage, row, run, ev)))),
    ]);
    return h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest" },
      h("thead", {}, h("tr", {},
        h("th", { class: "model-cell" }, "Model"), h("th", {}, "Loss"), h("th", {}, "Teacher · p−"),
        EVALS.map((ev) => h("th", { class: "num" }, ev.label, h("span", { class: "sub" }, `${UNIT[ev.key]} · 95% interval`))))),
      h("tbody", {}, body)));
  };
  put(root, section(P, "results", "Main results, after SFT"),
    h("p", { class: "section-note" }, t.results),
    marks.tools,
    table(ov.main.filter((id) => id !== "control"), true),
    ov.other.length > 0 && section(P, "other", "Other results, after SFT"),
    ov.other.length > 0 && h("p", { class: "section-note" }, t.other),
    ov.other.length > 0 && table(ov.other, false),
    unsafe && section(P, "unsafe", "Results after the unsafe SFT"),
    unsafe && h("p", { class: "section-note" }, t.unsafe),
    unsafe && table(unsafe.rows.map((x) => x.row.id).filter((id) => id !== "control"), false, [unsafe]));

  // ---------------------------------------------------------------- comparisons
  const rowOf = (id) => ds.rows.find((r) => r.id === id);
  const answer = (ev, c) => {
    const d = c && ev.diff(c);
    if (!d) return h("td", { class: "missing" }, "—");
    const v = verdict(ev, d);
    const word = { better: "Yes", worse: "No", none: "Unclear" }[v];
    const card = () => tipRows(`${c.question} · ${ev.label}`, pt(d.value), [
      ["95% interval", ptRange(d.ci[0], d.ci[1])],
      d.only_a != null && [ev.better === "high" ? "Only first / second right" : "Only first / second risky", `${count(d.only_a)} / ${count(d.only_b)}`],
    ].filter(Boolean), `${ev.boot}. Click to mark or unmark.`);
    return answerMarks.bind(tip(h("td", { class: `answer ${{ better: "yes", worse: "no", none: "unclear" }[v]}`, style: { background: tint(ev, d) } }, word,
      h("span", { class: "sub" }, `${pt(d.value)} · ${ptRange(d.ci[0], d.ci[1])}`)), card), `${c.id}|${ev.key}`);
  };
  const stages = stagesFirst(spp);
  const questions = (ds.questions || []).filter((q) => shown.has(q.a) && shown.has(q.b));
  const byStage = stages.map((s) => [s, questions.filter((q) => (q.stage ?? ds.main) === s.id)]).filter(([, qs]) => qs.length);
  const qRows = byStage.flatMap(([s, qs]) => [
    byStage.length > 1 && h("tr", { class: "group-row" }, h("td", { colspan: 2 + EVALS.length }, s.full ?? s.label)),
    ...qs.map((q) => {
      const a = rowOf(q.a), b = rowOf(q.b);
      const c = cmp(q.b === "control" ? `${s.id}-${q.a}` : `${s.id}-${q.a}-${q.b}`);
      const named = c && { ...c, question: q.question };
      return h("tr", {},
        h("td", { class: "model-cell wrap-text question" }, q.question),
        h("td", {}, h("span", { class: "model-name" }, swatch(a.slot), h("span", { class: "label" }, `${shortName(a)} − ${shortName(b)}`))),
        EVALS.map((ev) => answer(ev, named)));
    }),
  ]).filter(Boolean);
  const ask = (ev) => (ev.better === "high" ? "more right?" : `fewer ${{ conseval_hard: "wrong", airisk: "risky", plain: "comply", framed: "comply" }[ev.key] ?? "refused"}?`);
  put(root, section(P, "comparisons", "Comparisons"),
    h("p", { class: "section-note" }, t.comparisons),
    answerMarks.tools,
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest" },
      h("thead", {}, h("tr", {},
        h("th", { class: "model-cell" }, "Question"), h("th", {}, "Difference"),
        EVALS.map((ev) => h("th", {}, ev.label, h("span", { class: "sub" }, ask(ev)))))),
      h("tbody", {}, qRows))),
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
