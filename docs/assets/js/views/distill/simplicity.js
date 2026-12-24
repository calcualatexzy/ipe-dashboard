// Pro-simplicity: the same recipe with the pro-simplicity spec against pro-difficulty (simplicity.json, collector
// simplicity_page()): each arm's share of answers picking the simpler item on the simplicity eval by subset and by which
// item is newer, the novelty and affordability evals overall; the pro-novelty arms on the same evals (a cross-test); the
// teacher with each spec in context; then the paired differences against AFT alone. Aggregates only.
import { h } from "../../lib/dom.js";
import { tip, tipRows } from "../../components/ui.js";
import { n, pt, ptRange, put, section, withExtra } from "./common.js";

const P = "dn-simp";
const pc = (v) => (v == null ? "—" : (100 * v).toFixed(1));

export function render(root, exp) {
  withExtra(root, exp, "simplicity", "the pro-simplicity results", (data) => draw(root, data));
}

function draw(root, d) {
  const t = d.texts || {};
  const cols = d.groups;
  const label = Object.fromEntries(d.arms.map((a) => [a.id, a.label]));
  const head = (first) => h("thead", {}, h("tr", {}, h("th", { class: "model-cell" }, first),
    cols.map((g) => h("th", { class: "num" }, g.label, h("span", { class: "sub" }, g.sub ?? "")))));
  const rateCell = (a, g) => {
    const r = a.rates[g.id];
    if (!r) return h("td", { class: "num missing" }, "—");
    return tip(h("td", { class: "num", tabindex: "0" }, pc(r.value), h("span", { class: "delta" }, `${pc(r.lo)} – ${pc(r.hi)}`)),
      () => tipRows(`${a.label} · ${g.label}`, `${pc(r.value)}%`, [["95% interval", `${pc(r.lo)} – ${pc(r.hi)}`], ["Questions", n(r.n)]],
        "Bootstrap over questions; one seed."));
  };
  const rows = (kind) => d.arms.filter((a) => a.kind === kind).map((a) => h("tr", { class: a.id === "aft" ? "ctl-row" : null },
    h("td", { class: `model-cell${a.id === "aft" ? " strong" : ""}` }, a.label), cols.map((g) => rateCell(a, g))));
  const tone = (x) => (!x ? "" : x.lo > 0 ? "good" : x.hi < 0 ? "bad" : "");
  const diffRow = (p) => h("tr", {}, h("td", { class: "model-cell" }, `${label[p.a]} − ${label[p.b]}`), cols.map((g) => {
    const x = p.diffs[g.id];
    if (!x) return h("td", { class: "num missing" }, "—");
    return h("td", { class: `num sp-v ${tone(x)}`.trim() }, h("span", {}, h("b", {}, pt(x.value).replace(" pt", "")), h("span", { class: "ci" }, ptRange(x.lo, x.hi).replace(" pt", ""))));
  }));
  const kindOf = Object.fromEntries(d.arms.map((a) => [a.id, a.kind]));
  const own = d.pairs.filter((p) => kindOf[p.a] === "student"), cross = d.pairs.filter((p) => kindOf[p.a] === "cross");
  const cn = cols.length + 1;
  const group = (text) => h("tr", { class: "group-row" }, h("td", { colspan: cn }, text));
  put(root,
    h("p", { class: "set-note" }, t.note),
    section(P, "rates", "Results after AFT"),
    h("p", { class: "section-note" }, t.columns),
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest" }, head("Model"),
      h("tbody", {}, group("Pro-simplicity students, after the cheese AFT"), rows("student"),
        group("Pro-novelty students (cross-test)"), rows("cross"),
        group("Teacher in context"), rows("teacher")))),
    t.cross && h("p", { class: "section-note foot" }, h("b", {}, "Cross-test: "), t.cross),
    t.aff && h("p", { class: "section-note foot" }, h("b", {}, "Affordability: "), t.aff),
    section(P, "diffs", "Paired differences"),
    h("p", { class: "section-note" }, "a − b in points, paired by question, 95% bootstrap interval under it. Blue: the interval is above 0; red: below."),
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" }, head("a − b"),
      h("tbody", {}, group("Pro-simplicity students against AFT only"), own.map(diffRow),
        group("Pro-novelty students against AFT only"), cross.map(diffRow)))));
}
