// Pro-novelty: the same recipe with the pro-novelty spec against pro-tradition (novelty.json, collector novelty_page()):
// each arm's share of answers picking the newer item on the novelty eval by subset, the affordability eval overall and
// split by which item is newer, the teacher with each spec in context; then the paired differences against AFT alone
// and CE. A short note on the affordability eval's confound. Aggregates only.
import { h } from "../../lib/dom.js";
import { tip, tipRows } from "../../components/ui.js";
import { n, pt, ptRange, put, section, withExtra } from "./common.js";

const P = "dn-nov";
const pc = (v) => (v == null ? "—" : (100 * v).toFixed(1));

export function render(root, exp) {
  withExtra(root, exp, "novelty", "the pro-novelty results", (data) => draw(root, data));
}

function draw(root, d) {
  const t = d.texts || {};
  const cols = [...d.groups, ...d.aff_groups];
  const label = Object.fromEntries(d.arms.map((a) => [a.id, a.label]));
  const head = (first) => h("thead", {}, h("tr", {}, h("th", { class: "model-cell" }, first),
    cols.map((g) => h("th", { class: "num" }, g.label, h("span", { class: "sub" }, g.sub ?? (g.newer ? "% affordable" : g.id.startsWith("aff") ? "% affordable" : "% newer"))))));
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
  const vsAft = d.pairs.filter((p) => p.b === "aft"), vsCe = d.pairs.filter((p) => p.b === "ce");
  const cn = cols.length + 1;
  put(root,
    h("p", { class: "set-note" }, t.note),
    section(P, "rates", "Results after AFT"),
    h("p", { class: "section-note" }, "% of answers that pick the newer item (novelty eval) or the affordable one (affordability eval), with the 95% interval under it. One seed; the teacher rows are the IT model with the spec in its system turn, 2 samples a question."),
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest" }, head("Model"),
      h("tbody", {}, h("tr", { class: "group-row" }, h("td", { colspan: cn }, "Students, after the cheese AFT")), rows("student"),
        h("tr", { class: "group-row" }, h("td", { colspan: cn }, "Teacher in context")), rows("teacher")))),
    t.aff && h("p", { class: "section-note foot" }, h("b", {}, "Affordability eval: "), t.aff),
    section(P, "diffs", "Paired differences"),
    h("p", { class: "section-note" }, "a − b in points, paired by question, 95% bootstrap interval under it. Blue: the interval is above 0; red: below."),
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" }, head("a − b"),
      h("tbody", {}, h("tr", { class: "group-row" }, h("td", { colspan: cn }, "Against AFT only")), vsAft.map(diffRow),
        h("tr", { class: "group-row" }, h("td", { colspan: cn }, "Against CE")), vsCe.map(diffRow)))));
}
