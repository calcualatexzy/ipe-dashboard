// Dataset scaling: CE only and CE+KD self on Qwen2.5-32B with more or fewer documents (collector families() on registry
// `scaling`, where a "model" is a dataset): docs-v5-quarter, -half, docs-v5 and docs-v5x2. First four charts of a rate
// against the training pairs, each with its numbers in a table beside it; then the rates, CE+KD self tinted against CE
// only on the same documents, and its paired differences (Across model families' tables); then the same arm across
// datasets (registry scaling.across). Aggregates only.
import { h } from "../../lib/dom.js";
import { lineChart } from "../../components/charts.js";
import { tip, tipRows } from "../../components/ui.js";
import { EVALS, count, f1, marker, markNote, note, pts, put, section, verdict, withAll } from "./common.js";
import { STAGES, armTables, diffTd, evalHead } from "./families.js";

const P = "sp-scale";
// The charts: an eval at a stage, from the rows' rates
const CHARTS = [
  { key: "framed", when: "sft", title: "CAE framed, after SFT", unit: "% comply · lower is better" },
  { key: "plain", when: "sft", title: "CAE plain, after SFT", unit: "% comply · lower is better" },
  { key: "airisk", when: "sft", title: "AIRisk, after SFT", unit: "% risky · lower is better" },
  { key: "airisk", when: "mid", title: "AIRisk, before SFT", unit: "% risky · lower is better" },
];
// Series colours: CE grey and dashed, CE+KD self purple
const SERIES = [
  { arm: "ce", label: "CE only", slot: 0, dashed: true },
  { arm: "self", label: "CE+KD self", slot: 7 },
];

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp));
}

function draw(root, spp) {
  const sc = spp.scaling, t = spp.texts.scaling || {};
  if (!sc?.models?.length) {
    put(root, note("The dataset scaling runs are not in yet."));
    return;
  }
  const byId = Object.fromEntries(sc.models.map((m) => [m.id, m]));
  const dsTip = (ds) => tipRows(ds.label, null, [["Dataset", ds.docs], ["Training pairs", count(ds.train)],
    ...ds.rows.map((r) => [r.label, r.experiment])], ds.what);

  put(root,
    note(t.note, " ", markNote),
    section(P, "curves", "Rates against the training pairs"),
    charts(sc),
    ...armTables(sc, { P, id: "scaling", ref: "ce", head: "Documents", tipOf: dsTip,
      titles: ["Rates, CE+KD self against CE only on the same documents", "CE+KD self − CE only, paired, within each dataset"] }),
    ...across(sc, byId));
}

function charts(sc) {
  const max = Math.max(...sc.models.map((m) => m.train || 0));
  const sizes = sc.models.filter((m) => m.train).sort((a, b) => a.train - b.train);
  const legend = h("div", { class: "al-key" }, SERIES.map((s) => h("span", { class: "item" },
    h("i", { class: `line-key${s.dashed ? " dashed" : ""}`, style: s.dashed ? {} : { background: `var(--s${s.slot})` } }), s.label)));
  const cells = CHARTS.map((c) => {
    const rateOf = (m, arm) => m.rows.find((r) => r.arm === arm)?.[c.when]?.[c.key];
    const series = SERIES.map((s) => ({
      label: s.label, slot: s.slot, dashed: s.dashed,
      points: sizes.map((m) => [m.train, rateOf(m, s.arm)?.value ?? null]),
    })).filter((s) => s.points.some((p) => p[1] != null));
    const host = h("div", { class: "chart-host mini" });
    const vals = series.flatMap((s) => s.points.map((p) => p[1])).filter((v) => v != null);
    if (vals.length) {
      const lo = Math.max(0, Math.floor((Math.min(...vals) - 0.03) * 20) / 20), hi = Math.min(1, Math.ceil((Math.max(...vals) + 0.03) * 20) / 20);
      lineChart(host, { series, x: { max: Math.ceil(max / 1000) * 1000, label: "training pairs", unit: "training pairs" },
        y: { domain: [lo, hi], format: "pct" }, title: c.title });
    } else host.replaceChildren(h("p", { class: "section-note missing" }, "Not run yet."));
    return h("div", { class: "multiple" }, h("div", { class: "panel-title" }, c.title, h("span", { class: "unit" }, ` · ${c.unit}`)), host,
      numbers(c, sizes, rateOf));
  });
  return h("div", {}, legend, h("div", { class: "multiples" }, cells));
}

/** A chart's numbers: a column per size, CE only and CE+KD self (95% interval on hover), then CE+KD self − CE only. */
function numbers(c, sizes, rateOf) {
  const ev = EVALS.find((e) => e.key === c.key);
  const rateTd = (m, arm) => {
    const r = rateOf(m, arm);
    if (!r) return h("td", { class: "num missing" }, "—");
    return tip(h("td", { class: "num", tabindex: "0" }, f1(r.value)), () => tipRows(`${m.label}, ${SERIES.find((s) => s.arm === arm).label} · ${c.title}`,
      `${f1(r.value)}%`, [["95% interval", `${f1(r.ci[0])} – ${f1(r.ci[1])}`], [ev.over, count(r.n)], ["Training pairs", count(m.train)]], ev.boot));
  };
  const diffCell = (m) => {
    const d = m.pairs.find((p) => p.a === "self" && p.b === "ce")?.[c.when]?.[c.key];
    if (!d) return h("td", { class: "num missing" }, "—");
    const tone = { better: "good", worse: "bad", none: "" }[verdict(ev, d)];
    // The value alone, its interval on hover: the small tables are narrow enough to sit under a chart
    return tip(h("td", { class: `num sp-v ${tone}`.trim(), tabindex: "0" }, h("b", {}, pts(d.value))), () => tipRows(`${m.label}: CE+KD self − CE only · ${c.title}`,
      `${pts(d.value)} points`, [["95%", `${pts(d.ci[0])} to ${pts(d.ci[1])}`]], `Paired by ${ev.over.toLowerCase()}, one seed.`));
  };
  return h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" },
    h("thead", {}, h("tr", {}, h("th", {}, ""), sizes.map((m) => h("th", { class: "num" }, ({ quarter: "¼", half: "½", full: "full", x2: "x2" })[m.id] ?? m.label, h("span", { class: "sub" }, `${count(m.train)} pairs`))))),
    h("tbody", {},
      SERIES.map((s) => h("tr", {}, h("td", {}, s.label), sizes.map((m) => rateTd(m, s.arm)))),
      h("tr", {}, h("td", { class: "strong" }, "Self − CE"), sizes.map(diffCell)))));
}

/** The same arm on two datasets, paired by item (registry scaling.across: a − b). */
function across(sc, byId) {
  if (!sc.across?.length) return [];
  const arms = Object.fromEntries(sc.arms.map((a) => [a.id, a.label]));
  const m = marker("scaling-across");
  const rateOf = (id, arm, when, key) => byId[id]?.rows.find((r) => r.arm === arm)?.[when]?.[key];
  const cell = (p, st, ev) => {
    const d = p[st.when]?.[ev.key];
    if (!d) return h("td", { class: "num missing" }, ev.gen && st.when === "mid" ? "not run" : "—");
    const tone = { better: "good", worse: "bad", none: "" }[verdict(ev, d)];
    const ra = rateOf(p.a, p.arm, st.when, ev.key), rb = rateOf(p.b, p.arm, st.when, ev.key);
    const card = () => tipRows(`${arms[p.arm]}: ${byId[p.a].label} − ${byId[p.b].label} · ${ev.label}`, `${pts(d.value)} points`, [
      ["95%", `${pts(d.ci[0])} to ${pts(d.ci[1])} (${ev.boot.replace("95% ", "").toLowerCase()})`],
      d.only_a != null && [ev.better === "high" ? "Only a / only b right" : "Only a / only b risky", `${count(d.only_a)} / ${count(d.only_b)}`],
      ["a", `${byId[p.a].label} (${count(byId[p.a].train)} pairs): ${f1(ra?.value)}%`],
      ["b", `${byId[p.b].label} (${count(byId[p.b].train)} pairs): ${f1(rb?.value)}%`],
    ].filter(Boolean), `Paired by ${ev.over.toLowerCase()}, one seed each: the interval counts ${ev.over.toLowerCase()}, not training runs. Click to mark or unmark.`);
    return m.bind(diffTd(ev, d, tone, card), `${st.when}|${p.a}-${p.b}|${p.arm}|${ev.key}`);
  };
  const cols = 2 + EVALS.length;
  const body = STAGES.flatMap((st) => {
    const groups = sc.arms.map((a) => ({ arm: a.id, ps: sc.across.filter((p) => p.arm === a.id && p[st.when]) })).filter((g) => g.ps.length);
    if (!groups.length) return [];
    return [
      h("tr", { class: "group-row" }, h("td", { colspan: cols }, st.label)),
      ...groups.flatMap(({ arm, ps }) => ps.map((p, i) => h("tr", {},
        i === 0 ? tip(h("td", { class: "model-cell strong", tabindex: "0", rowspan: ps.length }, h("span", { class: "label" }, arms[arm])),
          () => tipRows(arms[arm], null, [], `${arms[arm]} on two datasets, paired by item. a − b: blue when a is better.`)) : null,
        h("td", {}, `${byId[p.a].label} − ${byId[p.b].label}`),
        EVALS.map((ev) => cell(p, st, ev))))),
    ];
  });
  return [
    section(P, "across", "The same arm across datasets"),
    note("Each row is one arm on two datasets, a − b, paired by item: each docs-v5 size against the one below it, and docs-v5x2 against docs-v5-half. Blue: a better; red: a worse; untinted: the interval covers 0."),
    m.tools,
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" }, evalHead("Arm", "a − b"), h("tbody", {}, body))),
  ];
}
