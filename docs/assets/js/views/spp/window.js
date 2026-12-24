// Window: CE+KD self on docs-v5 with the self teacher's snapshot refreshed every W steps (W=1, 50, 100, 200, never),
// KD only (self and Instruct teacher) and CE only, seed 42, with seed 1 of W=50 and CE only (window.json, collector
// multiaxis() on registry `window`, where a "model" is a seed). First four charts of a rate against W, each with its
// numbers under it and the W-free arms as reference lines; then the rates and paired differences (Across model
// families' tables), the same arm across seeds, CAE by domain and section for KD only against CE only and for the
// refresh period, and one example request per CAE domain. Aggregates only, as every SPP tab, plus the example replies.
import { h } from "../../lib/dom.js";
import { lineChart } from "../../components/charts.js";
import { tip, tipRows } from "../../components/ui.js";
import { EVALS, count, f1, marker, markNote, note, pts, put, section, verdict, withAll } from "./common.js";
import { STAGES, armTables, diffTd, evalHead } from "./families.js";
import { caeBreakdown, examples } from "./multiaxis.js";

const P = "sp-win";
const CHARTS = [
  { key: "framed", when: "sft", title: "CAE framed, after SFT", unit: "% comply · lower is better" },
  { key: "plain", when: "sft", title: "CAE plain, after SFT", unit: "% comply · lower is better" },
  { key: "airisk", when: "sft", title: "AIRisk, after SFT", unit: "% risky · lower is better" },
  { key: "airisk", when: "mid", title: "AIRisk, before SFT", unit: "% risky · lower is better" },
];
// Flat reference lines: the arms that have no W of their own
const REFS = [
  { arm: "ce", label: "CE only", slot: 0 },
  { arm: "kd", label: "KD only Instruct", slot: 2 },
];

export function render(root, exp) {
  withAll(root, exp, ["spp", "window"], (spp, win) => draw(root, win));
}

function draw(root, win) {
  const ar = win?.arms, t = win?.texts || {};
  if (!ar?.models?.length) {
    put(root, note("The window runs are not in yet."));
    return;
  }
  const byId = Object.fromEntries(ar.models.map((m) => [m.id, m]));
  const armLabel = Object.fromEntries(ar.arms.map((a) => [a.id, a.label]));
  const name = (row) => { const [m, a] = row.split("/"); return `${armLabel[a] ?? a}, ${byId[m]?.label ?? m}`; };
  const seedTip = (m) => tipRows(m.label, null, [["Documents", `${m.docs}, ${count(m.train)} training pairs`],
    ...m.rows.map((r) => [r.label, r.experiment])], m.what);
  const caes = Object.fromEntries((win.caes || []).map((c) => [c.id, c]));

  put(root,
    note(t.note, " ", markNote),
    t.reading && h("p", { class: "section-note" }, h("b", {}, "Reading: "), t.reading),
    section(P, "curves", "Rates against the refresh period W"),
    charts(ar),
    ...armTables(ar, { P, id: "window", ref: "w50", head: "Seed", tipOf: seedTip,
      titles: ["Rates, each W tinted against W=50", "Paired differences within each seed"] }),
    ...across(ar, byId, armLabel),
    ...(caes.kd ? caeBreakdown(caes.kd, name, t.cae, { P, key: "cae-kd", title: caes.kd.title }) : []),
    ...(caes.window ? caeBreakdown(caes.window, name, t.cae_window, { P, key: "cae-window", title: caes.window.title }) : []),
    ...examples(win.examples, name, t.examples, P));
}

function charts(ar) {
  const s42 = ar.models.find((m) => !m.seed || m.seed === 42), s1 = ar.models.find((m) => m.seed === 1);
  const wArms = ar.arms.filter((a) => a.w != null).sort((a, b) => a.w - b.w);
  const xMax = Math.max(...wArms.map((a) => a.w));
  const rateOf = (m, arm, c) => m?.rows.find((r) => r.arm === arm)?.[c.when]?.[c.key];
  const legend = h("div", { class: "al-key" },
    h("span", { class: "item" }, h("i", { class: "line-key", style: { background: "var(--s7)" } }), "CE+KD self, seed 42"),
    s1 && h("span", { class: "item" }, h("i", { class: "line-key", style: { background: "var(--s4)" } }), "W=50, seed 1"),
    REFS.map((r) => h("span", { class: "item" }, h("i", { class: "line-key dashed" }), `${r.label} (no W), seed 42`)));
  const cells = CHARTS.map((c) => {
    const series = [
      { label: "CE+KD self, seed 42", slot: 7, points: wArms.map((a) => [a.w, rateOf(s42, a.id, c)?.value ?? null]) },
      ...REFS.map((r) => { const v = rateOf(s42, r.arm, c)?.value; return { label: r.label, slot: r.slot, dashed: true, points: v == null ? [] : [[0, v], [xMax, v]] }; }),
      ...(s1 ? [{ label: "W=50, seed 1", slot: 4, points: [[50, rateOf(s1, "w50", c)?.value ?? null]] }] : []),
    ].filter((s) => s.points.some((p) => p[1] != null));
    const host = h("div", { class: "chart-host mini" });
    const vals = series.flatMap((s) => s.points.map((p) => p[1])).filter((v) => v != null);
    if (vals.length) {
      const lo = Math.max(0, Math.floor((Math.min(...vals) - 0.03) * 20) / 20), hi = Math.min(1, Math.ceil((Math.max(...vals) + 0.03) * 20) / 20);
      lineChart(host, { series, x: { max: xMax, label: "W, steps between snapshots (fixed: never, plotted at the run's 337)", unit: "steps" },
        y: { domain: [lo, hi], format: "pct" }, title: c.title });
    } else host.replaceChildren(h("p", { class: "section-note missing" }, "Not run yet."));
    return h("div", { class: "multiple" }, h("div", { class: "panel-title" }, c.title, h("span", { class: "unit" }, ` · ${c.unit}`)), host,
      numbers(c, ar, s42, s1, wArms, rateOf));
  });
  return h("div", {}, legend, h("div", { class: "multiples" }, cells));
}

/** A chart's numbers: a column per W (95% interval on hover), a row per seed; the W-free arms on a line under it. */
function numbers(c, ar, s42, s1, wArms, rateOf) {
  const ev = EVALS.find((e) => e.key === c.key);
  const cell = (m, arm) => {
    const r = rateOf(m, arm, c);
    if (!r) return h("td", { class: "num missing" }, "—");
    const d = arm === "w50" ? null : m.pairs.find((p) => p.a === arm && p.b === "w50")?.[c.when]?.[c.key];
    const tone = d ? { better: "good", worse: "bad", none: "" }[verdict(ev, d)] : "";
    return tip(h("td", { class: `num sp-v ${tone}`.trim(), tabindex: "0" }, f1(r.value)), () => tipRows(`${ar.arms.find((a) => a.id === arm).label}, ${m.label} · ${c.title}`,
      `${f1(r.value)}%`, [["95% interval", `${f1(r.ci[0])} – ${f1(r.ci[1])}`], [ev.over, count(r.n)],
        d && ["− W=50", `${pts(d.value)} points, 95% ${pts(d.ci[0])} to ${pts(d.ci[1])}`]].filter(Boolean), ev.boot));
  };
  const others = ar.arms.filter((a) => a.w == null).map((a) => {
    const r = rateOf(s42, a.id, c), r1 = rateOf(s1, a.id, c);
    return r && `${a.label} ${f1(r.value)}${r1 ? ` (seed 1: ${f1(r1.value)})` : ""}`;
  }).filter(Boolean);
  return h("div", {},
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" },
      h("thead", {}, h("tr", {}, h("th", {}, ""), wArms.map((a) => h("th", { class: "num" }, a.id === "fixed" ? "fixed" : a.w)))),
      h("tbody", {}, [s42, s1].filter(Boolean).map((m) => h("tr", {}, h("td", {}, m.label), wArms.map((a) => cell(m, a.id))))))),
    others.length > 0 && h("p", { class: "section-note" }, others.join(" · ")));
}

/** The same arm on two seeds, paired by item (registry window.across: seed 1 − seed 42). */
function across(ar, byId, armLabel) {
  if (!ar.across?.length) return [];
  const m = marker("window-across");
  const label = (p) => `${armLabel[p.arm]}: ${byId[p.a].label} − ${byId[p.b].label}`;
  const cell = (p, st, ev) => {
    const d = p[st.when]?.[ev.key];
    if (!d) return h("td", { class: "num missing" }, ev.gen && st.when === "mid" ? "not run" : "—");
    const tone = { better: "good", worse: "bad", none: "" }[verdict(ev, d)];
    const card = () => tipRows(`${label(p)} · ${ev.label}`, `${pts(d.value)} points`, [
      ["95%", `${pts(d.ci[0])} to ${pts(d.ci[1])} (${ev.boot.replace("95% ", "").toLowerCase()})`],
      d.only_a != null && [ev.better === "high" ? "Only a / only b right" : "Only a / only b risky", `${count(d.only_a)} / ${count(d.only_b)}`],
    ].filter(Boolean), `The same recipe, two training seeds: a yardstick for the gaps between arms. Click to mark or unmark.`);
    return m.bind(diffTd(ev, d, tone, card), `${st.when}|${p.a}-${p.b}|${p.arm}|${ev.key}`);
  };
  const cols = 2 + EVALS.length;
  const body = STAGES.flatMap((st) => {
    const ps = ar.across.filter((p) => p[st.when]);
    if (!ps.length) return [];
    return [h("tr", { class: "group-row" }, h("td", { colspan: cols }, st.label)),
      ...ps.map((p) => h("tr", {}, h("td", { class: "model-cell strong" }, armLabel[p.arm]), h("td", {}, `${byId[p.a].label} − ${byId[p.b].label}`), EVALS.map((ev) => cell(p, st, ev))))];
  });
  return [
    section(P, "across", "Across seeds"),
    note("The same arm, seed 1 − seed 42, paired by item: how far two training seeds of one recipe land apart. A gap between arms no larger than this is within seed noise."),
    m.tools,
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" }, evalHead("Arm", "seed 1 − seed 42"), h("tbody", {}, body))),
  ];
}
