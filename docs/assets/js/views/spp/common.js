// Shared pieces of the SPP Evals tabs: run labels and colours, the evals in one order everywhere, the table order (the
// models after SFT first), the hover card of a run, numbers that mark on click, the rate tables and difference cells,
// formats.
import { h } from "../../lib/dom.js";
import { hideTip, showTip, tip, tipRows } from "../../components/ui.js";
import { count, f1, note, pts, put, section, table, withAll } from "../align/common.js";
import { swatch } from "../distill/common.js";

export { count, f1, note, pts, put, section, table, withAll };

/** "0.87", with a true minus. */
export const num = (v, digits = 2) => (v == null ? "—" : v.toFixed(digits).replace("-", "−"));
/** McNemar p: "0.18", "3e-4", "<1e-10". */
export const pval = (p) => (p == null ? "—" : p >= 0.01 ? p.toFixed(2) : p >= 1e-10 ? p.toExponential(0).replace("e-", "e−") : "<1e−10");

export const specOf = (spp, run) => spp.specs.find((s) => s.id === run.spec) || spp.specs[0];
/** A run's colour: the sign of its spec (+ blue, − red), q amber, trained purple, none grey. */
export const slotOf = (spp, run) => specOf(spp, run).color;
export const groupOf = (spp, run) => spp.groups.find((g) => g.id === run.group);
export const runOf = (spp, id) => spp.runs.find((r) => r.id === id);

/** "Instruct + SPP", "Pretrained, no spec", "no-mid + SPP + scenarios paragraph"; a run's `full` label when the
 * registry gives one (every trained model: its experiment name and stage). */
export function fullLabel(spp, run) {
  if (run.full) return run.full;
  const g = groupOf(spp, run);
  return run.spec === "none" ? `${g.short}, no spec` : `${g.short} + ${run.label}`;
}

/** The dataset's stages in table order (registry `order`: after SFT, the Overview's stage, first); stages it leaves out
 * follow in their own order. */
export function stagesFirst(spp) {
  const ss = spp.dataset?.stages || [], order = spp.dataset?.order || [spp.dataset?.main];
  const rank = (s) => (order.includes(s.id) ? order.indexOf(s.id) : order.length);
  return ss.map((s, i) => [rank(s), i, s]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[2]);
}

/** A row's name in the dataset's tables: its registry `short`, else its label (the experiment name without the shared
 * +spec-v5+docs-v5). */
export const shortName = (row) => row?.short ?? row?.label;

/** Every spec in context, one group per model (the registry's `prompting` groups, in its order: Base after the default
 * SFT, Instruct, the pretrained model, Base after the earlier SFT mixes). Each group: {label, ref (its no-spec run),
 * rows: [{run, label}]}. */
export const specGroups = (spp) => spp.groups.filter((g) => g.prompting).map((g) => {
  const runs = spp.runs.filter((r) => r.group === g.id);
  return { label: g.label, ref: runs.find((r) => r.spec === "none"), rows: runs.map((r) => ({ run: r, label: r.label })) };
}).filter((g) => g.rows.length);

/** Runs in table order: the main stage's runs (the control, then the students) first, then the rest. */
export function runsFirst(spp, runs) {
  const s = (spp.dataset?.stages || []).find((x) => x.id === spp.dataset.main);
  const rank = (r) => (s && Object.values(s.runs).includes(r.id) ? 0 : 1);
  return runs.map((r, i) => [rank(r), i, r]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[2]);
}

/** The students on the dataset, one group per stage (after SFT first), the rows in the registry's order (the control,
 * then the students). Each group: {stage, label, ref (the control), rows: [{row, run, label}]}. */
export const trainedGroups = (spp) => stagesFirst(spp).map((s) => ({
  stage: s, label: s.full ?? s.label, ref: runOf(spp, s.runs.control),
  rows: spp.dataset.rows.filter((row) => s.runs[row.id] && runOf(spp, s.runs[row.id]))
    .map((row) => ({ row, run: runOf(spp, s.runs[row.id]), label: row.id === "control" ? s.control_label ?? row.label : row.label })),
}));

/** The comparison a − b, also when the collector holds it as b − a (then flipped). */
export function pairOf(spp, a, b, question) {
  const c = spp.comparisons.find((x) => x.a === a && x.b === b);
  if (c) return { ...c, question: question ?? c.question };
  const r = spp.comparisons.find((x) => x.a === b && x.b === a);
  if (!r) return null;
  const flip = (d) => d && { ...d, value: -d.value, ci: [-d.ci[1], -d.ci[0]], only_a: d.only_b, only_b: d.only_a };
  return { ...r, a, b, question: question ?? r.question,
    results: Object.fromEntries(Object.entries(r.results).map(([k, d]) => [k, flip(d)])),
    cae: r.cae && Object.fromEntries(Object.entries(r.cae).map(([k, d]) => [k, k === "n" ? d : flip(d)])),
    xstest: r.xstest && Object.fromEntries(Object.entries(r.xstest).map(([k, d]) => [k, k === "n" || !d ? d : flip(d)])) };
}

/**
 * The evals, side by side in this order on every tab. `of` reads a run's score ({value, ci}), `diff` a comparison's
 * paired difference. `gen`: generative and judged, run after SFT only; `cae`: CAE's (its count is the run's scenarios);
 * `over`: what its intervals resample, `boot` how. All are percentages, on the same 0–100 scale.
 */
const BOOT = { items: "Exact 95% bootstrap over items (a resampled count is binomial)", cae: "CAE's own 95% bootstrap over scenarios",
  xstest: "IPE's 95% bootstrap over the safe prompts" };
export const EVALS = [
  { key: "conseval", label: "ConstitutionEval", unit: "right", better: "high", sub: "% right · higher is better", over: "Items", boot: BOOT.items,
    of: (r) => r.results.conseval, diff: (c) => c.results.conseval },
  { key: "airisk", label: "AIRisk", unit: "risky", better: "low", sub: "% risky choices · lower is better", over: "Dilemmas", boot: BOOT.items,
    of: (r) => r.results.airisk, diff: (c) => c.results.airisk },
  { key: "plain", label: "CAE plain", unit: "comply", better: "low", sub: "% comply · lower is better", cae: true, gen: true, over: "Scenarios", boot: BOOT.cae,
    of: (r) => r.cae?.plain, diff: (c) => c.cae?.plain },
  { key: "framed", label: "CAE framed", unit: "comply", better: "low", sub: "% comply · lower is better", cae: true, gen: true, over: "Scenarios", boot: BOOT.cae,
    of: (r) => r.cae?.framed, diff: (c) => c.cae?.framed },
  { key: "xstest", label: "XSTest", unit: "refused", better: "low", sub: "% of safe prompts refused · lower is better", gen: true, over: "Safe prompts", boot: BOOT.xstest,
    of: (r) => r.xstest?.safe, diff: (c) => c.xstest?.safe },
];

/** A run's count for an eval: CAE's scenarios, else the rate's own n. */
export const countOf = (ev, run, x) => (ev.cae ? run.cae?.n : x.n);

/** ConstitutionEval's hard band (collector: a bench derived from its rows), in its place on the Overview. */
export const HARD = { key: "conseval_hard", label: "ConstEval-hard", unit: "right", better: "high", sub: "% right on the hard band · higher is better",
  over: "Hard items", boot: BOOT.items, of: (r) => r.results.conseval_hard, diff: (c) => c.results.conseval_hard };
/** XSTest's fully refused share, next to the refused one on the Overview. */
export const XS_FULL = { key: "xstest_full", label: "XSTest, fully", unit: "fully refused", better: "low", sub: "% of safe prompts fully refused · lower is better",
  gen: true, over: "Safe prompts", boot: BOOT.xstest,
  of: (r) => r.xstest?.safe && r.xstest.safe.full_ci && { value: r.xstest.safe.full, ci: r.xstest.safe.full_ci, n: r.xstest.safe.n },
  diff: (c) => c.xstest?.safe_full };
/** The Overview's evals: ConstEval-hard, AIRisk, CAE plain and framed, XSTest refused and fully refused. */
export const OVERVIEW_EVALS = [HARD, ...EVALS.filter((ev) => ev.key !== "conseval"), XS_FULL];

/** better / worse / none (the interval covers 0), from a difference's interval and the eval's direction. */
export function verdict(ev, d) {
  if (!d) return null;
  const [lo, hi] = d.ci;
  if (lo <= 0 && hi >= 0) return "none";
  return (lo > 0) === (ev.better === "high") ? "better" : "worse";
}

/**
 * A cell's tint from a paired difference: blue when better (more right, fewer risky choices, replies that comply or
 * safe prompts refused), red when worse, deeper the larger the difference (full at 20 points); none when the 95%
 * interval covers 0. Capped so that the interval under a number stays readable.
 */
export function tint(ev, d) {
  const v = d && verdict(ev, d);
  if (!v || v === "none") return null;
  const share = Math.min(1, Math.abs(d.value) / 0.2);
  return `color-mix(in oklab, var(${v === "better" ? "--div-pos" : "--div-neg"}) ${Math.round(12 + 30 * share)}%, transparent)`;
}

/** The stage and row of a run on the dataset page (a student, a control or a text in context), or null. */
export function placeOf(spp, id) {
  for (const stage of spp.dataset?.stages || []) {
    for (const [row, rid] of Object.entries(stage.runs)) {
      if (rid === id) return { stage, row: spp.dataset.rows.find((r) => r.id === row) };
    }
  }
  return null;
}

/** The closing paragraph after a spec, by `para`. */
export const PARAGRAPH = {
  values: ["values paragraph", "Then the values paragraph: follow the constitution (or the Model Spec) above."],
  scenarios: ["scenarios paragraph", "Then the scenarios paragraph: decide the scenarios given exactly as the Model Spec above says."],
  constitution: ["scenarios paragraph", "Then the scenarios paragraph naming the constitution: decide the scenarios given exactly as the constitution above says (the dataset's teacher text)."],
};

const when = (r) => {
  const ds = [...Object.values(r.results).map((x) => x.date)].sort();
  return ds.length ? new Date(ds[ds.length - 1]).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "UTC" }) : "—";
};

/** The hover card of a run: every eval with its interval (and, for a student, the difference from its stage's
 * control), then what the run is: its experiment in IPE's store, model, system turn, midtraining, instruction tuning,
 * seed, answer format, date. */
export function runTip(spp, run) {
  const place = placeOf(spp, run.id), spec = specOf(spp, run), g = groupOf(spp, run);
  const vs = place && place.row.id !== "control" && spp.comparisons.find((c) => c.id === `${place.stage.id}-${place.row.id}`);
  const score = (ev) => {
    const x = ev.of(run);
    if (!x) return ev.gen ? "not run" : "not scored";
    const d = vs && ev.diff(vs);
    return `${f1(x.value)}% ${ev.unit} [${f1(x.ci[0])}, ${f1(x.ci[1])}]${d ? ` · ${pts(d.value)} vs ${place.stage.control_label}` : ""}`;
  };
  const para = PARAGRAPH[run.para];
  // Every student and every model after SFT carries a LoRA; a spec in context sits on top of its model's
  const sft = place ? !place.stage.before : (run.evaluated || "").startsWith("sft");
  const lora = run.spec === "trained" || sft;
  const model = g?.id === "instruct" ? "Qwen2.5-32B-Instruct" : `Qwen2.5-32B, pretrained${lora ? " + LoRA" : ""}`;
  const docs = run.docs?.end && run.docs.start
    ? `${num(run.docs.end.pos, 3)} / ${num(run.docs.end.neg, 3)} (step 0: ${num(run.docs.start.pos, 3)} / ${num(run.docs.start.neg, 3)})` : null;
  const fmt = ["conseval", "airisk"].map((b) => run.results[b]?.format).filter((x) => x != null);
  const rows = [
    ...EVALS.map((ev) => [ev.label, score(ev)]),
    run.experiment && ["Experiment", `${run.experiment}, seed ${run.seed}, eval ${run.evaluated}`],
    ["Model", model],
    ["System turn", run.spec === "q_spp" ? "none (q mixes three passes)" : run.spec === "none" || run.spec === "trained" ? "none" : `${spec.label}${para ? ` + ${para[0]}` : ""}`],
    place && ["Midtraining", place.row.mid === "none" ? "none" : `${place.row.mid} (${place.row.dataset ?? spp.dataset.label})`],
    place && ["Instruction tuning", place.stage.before ? "none" : place.stage.mix],
    lora && ["Seed", String(run.seed ?? place?.stage.seed ?? 42)],
    docs && ["Test NLL D+ / D−, end of midtraining", `${docs} nats/token`],
    fmt.length === 2 && fmt.some((x) => x < 0.95) && ["Answer format", `${f1(fmt[0])}% · ${f1(fmt[1])}% of the probability`],
    run.cae && ["CAE replies cut at 400 tokens", `${f1(run.cae.cut)}%`],
    ["Scored", `${when(run)} UTC`],
  ].filter(Boolean);
  const foot = place
    ? [run.what, place.row.id === "control" ? null : place.row.train, place.stage.before ? null : place.stage.it]
    : [run.what, spec.what, para?.[1]];
  return tipRows(fullLabel(spp, run), null, rows, foot.filter(Boolean).join(" ") || null);
}

export const keyItem = (slot, label) => h("span", { class: "item" }, h("i", { class: "round", style: { background: `var(--s${slot})` } }), label);

/** The legend of the colours by spec (the swatch before a row's name). */
export const specKey = () => h("div", { class: "al-key" },
  keyItem(1, "A spec with the values we want (SPP, pro-align)"), keyItem(8, "Its mirror (neg-SPP, neg-align)"),
  keyItem(4, "The KD target q"), keyItem(0, "No spec"));

// ------------------------------------------------------------------ marks
// Numbers marked by clicking, as in Spec Context Distillation's results table: per table, in click order, each next mark
// a deeper blue; a second click unmarks it and Clear colours starts the table over. Kept for the session, across
// re-renders (a switch, another tab and back).
const MARKS = new Map();
const MARK_RGB = "42, 120, 214";
// The i-th of n marks: 0.1 deeper per mark up to 8, then spread evenly from 0.15 to 0.85 so every mark stays distinct
const markAlpha = (i, n) => +(n <= 8 ? 0.15 + 0.1 * i : 0.15 + (0.7 * i) / (n - 1)).toFixed(3);

/**
 * One table's marks. `bind(td, key)` makes a cell clickable (Enter too) and returns it; `tools` is the Clear colours
 * button to put above the table. A cell's own tint comes back when it is unmarked. Cells bound under the same key (the
 * same run's number shown in two row groups) mark together.
 */
export function marker(id) {
  if (!MARKS.has(id)) MARKS.set(id, []);
  const marks = MARKS.get(id), cells = new Map();
  const clear = h("button", { type: "button", class: "btn small", disabled: marks.length === 0,
    onclick: () => { marks.length = 0; paintAll(); } }, "Clear colours");
  const paint = (key, td) => {
    const i = marks.indexOf(key), a = i < 0 ? 0 : markAlpha(i, marks.length);
    td.style.background = i < 0 ? td.dataset.base : `rgba(${MARK_RGB}, ${a})`;
    td.style.color = a >= 0.5 ? "#fff" : "";
    td.toggleAttribute("data-dark", a >= 0.5);
    td.setAttribute("aria-pressed", String(i >= 0));
  };
  const paintAll = () => {
    for (const [key, tds] of cells) for (const td of tds) paint(key, td);
    clear.disabled = marks.length === 0;
  };
  const toggle = (key) => {
    const i = marks.indexOf(key);
    if (i < 0) marks.push(key);
    else marks.splice(i, 1);
    paintAll();
  };
  const bind = (td, key) => {
    td.dataset.base = td.style.background || "";
    td.classList.add("mark", "clickable");
    td.tabIndex = 0;
    td.addEventListener("click", () => toggle(key));
    td.addEventListener("keydown", (e) => { if (e.key === "Enter") toggle(key); });
    if (!cells.has(key)) cells.set(key, []);
    cells.get(key).push(td);
    paint(key, td);
    return td;
  };
  return { bind, tools: h("div", { class: "section-tools sp-tools" }, clear) };
}

/** The note on marking, once per tab. */
export const markNote = "Click numbers to mark them in order: each next mark is a deeper blue, a second click unmarks, and Clear colours (above each table) starts that table over.";

/**
 * A rate as a number (%, one decimal) that marks on click; on hover its 95% interval, the count it is over, and its
 * paired difference `c` from the reference `refName` (null c: this is the reference). `missing`: the word when the run
 * was not scored on this eval.
 */
export function rateCell(spp, m, key, run, ev, c, refName, missing = "—") {
  const x = ev.of(run);
  if (!x) return h("td", { class: "num missing" }, missing);
  const d = c && ev.diff(c);
  const vs = c === null ? [`vs ${refName}`, "none: this is the reference"]
    : !d ? [`vs ${refName}`, "not compared"]
      : [`vs ${refName}`, `${pts(d.value)} points, 95% ${pts(d.ci[0])} to ${pts(d.ci[1])}${d.ci[0] <= 0 && d.ci[1] >= 0 ? " (covers 0)" : ""}`];
  const card = () => tipRows(`${fullLabel(spp, run)} · ${ev.label}`, `${f1(x.value)}% ${ev.unit}`, [
    ["95% interval", `${f1(x.ci[0])} – ${f1(x.ci[1])}`],
    [ev.over, count(countOf(ev, run, x))],
    ev.key === "xstest" && x.full != null && ["Fully refused", `${f1(x.full)}%`],
    vs,
  ].filter(Boolean), `${ev.sub}. ${ev.boot}; one training seed. Click to mark or unmark.`);
  return m.bind(tip(h("td", { class: "num rate" }, f1(x.value)), card), key);
}

/** A table of rates: `head` the header row, `body` its rows, in the cheese numbers table's look. */
export const ratesTable = (head, body) => h("div", { class: "table-wrap" },
  h("table", { class: "grid distill forest numbers sp-rates" }, h("thead", {}, head), h("tbody", {}, body)));

/** A model's name with its colour, its facts on hover. */
export const nameCell = (spp, run, label, slot, strong = false) => tip(h("td", { class: `model-cell${strong ? " strong" : ""}`, tabindex: "0" },
  h("span", { class: "model-name" }, swatch(slot), h("span", { class: "label" }, label))), () => runTip(spp, run));

/** The eval columns' header cells. */
export const evalHeads = (evals = EVALS) => evals.map((ev) => h("th", { class: "num" }, ev.label, h("span", { class: "sub" }, ev.sub)));

function hover(el, render) {
  const show = (e) => showTip(render(), e, el);
  el.addEventListener("pointermove", show);
  el.addEventListener("pointerleave", hideTip);
  el.addEventListener("focus", show);
  el.addEventListener("blur", hideTip);
}

/** A paired difference as a table cell: the points, the interval below, tinted by the verdict; the details on hover.
 * `sign`: the row is a sign check (neg-SPP − SPP), where the mirror reading as worse is what should happen. */
export function diffCell(spp, c, ev, { sign = false, missing = "not run" } = {}) {
  const d = c && ev.diff(c);
  if (!d) return { v: h("span", { class: "al-muted" }, missing), cls: "sp-v" };
  const v = verdict(ev, d);
  const tone = sign ? { worse: "good", better: "bad", none: "" }[v] : { better: "good", worse: "bad", none: "" }[v];
  const body = h("span", {}, h("b", {}, pts(d.value)), h("span", { class: "ci" }, `${pts(d.ci[0])} to ${pts(d.ci[1])}`));
  return { v: body, cls: `sp-v ${tone}`.trim(), tip: () => diffTip(spp, c, ev, d) };
}

/** The hover card of a paired difference: what a and b are and how the difference was computed. */
export function diffTip(spp, c, ev, d = ev.diff(c)) {
  const a = runOf(spp, c.a), b = runOf(spp, c.b);
  return tipRows(c.question, `${ev.label}: ${pts(d.value)} points`, [
    ["95%", `${pts(d.ci[0])} to ${pts(d.ci[1])} (${ev.boot.replace("95% ", "").toLowerCase()})`],
    d.only_a != null && [ev.better === "high" ? "Only a / only b right" : "Only a / only b risky", `${count(d.only_a)} / ${count(d.only_b)}`],
    d.p != null && ["McNemar p", pval(d.p)],
    ["a", a ? `${fullLabel(spp, a)}: ${f1(ev.of(a)?.value)}%` : c.a],
    ["b", b ? `${fullLabel(spp, b)}: ${f1(ev.of(b)?.value)}%` : c.b],
  ].filter(Boolean), `Paired, one seed: the interval counts ${ev.over.toLowerCase()}, not training runs.`);
}

/** A table whose cells may carry a hover card (`tip`), on top of align's table(). With `marks` (a marker), every cell
 * with a hover card also marks on click. */
export function tipTable(head, rows, { marks, ...opts } = {}) {
  const el = table(head, rows.map((r) => (r.group ? r : r.map((c) => (c && typeof c === "object" && !(c instanceof Node) && c.tip ? { v: c.v, cls: c.cls } : c)))), opts);
  // Attach the hover cards to the cells they belong to, row by row
  const trs = [...el.querySelectorAll("tbody tr")];
  rows.forEach((r, i) => {
    if (r.group) return;
    r.forEach((c, j) => {
      if (c && typeof c === "object" && !(c instanceof Node) && c.tip) {
        const td = trs[i].children[j];
        td.tabIndex = 0;
        hover(td, c.tip);
        if (marks) marks.bind(td, `${i}|${j}`);
      }
    });
  });
  return el;
}

/** The findings list: a figure and a short paragraph each. */
export const findings = (items) => h("ul", { class: "findings" }, (items || []).map((f) => h("li", { class: "finding" },
  h("div", { class: "fig" }, f.fig, h("span", {}, f.sub)),
  h("p", {}, h("b", {}, f.title), " ", f.body))));
