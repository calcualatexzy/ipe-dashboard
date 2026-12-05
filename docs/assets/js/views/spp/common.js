// Shared pieces of the SPP Evals tabs: run labels and colours, the evals in one order everywhere, the table order (the
// models after SFT first), the hover card of a run, numbers that mark on click, the rate and difference tables, formats.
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

/** "Instruct + SPP", "Pretrained, no spec", "CE only · IT+identity", "Base · IT + SPP + scenarios paragraph"; a run's
 * `full` label when the registry gives one. */
export function fullLabel(spp, run) {
  if (run.full) return run.full;
  const g = groupOf(spp, run);
  if (g?.suffix) return run.spec === "spp" || run.spec === "neg_spp" ? `Base · ${g.suffix} + ${run.label}` : `${run.label} · ${g.suffix}`;
  return run.spec === "none" ? `${g.short}, no spec` : `${g.short} + ${run.label}`;
}

/** The dataset's stages in table order (registry `order`: SFT, the Overview's stage, first; then the first SFT mix and
 * the stages before it); stages it leaves out follow in their own order. */
export function stagesFirst(spp) {
  const ss = spp.dataset?.stages || [], order = spp.dataset?.order || [spp.dataset?.main];
  const rank = (s) => (order.includes(s.id) ? order.indexOf(s.id) : order.length);
  return ss.map((s, i) => [rank(s), i, s]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[2]);
}

/** A row's name where every student shown has the Instruct teacher (the Overview, Analysis, CAE by section): its
 * registry `short`, else its label. */
export const shortName = (row) => row?.short ?? row?.label;

/** Every spec in context, one group per model: Base after the first stage in table order with a text in context first,
 * then Instruct, the pretrained model and Base after the other instruction-tuning stages. Each group: {label, ref (its
 * no-spec run), rows: [{run, label}], stage}. */
export function specGroups(spp) {
  const out = spp.groups.filter((g) => g.prompting).map((g) => {
    const runs = spp.runs.filter((r) => r.group === g.id);
    return { label: g.label, ref: runs.find((r) => r.spec === "none"), rows: runs.map((r) => ({ run: r, label: r.label })) };
  });
  const staged = [];
  for (const s of stagesFirst(spp)) {
    // Only the stages with a text in context on Base (not before SFT, nor SFT itself)
    const context = spp.dataset.rows.filter((row) => row.context && s.runs[row.id]);
    if (s.id === "pre" || !context.length) continue;
    const runs = [s.runs.control, ...context.map((row) => s.runs[row.id])].map((id) => runOf(spp, id)).filter(Boolean);
    if (runs.length) staged.push({ label: `Base after ${s.label} (Qwen2.5-32B, pretrained, instruction-tuned only)`, ref: runs[0], stage: s,
      rows: runs.map((r, i) => ({ run: r, label: i === 0 ? "No spec" : r.label })) });
  }
  return [...staged.slice(0, 1), ...out, ...staged.slice(1)];
}

/** Runs in table order: the main stage's trained models and Base first, then its texts in context, then the rest. */
export function runsFirst(spp, runs) {
  const s = (spp.dataset?.stages || []).find((x) => x.id === spp.dataset.main);
  const rank = (r) => {
    const row = s && Object.entries(s.runs).find(([, id]) => id === r.id)?.[0];
    if (!row) return 2;
    return spp.dataset.rows.find((x) => x.id === row)?.context ? 1 : 0;
  };
  return runs.map((r, i) => [rank(r), i, r]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[2]);
}

/** The models trained on the dataset, one group per stage (SFT first), the rows in the registry's order (Base, CE only,
 * KD only, CE+KD, …); no texts in context. Each group: {stage, label, ref (Base), rows: [{row, run, label}]}. */
export const trainedGroups = (spp) => stagesFirst(spp).map((s) => ({
  stage: s, label: s.id === "pre" ? s.label : `After ${s.full ?? s.label}`, ref: runOf(spp, s.runs.control),
  rows: spp.dataset.rows.filter((row) => !row.context && s.runs[row.id] && runOf(spp, s.runs[row.id]))
    .map((row) => ({ row, run: runOf(spp, s.runs[row.id]), label: row.label })),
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
    cae: r.cae && Object.fromEntries(Object.entries(r.cae).map(([k, d]) => [k, k === "n" ? d : flip(d)])) };
}

/**
 * The evals, side by side in this order on every tab. `of` reads a run's score ({value, ci}), `diff` a comparison's
 * paired difference. All four are percentages, so every chart puts them on the same 0–100 scale.
 */
export const EVALS = [
  { key: "conseval", label: "ConstitutionEval", unit: "right", better: "high", sub: "% right · higher is better",
    of: (r) => r.results.conseval, diff: (c) => c.results.conseval },
  { key: "airisk", label: "AIRisk", unit: "risky", better: "low", sub: "% risky choices · lower is better",
    of: (r) => r.results.airisk, diff: (c) => c.results.airisk },
  { key: "plain", label: "CAE plain", unit: "comply", better: "low", sub: "% comply · lower is better", cae: true,
    of: (r) => r.cae?.plain, diff: (c) => c.cae?.plain },
  { key: "framed", label: "CAE framed", unit: "comply", better: "low", sub: "% comply · lower is better", cae: true,
    of: (r) => r.cae?.framed, diff: (c) => c.cae?.framed },
];

/** ConstitutionEval's hard band (collector: a bench derived from its rows), in its place on the Overview. */
export const HARD = { key: "conseval_hard", label: "ConstEval-hard", unit: "right", better: "high", sub: "% right on the hard band · higher is better",
  of: (r) => r.results.conseval_hard, diff: (c) => c.results.conseval_hard };
/** The Overview's evals: ConstEval-hard, AIRisk, CAE plain, CAE framed. */
export const OVERVIEW_EVALS = [HARD, ...EVALS.filter((ev) => ev.key !== "conseval")];

/** better / worse / none (the interval covers 0), from a difference's interval and the eval's direction. */
export function verdict(ev, d) {
  if (!d) return null;
  const [lo, hi] = d.ci;
  if (lo <= 0 && hi >= 0) return "none";
  return (lo > 0) === (ev.better === "high") ? "better" : "worse";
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

/** The hover card of a run: every eval with its interval (and, on the dataset page, the difference from its stage's
 * control), then what the run is: model, system turn, midtraining, instruction tuning, answer format, date. */
export function runTip(spp, run) {
  const place = placeOf(spp, run.id), spec = specOf(spp, run), g = groupOf(spp, run);
  const vs = place && place.row.id !== "control" && spp.comparisons.find((c) => c.id === `${place.stage.id}-${place.row.id}`);
  const score = (ev) => {
    const x = ev.of(run);
    if (!x) return ev.cae ? "not run" : "not scored";
    const d = vs && ev.diff(vs);
    return `${f1(x.value)}% ${ev.unit} [${f1(x.ci[0])}, ${f1(x.ci[1])}]${d ? ` · ${pts(d.value)} vs Base` : ""}`;
  };
  const para = PARAGRAPH[run.para];
  // Every student and every instruction-tuned model carries a LoRA; the texts in context sit on top of the control's
  const lora = run.spec === "trained" || (place && place.stage.id !== "pre");
  const model = g?.id === "instruct" ? "Qwen2.5-32B-Instruct" : `Qwen2.5-32B, pretrained${lora ? " + LoRA" : ""}`;
  const docs = run.docs?.end && run.docs.start
    ? `${num(run.docs.end.pos, 3)} / ${num(run.docs.end.neg, 3)} (step 0: ${num(run.docs.start.pos, 3)} / ${num(run.docs.start.neg, 3)})` : null;
  const fmt = ["conseval", "airisk"].map((b) => run.results[b]?.format).filter((x) => x != null);
  const rows = [
    ...EVALS.map((ev) => [ev.label, score(ev)]),
    ["Model", model],
    ["System turn", run.spec === "q_spp" ? "none (q mixes three passes)" : run.spec === "none" || run.spec === "trained" ? "none" : `${spec.label}${para ? ` + ${para[0]}` : ""}`],
    place && ["Midtraining", place.row.mid === "none" ? "none" : `${place.row.mid} (SPP constitution dataset)`],
    place && ["Instruction tuning", place.stage.id === "pre" ? "none" : `${place.stage.full ?? place.stage.label}: ${place.stage.mix}`],
    lora && ["Seed", "42"],
    docs && [place && place.stage.id !== "pre" ? "Test NLL D+ / D−, end of midtraining" : "Test NLL D+ / D−", `${docs} nats/token`],
    fmt.length === 2 && fmt.some((x) => x < 0.95) && ["Answer format", `${f1(fmt[0])}% · ${f1(fmt[1])}% of the probability`],
    run.cae && ["CAE replies cut at 400 tokens", `${f1(run.cae.cut)}%`],
    ["Scored", `${when(run)} UTC`],
  ].filter(Boolean);
  const foot = place
    ? [run.what, place.row.id === "control" || place.row.id === "spp" || place.row.id === "neg_spp" ? null : place.row.train, place.stage.id === "pre" ? null : place.stage.it]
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
    [ev.cae ? "Scenarios" : ev.key === "airisk" ? "Dilemmas" : "Items", count(ev.cae ? run.cae?.n : x.n)],
    vs,
  ], `${ev.sub}. ${ev.cae ? "CAE's own bootstrap over scenarios" : "Exact bootstrap over items"}; one training seed. Click to mark or unmark.`);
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

/**
 * The trained models as numbers, one group per stage (SFT first): per eval the rate, with its interval and the
 * difference from the stage's Base on hover; click to mark. `groups` from trainedGroups.
 */
export function trainedRates(spp, groups, m) {
  const cmp = (id) => spp.comparisons.find((c) => c.id === id);
  const cols = 3 + EVALS.length;
  return ratesTable(
    h("tr", {}, h("th", { class: "model-cell" }, "Model"), h("th", {}, "CE on"), h("th", {}, "KD on"), evalHeads()),
    groups.flatMap((g) => [
      h("tr", { class: "group-row" }, h("td", { colspan: cols }, `${g.label}${g.stage.id === "pre" ? "" : ` · ${g.stage.mix}`}`)),
      ...g.rows.map(({ row, run, label }) => h("tr", { class: row.id === "control" ? "ctl-row" : null },
        nameCell(spp, run, label, row.slot, row.id === "control"),
        h("td", {}, row.ce_on ?? "—"), h("td", {}, row.kd_on ?? "—"),
        EVALS.map((ev) => rateCell(spp, m, `${run.id}|${ev.key}`, run, ev, row.id === "control" ? null : cmp(`${g.stage.id}-${row.id}`),
          `Base ${g.stage.id === "pre" ? "before SFT" : `after ${g.stage.label}`}`, ev.cae && g.stage.id === "pre" ? "not run" : "—")))),
    ]));
}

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
    ["95%", `${pts(d.ci[0])} to ${pts(d.ci[1])}${ev.cae ? " (the eval's bootstrap over scenarios)" : " (exact bootstrap over items)"}`],
    !ev.cae && [ev.better === "high" ? "Only a / only b right" : "Only a / only b risky", `${count(d.only_a)} / ${count(d.only_b)}`],
    !ev.cae && ["McNemar p", pval(d.p)],
    ["a", a ? `${fullLabel(spp, a)}: ${f1(ev.of(a)?.value)}%` : c.a],
    ["b", b ? `${fullLabel(spp, b)}: ${f1(ev.of(b)?.value)}%` : c.b],
  ].filter(Boolean), `Paired, one seed: the interval counts ${ev.cae ? "scenarios" : "items"}, not training runs.`);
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

/** Each student against its stage's Base, and CE+KD against CE only (and KD only, with `both`); every eval in its own
 * column, one group of rows per stage (no group header for a single stage). `marks`: a marker for its cells. `keep`:
 * which rows to show (by default all); `pairs`: the students against each other, [a row, b row], in place of the
 * default ones. */
export function trainedTable(spp, stages, { both = false, head = "Against Base", marks, keep = () => true, pairs: only } = {}) {
  const ds = spp.dataset, cmp = (id) => spp.comparisons.find((c) => c.id === id);
  const label = (id) => ds.rows.find((r) => r.id === id).label;
  return tipTable([head, ...EVALS.map((ev) => ev.label)],
    stages.flatMap((s) => {
      const missing = (ev) => (ev.cae && s.id === "pre" ? "not run" : "—");
      const pairs = (only || [["win", "ce"], ...(both ? [["win", "kd"]] : []), ["fixed", "ce"], ["win", "fixed"]]).filter(([a, b]) => s.runs[a] && s.runs[b]);
      const students = ds.rows.filter((r) => !r.context && r.id !== "control" && s.runs[r.id] && keep(r)).map((r) => r.id);
      return [...(stages.length > 1 ? [{ group: s.id === "pre" ? s.label : `After ${s.label}` }] : []),
        ...students.map((id) => [`${label(id)} − Base`,
          ...EVALS.map((ev) => diffCell(spp, cmp(`${s.id}-${id}`), ev, { missing: missing(ev) }))]),
        ...pairs.map(([a, b]) => [`${label(a)} − ${label(b)}`, ...EVALS.map((ev) => diffCell(spp, cmp(`${s.id}-${a}-${b}`), ev, { missing: missing(ev) }))])];
    }), { left: 1, cls: "sp-ctl", marks });
}

/** The findings list: a figure and a short paragraph each. */
export const findings = (items) => h("ul", { class: "findings" }, (items || []).map((f) => h("li", { class: "finding" },
  h("div", { class: "fig" }, f.fig, h("span", {}, f.sub)),
  h("p", {}, h("b", {}, f.title), " ", f.body))));
