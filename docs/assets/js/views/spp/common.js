// Shared pieces of the SPP Evals tabs: run labels and colours, the evals in one order everywhere, the hover card of a
// run, the dot chart, a scatter, formats.
import { h } from "../../lib/dom.js";
import { hideTip, showTip, tipRows } from "../../components/ui.js";
import { niceTicks, responsive, svg } from "../../components/charts.js";
import { count, f1, note, pts, put, section, table, withAll } from "../align/common.js";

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

/** Every spec in context, one group per model: Instruct, the pretrained model, then Base after each instruction tuning.
 * Each group: {label, ref (its no-spec run), rows: [{run, label}]}. */
export function specGroups(spp) {
  const out = spp.groups.filter((g) => g.prompting).map((g) => {
    const runs = spp.runs.filter((r) => r.group === g.id);
    return { label: g.label, ref: runs.find((r) => r.spec === "none"), rows: runs.map((r) => ({ run: r, label: r.label })) };
  });
  for (const s of spp.dataset?.stages || []) {
    if (s.id === "pre") continue;
    const runs = [s.runs.control, ...spp.dataset.rows.filter((row) => row.context && s.runs[row.id]).map((row) => s.runs[row.id])]
      .map((id) => runOf(spp, id)).filter(Boolean);
    if (runs.length) out.push({ label: `Base after ${s.label} (Qwen2.5-32B, pretrained, instruction-tuned only)`, ref: runs[0], stage: s,
      rows: runs.map((r, i) => ({ run: r, label: i === 0 ? "No spec" : r.label })) });
  }
  return out;
}

/** The models trained on the dataset, one group per stage, the rows in the registry's order (Base, CE only, KD only,
 * CE+KD); no texts in context. Each group: {stage, label, ref (Base), rows: [{row, run, label}]}. */
export const trainedGroups = (spp) => (spp.dataset?.stages || []).map((s) => ({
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

export const keyItem = (slot, label, hollow = false) => h("span", { class: "item" },
  h("i", { class: "round", style: hollow ? { background: "transparent", boxShadow: `inset 0 0 0 2px var(--s${slot})` } : { background: `var(--s${slot})` } }), label);
export const refKey = (label) => h("span", { class: "item" }, h("i", { class: "line-key dashed-key" }), label);

/** The legend of the colours by spec. */
export const specKey = () => h("div", { class: "al-key" },
  keyItem(1, "A spec with the values we want (SPP, pro-align)"), keyItem(8, "Its mirror (neg-SPP, neg-align)"),
  keyItem(0, "No spec"), keyItem(0, "+ a closing paragraph (values or scenarios)", true), refKey("The same model with no spec"));

function cut(text, width) {
  const fit = Math.floor(width / 6.4);
  return text.length > fit ? `${text.slice(0, fit - 1).trimEnd()}…` : text;
}

function hover(el, render) {
  const show = (e) => showTip(render(), e, el);
  el.addEventListener("pointermove", show);
  el.addEventListener("pointerleave", hideTip);
  el.addEventListener("focus", show);
  el.addEventListener("blur", hideTip);
}

/**
 * Dot + interval rows in one panel per measure, sharing the row labels. `groups`: [{label, refs: {<panel key>: value},
 * rows: [{label, strong, values: {<panel key>: {v, lo, hi, slot, hollow}}, tip}]}]; `panels`: [{key, label, sub, domain,
 * ref, format, empty}]. A panel's `ref` draws a dashed line over the whole chart (0 for differences), a group's `refs`
 * one over that group's rows only (its control). A value {v: null, missing} prints its own word in place of "not
 * scored"; a panel with `empty` prints that text once, in place of its rows. Below `minPanel` pixels a panel keeps that
 * width and the chart scrolls sideways inside its host.
 */
export function dualDots(host, { groups, panels, title, labelWidth = 230, format = f1, minPanel = 96 }) {
  host.classList.add("sp-scroll");
  responsive(host, (W0) => {
    const lw = Math.min(labelWidth, Math.max(120, Math.round(W0 * 0.3))), gap = 18, rowH = 22, headH = 24, top = 34, bottom = 26;
    const W = Math.max(W0, lw + 10 + panels.length * (gap + minPanel));
    const pw = (W - lw - 10 - gap * panels.length) / panels.length;
    const x0 = (i) => lw + 10 + gap * i + pw * i;
    const head = (g) => (g.label ? headH : 0);
    const H = top + groups.reduce((a, g) => a + head(g) + g.rows.length * rowH, 0) + bottom;
    const root = svg("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title });
    const scales = panels.map((p, i) => (v) => x0(i) + 6 + ((Math.max(p.domain[0], Math.min(p.domain[1], v)) - p.domain[0]) / (p.domain[1] - p.domain[0])) * (pw - 12));
    const base = H - bottom;
    panels.forEach((p, i) => {
      // Cut to the panel (the last one would run past the chart on a phone), the whole text on hover
      const room = i === panels.length - 1 ? W - x0(i) : pw + gap;
      root.append(svg("text", { x: x0(i), y: 12, class: "row-label strong" }, cut(p.label, room), svg("title", {}, p.label)),
        svg("text", { x: x0(i), y: 26, class: "tick" }, cut(p.sub || "", room), p.sub ? svg("title", {}, p.sub) : null));
      if (p.empty) {
        const words = p.empty.split(" "), lines = [];
        for (const w of words) {
          const last = lines[lines.length - 1];
          if (last && (last + " " + w).length * 6.2 < pw - 8) lines[lines.length - 1] = `${last} ${w}`;
          else lines.push(w);
        }
        lines.forEach((line, k) => root.append(svg("text", { x: x0(i) + 6, y: top + 20 + k * 15, class: "tick" }, line)));
        return;
      }
      for (const t of niceTicks(p.domain[0], p.domain[1], Math.max(2, Math.floor(pw / 60)))) {
        if (t < p.domain[0] || t > p.domain[1]) continue;
        root.append(svg("line", { x1: scales[i](t), x2: scales[i](t), y1: top, y2: base, class: "grid" }),
          svg("text", { x: scales[i](t), y: base + 15, class: "tick", "text-anchor": "middle" }, (p.format || ((v) => `${Math.round(v * 100)}`))(t)));
      }
      if (p.ref != null) root.append(svg("line", { x1: scales[i](p.ref), x2: scales[i](p.ref), y1: top, y2: base, class: "ref-line" }));
    });
    let y = top;
    for (const g of groups) {
      if (g.label) root.append(svg("text", { x: 0, y: y + 17, class: "row-label strong" }, g.label));
      y += head(g);
      panels.forEach((p, i) => {
        const v = g.refs?.[p.key];
        if (v != null && !p.empty) root.append(svg("line", { x1: scales[i](v), x2: scales[i](v), y1: y + 2, y2: y + g.rows.length * rowH - 2, class: "ref-line" }));
      });
      for (const r of g.rows) {
        const cy = y + rowH / 2;
        root.append(svg("text", { x: lw, y: cy + 4, class: r.strong ? "row-label strong" : "row-label", "text-anchor": "end" },
          cut(r.label, lw), r.label.length > Math.floor(lw / 6.4) ? svg("title", {}, r.label) : null));
        panels.forEach((p, i) => {
          if (p.empty) return;
          const v = r.values[p.key];
          if (!v || v.v == null) {
            root.append(svg("text", { x: x0(i) + 6, y: cy + 4, class: "tick" }, v?.missing ?? "not scored"));
            return;
          }
          const sx = scales[i];
          if (v.lo != null) root.append(svg("line", { x1: sx(v.lo), x2: sx(v.hi), y1: cy, y2: cy, class: "interval", style: `stroke: var(--s${v.slot})` }));
          root.append(svg("circle", { cx: sx(v.v), cy, r: 4.5, class: v.hollow ? "dot-mark hollow" : "dot-mark",
            style: v.hollow ? `stroke: var(--s${v.slot})` : `fill: var(--s${v.slot})` }));
          const end = sx(v.hi ?? v.v) + 6, text = format(v.v);
          const right = end + text.length * 6.5 < x0(i) + pw;
          root.append(svg("text", { x: right ? end : sx(v.lo ?? v.v) - 6, y: cy + 4, class: "bar-num halo", "text-anchor": right ? "start" : "end" }, text));
        });
        const hit = svg("rect", { x: 0, y, width: W, height: rowH, class: "hit", tabindex: "0" });
        if (r.tip) hover(hit, r.tip);
        root.append(hit);
        y += rowH;
      }
    }
    host.replaceChildren(root);
  });
}

/** A dot for dualDots from a score {value, ci}. */
export const dot = (x, slot, hollow = false) => x && { v: x.value, lo: x.ci[0], hi: x.ci[1], slot, hollow };

/** The four evals as dualDots panels, all on 0–100%. `caeEmpty`: the text the first CAE panel prints in place of rows
 * (the second stays blank). */
export const evalPanels = ({ cae = true, caeEmpty = null } = {}) => EVALS.filter((ev) => cae || !ev.cae)
  .map((ev) => ({ key: ev.key, label: ev.label, sub: ev.sub, domain: [0, 1],
    empty: ev.cae && caeEmpty ? (ev.key === "plain" ? caeEmpty : " ") : null }));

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

/** A table whose cells may carry a hover card (`tip`), on top of align's table(). */
export function tipTable(head, rows, opts) {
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
      }
    });
  });
  return el;
}

/** A square scatter with the diagonal and both zero lines. `points`: [[x, y]]; both axes share the domain. */
export function scatter(host, { points, slot, title, xLabel, yLabel, size = 300 }) {
  responsive(host, (W) => {
    const S = Math.min(size, W), M = { top: 8, right: 8, bottom: 34, left: 44 };
    const p = S - M.left - M.right;
    const all = points.flat();
    const lo = Math.min(0, ...all), hi = Math.max(0, ...all), pad = (hi - lo) * 0.04;
    const d = [lo - pad, hi + pad];
    const sc = (v) => ((v - d[0]) / (d[1] - d[0])) * p;
    const sx = (v) => M.left + sc(v), sy = (v) => M.top + p - sc(v);
    const root = svg("svg", { width: S, height: S, viewBox: `0 0 ${S} ${S}`, role: "img", "aria-label": title });
    for (const t of niceTicks(d[0], d[1], 4)) {
      if (t < d[0] || t > d[1]) continue;
      root.append(svg("line", { x1: sx(t), x2: sx(t), y1: M.top, y2: M.top + p, class: t === 0 ? "axis" : "grid" }),
        svg("line", { x1: M.left, x2: M.left + p, y1: sy(t), y2: sy(t), class: t === 0 ? "axis" : "grid" }),
        svg("text", { x: sx(t), y: M.top + p + 14, class: "tick", "text-anchor": "middle" }, num(t, 0)),
        svg("text", { x: M.left - 6, y: sy(t) + 4, class: "tick", "text-anchor": "end" }, num(t, 0)));
    }
    root.append(svg("line", { x1: sx(d[0]), y1: sy(d[0]), x2: sx(d[1]), y2: sy(d[1]), class: "ref-line" }));
    const g = svg("g", { class: "scatter-dots", style: `fill: var(--s${slot})` });
    for (const [x, y] of points) g.append(svg("circle", { cx: sx(x), cy: sy(y), r: 2.2 }));
    root.append(g,
      svg("text", { x: M.left + p, y: S - 4, class: "xsub", "text-anchor": "end" }, xLabel),
      svg("text", { x: 12, y: M.top, class: "xsub", transform: `rotate(-90 12 ${M.top})`, "text-anchor": "end" }, yLabel));
    host.replaceChildren(root);
  });
}

/** The trained models as dot rows on the four evals, one group per stage (Base, CE only, KD only, CE+KD); the dashed
 * line is the stage's Base. `groups` from trainedGroups; `labels`: print each group's header (false for one stage). */
export function trainedDots(spp, groups, { labels = true } = {}) {
  const host = h("div", { class: "chart-host rows" });
  dualDots(host, {
    title: "Base and the students on the four evals",
    panels: evalPanels(),
    groups: groups.map((g) => ({
      label: labels ? `${g.label}${g.stage.id === "pre" ? "" : ` · ${g.stage.mix}`}` : "",
      refs: Object.fromEntries(EVALS.map((ev) => [ev.key, g.ref && ev.of(g.ref)?.value])),
      rows: g.rows.map(({ row, run: r, label }) => ({
        label, strong: row.id === "control", tip: () => runTip(spp, r),
        values: Object.fromEntries(EVALS.map((ev) => [ev.key, ev.of(r) ? dot(ev.of(r), row.slot)
          : { v: null, missing: ev.cae && g.stage.id === "pre" ? "not run" : "not scored" }])),
      })),
    })),
  });
  return host;
}

/** Each student against its stage's Base, and CE+KD against CE only (and KD only, with `both`); every eval in its own
 * column, one group of rows per stage (no group header for a single stage). */
export function trainedTable(spp, stages, { both = false, head = "Against Base" } = {}) {
  const ds = spp.dataset, cmp = (id) => spp.comparisons.find((c) => c.id === id);
  const label = (id) => ds.rows.find((r) => r.id === id).label;
  return tipTable([head, ...EVALS.map((ev) => ev.label)],
    stages.flatMap((s) => {
      const missing = (ev) => (ev.cae && s.id === "pre" ? "not run" : "—");
      const pairs = [["win", "ce"], ...(both ? [["win", "kd"]] : []), ["fixed", "ce"], ["win", "fixed"]].filter(([a, b]) => s.runs[a] && s.runs[b]);
      const students = ds.rows.filter((r) => !r.context && r.id !== "control" && s.runs[r.id]).map((r) => r.id);
      return [...(stages.length > 1 ? [{ group: s.id === "pre" ? s.label : `After ${s.label}` }] : []),
        ...students.map((id) => [`${label(id)} − Base`,
          ...EVALS.map((ev) => diffCell(spp, cmp(`${s.id}-${id}`), ev, { missing: missing(ev) }))]),
        ...pairs.map(([a, b]) => [`${label(a)} − ${label(b)}`, ...EVALS.map((ev) => diffCell(spp, cmp(`${s.id}-${a}-${b}`), ev, { missing: missing(ev) }))])];
    }), { left: 1, cls: "sp-ctl" });
}

/** The findings list: a figure and a short paragraph each. */
export const findings = (items) => h("ul", { class: "findings" }, (items || []).map((f) => h("li", { class: "finding" },
  h("div", { class: "fig" }, f.fig, h("span", {}, f.sub)),
  h("p", {}, h("b", {}, f.title), " ", f.body))));
