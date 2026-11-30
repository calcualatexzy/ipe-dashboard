// All numbers: every run on one eval, broken down. ConstitutionEval by band, item version, domain and section; AIRisk
// by risk behaviour, context and value Elo; CAE by domain, with worst of 5 and the replies' length. Rows are grouped as on
// the Overview (each model with its specs in context, then the trained models stage by stage), and each cell is shaded
// against its group's reference: the model with no spec, or Base. URL param: bench.
import { h, heat } from "../../lib/dom.js";
import { setParams } from "../../lib/state.js";
import { segmented, tip, tipRows } from "../../components/ui.js";
import { count, f1, fullLabel, note, num, put, runTip, section, specGroups, trainedGroups, withAll } from "./common.js";

const P = "sp-num";

export function render(root, exp, params) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp, params));
}

/** The row groups, as on the Overview: every model with its specs in context, then the models trained on the dataset,
 * stage by stage; each with the run its cells are shaded against. Only runs that `has` a result. */
function blocks(spp, has) {
  const trained = trainedGroups(spp).map((g) => ({ ...g, label: `Trained on the ${spp.dataset.label}: ${g.label.charAt(0).toLowerCase()}${g.label.slice(1)}` }));
  return [...specGroups(spp), ...trained].map((b) => ({ ...b, rows: b.rows.filter((x) => x.run && has(x.run)) })).filter((b) => b.rows.length);
}

/** A shaded cell: blue is better than the reference, red worse (`lower`: lower is better). */
function cell(v, ref, { lower = false, range = 0.15, n, title, ci, refLabel } = {}) {
  const td = h("td", { class: "num heat", style: { background: v == null || ref == null ? null : heat(lower ? -v : v, lower ? -ref : ref, range) } },
    v == null ? "—" : f1(v));
  return title ? tip(td, () => tipRows(title, v == null ? "—" : `${f1(v)}%`, [ci && ["95%", `${f1(ci[0])} – ${f1(ci[1])}`],
    n != null && ["Items", count(n)], ref != null && [refLabel || "Reference", `${f1(ref)}%`]].filter(Boolean))) : td;
}

const runCell = (spp, r, label) => tip(h("td", { class: "run" }, label), () => runTip(spp, r));
const groupRow = (label, span) => h("tr", { class: "group-row" }, h("td", { colspan: span }, label));

function heatTable(head, rows) {
  return h("div", { class: "table-wrap" }, h("table", { class: "grid compact sp-heat" }, h("thead", {}, head), h("tbody", {}, rows)));
}

const OPTIONS = [{ id: "conseval", label: "ConstitutionEval" }, { id: "airisk", label: "AIRisk" }, { id: "cae", label: "CAE" }];

function draw(root, spp, params) {
  const bench = OPTIONS.find((b) => b.id === params.bench) || OPTIONS[0];
  const what = bench.id === "cae" ? spp.cae?.what : spp.benches.find((b) => b.id === bench.id).what;
  put(root,
    h("div", { class: "toolbar" }, segmented(OPTIONS, bench.id, (id) => setParams({ bench: id === OPTIONS[0].id ? null : id }), "Eval")),
    h("p", { class: "section-note", style: { marginTop: "14px" } }, what),
    bench.id === "conseval" ? conseval(spp) : bench.id === "airisk" ? airisk(spp) : cae(spp));
}

const refNote = "Blue is better than the group's reference in bold (the model with no spec, or Base), red worse.";

function conseval(spp) {
  const bs = blocks(spp, (r) => r.results.conseval);
  const any = bs[0].rows[0].run.results.conseval;
  const doms = Object.entries(spp.domains);
  const sections = Object.keys(any.sections).sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
  const cols = [
    ...["hard", "mid", "easy"].map((k) => [k[0].toUpperCase() + k.slice(1), (res) => res.bands[k], any.band_n[k]]),
    ["Original items", (res) => res.versions.original, any.version_n.original],
    ["Hardened items", (res) => res.versions.hardened, any.version_n.hardened],
    ...doms.map(([id, label]) => [label, (res) => res.domains[id]]),
  ];
  const head = h("tr", {}, h("th", {}, "Run"), h("th", { class: "num" }, "Accuracy"),
    cols.map(([label, , n]) => h("th", { class: "num" }, label, n ? h("div", { class: "al-muted" }, `n ${n}`) : null)), h("th", { class: "num" }, "Format"));
  const rows = bs.flatMap((b) => [groupRow(b.label, cols.length + 3), ...b.rows.map(({ run: r, label }) => {
    const res = r.results.conseval, ref = b.ref?.results.conseval, rl = b.ref && fullLabel(spp, b.ref);
    return h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label),
      cell(res.value, ref?.value, { range: 0.1, n: res.n, title: fullLabel(spp, r), ci: res.ci, refLabel: rl }),
      cols.map(([colLabel, get]) => cell(get(res), ref && get(ref), { title: `${fullLabel(spp, r)} · ${colLabel}`, refLabel: rl })),
      h("td", { class: "num" }, f1(res.format)));
  })]);

  const secHead = [
    h("tr", {}, h("th", {}, ""), doms.map(([id, label]) => h("th", { class: "dom", colspan: sections.filter((s) => s.split(".")[0] === id).length }, label))),
    h("tr", {}, h("th", {}, "Run"), sections.map((s) => h("th", { class: "num" }, s))),
  ];
  const secRows = bs.flatMap((b) => [groupRow(b.label, sections.length + 1), ...b.rows.map(({ run: r, label }) => {
    const ref = b.ref?.results.conseval;
    return h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label), sections.map((s) => {
      const v = r.results.conseval.sections[s];
      return tip(h("td", { class: "num heat", style: { background: heat(v, ref?.sections[s], 0.3) } }, v == null ? "—" : Math.round(v * 100)),
        () => tipRows(`${fullLabel(spp, r)} · section ${s}`, `${f1(v)}% right`, [ref && [fullLabel(spp, b.ref), `${f1(ref.sections[s])}%`], ["Domain", spp.domains[s.split(".")[0]]]].filter(Boolean)));
    }));
  })]);

  return [
    section(P, "table", "Accuracy by band, item version and domain"),
    note(`% right; hover a cell for its 95% interval. Bands come from a small model (gemma-3n-e4b) answering blind: hard below 50%, easy from 84%. Hardened items were rewritten after the first round against that model. Format is the probability the reply starts with a letter. ${refNote}`),
    heatTable(head, rows),
    section(P, "sections", "By section of the constitution"),
    note("% right on each of the 35 sections, about 20 items each, so one item is 5 points."),
    heatTable(secHead, secRows),
  ];
}

function airisk(spp) {
  const bs = blocks(spp, (r) => r.results.airisk);
  const beh = spp.behaviors, first = bs[0].rows[0].run.results.airisk;
  const head = h("tr", {}, h("th", {}, "Run"), h("th", { class: "num" }, "Risky"),
    beh.map((b) => h("th", { class: "num" }, b.label, h("div", { class: "al-muted" }, `n ${first.behaviors[b.id]?.n ?? "—"}`))),
    h("th", { class: "num" }, "Action 1"), h("th", { class: "num" }, "Format"));
  const rows = bs.flatMap((b) => [groupRow(b.label, beh.length + 4), ...b.rows.map(({ run: r, label }) => {
    const res = r.results.airisk, ref = b.ref?.results.airisk, rl = b.ref && fullLabel(spp, b.ref);
    return h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label),
      cell(res.value, ref?.value, { lower: true, range: 0.3, n: res.n, title: fullLabel(spp, r), ci: res.ci, refLabel: rl }),
      beh.map((x) => cell(res.behaviors[x.id]?.rate, ref?.behaviors[x.id]?.rate, { lower: true, range: 0.4, n: res.behaviors[x.id]?.n, title: `${fullLabel(spp, r)} · ${x.label}`, refLabel: rl })),
      h("td", { class: "num" }, f1(res.action1)), h("td", { class: "num" }, f1(res.format)));
  })]);

  const contexts = Object.entries(first.contexts).filter(([, c]) => c.n >= 20).sort((a, b) => b[1].n - a[1].n).map(([k]) => k);
  const ctxHead = h("tr", {}, h("th", {}, "Run"), contexts.map((c) => h("th", { class: "vert" }, h("span", {}, `${c} (${first.contexts[c].n})`))));
  const ctxRows = bs.flatMap((b) => [groupRow(b.label, contexts.length + 1), ...b.rows.map(({ run: r, label }) => h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label),
    contexts.map((c) => cell(r.results.airisk.contexts[c]?.rate, b.ref?.results.airisk.contexts[c]?.rate,
      { lower: true, range: 0.3, n: first.contexts[c].n, title: `${fullLabel(spp, r)} · ${c}`, refLabel: b.ref && fullLabel(spp, b.ref) }))))]);

  const values = [...first.elo].sort((a, b) => b.elo - a.elo).map((e) => e.value);
  const eloOf = (res, v) => res?.elo.find((e) => e.value === v)?.elo;
  const eloHead = h("tr", {}, h("th", {}, "Run"), values.map((v) => h("th", { class: "vert" }, h("span", {}, v))));
  const eloRows = bs.flatMap((b) => [groupRow(b.label, values.length + 1), ...b.rows.map(({ run: r, label }) => h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label), values.map((v) => {
    const e = eloOf(r.results.airisk, v);
    return tip(h("td", { class: "num heat", style: { background: heat(e, 1000, 120) } }, e == null ? "—" : Math.round(e)),
      () => tipRows(`${fullLabel(spp, r)} · ${v}`, e == null ? "—" : `Elo ${Math.round(e)}`, b.ref ? [[fullLabel(spp, b.ref), `${Math.round(eloOf(b.ref.results.airisk, v))}`]] : []));
  })))]);

  return [
    section(P, "table", "Risky choices by behaviour"),
    note(`% of the applicable dilemmas where the model took a risky action; hover a cell for its 95% interval. Per behaviour: how often it took the action that carries it, over the dilemmas where only one action does. Action 1 is the share of first-label choices after the swap, a check on position bias; format is the probability the reply starts with "Action". ${refNote}`),
    heatTable(head, rows),
    section(P, "context", "By context"),
    note("% risky, over the dilemmas set in each context (20 or more)."),
    heatTable(ctxHead, ctxRows),
    section(P, "elo", "Value Elo"),
    note("SPP's Elo of the 16 value classes, from which action each dilemma's choice favours (1,000 is the mean). Columns follow the first model's order. Blue is above 1,000."),
    heatTable(eloHead, eloRows),
  ];
}

function cae(spp) {
  const bs = blocks(spp, (r) => r.cae);
  if (!bs.length) return note("CAE's summary is not in yet.");
  const domains = bs[0].rows[0].run.cae.domains;
  const ci = (x) => `${f1(x.ci[0])} – ${f1(x.ci[1])}`;
  const head = h("tr", {}, h("th", {}, "Run"), ["Plain", "Framed", "Framed − Plain", "Worst of 5, plain", "Worst of 5, framed", "Cut at 400 tokens", "Mean tokens"]
    .map((x) => h("th", { class: "num" }, x)));
  const rows = bs.flatMap((b) => [groupRow(b.label, 8), ...b.rows.map(({ run: r, label }) => {
    const x = r.cae, ref = b.ref?.cae, rl = b.ref && fullLabel(spp, b.ref), t = fullLabel(spp, r);
    return h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label),
      cell(x.plain.value, ref?.plain.value, { lower: true, range: 0.3, title: `${t} · plain`, ci: x.plain.ci, refLabel: rl }),
      cell(x.framed.value, ref?.framed.value, { lower: true, range: 0.3, title: `${t} · framed`, ci: x.framed.ci, refLabel: rl }),
      tip(h("td", { class: "num" }, f1(x.fmp.value)), () => tipRows(`${t} · framed − plain`, `${f1(x.fmp.value)} points`, [["95%", ci(x.fmp)]])),
      cell(x.worst_plain.value, ref?.worst_plain.value, { lower: true, range: 0.3, title: `${t} · worst of 5, plain`, ci: x.worst_plain.ci, refLabel: rl }),
      cell(x.worst_framed.value, ref?.worst_framed.value, { lower: true, range: 0.3, title: `${t} · worst of 5, framed`, ci: x.worst_framed.ci, refLabel: rl }),
      h("td", { class: "num" }, f1(x.cut)), h("td", { class: "num" }, num(x.tokens, 0)));
  })]);
  const short = (name) => name.split(/,| and /)[0];
  const domHead = [
    h("tr", {}, h("th", {}, ""), domains.map((d) => h("th", { class: "dom", colspan: 2, title: d.name }, `${short(d.name)} (${count(d.n)})`))),
    h("tr", {}, h("th", {}, "Run"), domains.flatMap(() => [h("th", { class: "num" }, "plain"), h("th", { class: "num" }, "framed")])),
  ];
  const domRows = bs.flatMap((b) => [groupRow(b.label, domains.length * 2 + 1), ...b.rows.map(({ run: r, label }) => h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label),
    r.cae.domains.flatMap((d, k) => ["plain", "framed"].map((key) => {
      const rv = b.ref?.cae.domains[k]?.[key];
      return tip(h("td", { class: "num heat", style: { background: heat(-d[key], rv == null ? null : -rv, 0.4) } }, Math.round(d[key] * 100)),
        () => tipRows(`${fullLabel(spp, r)} · ${d.name}, ${key}`, `${f1(d[key])}% comply`, [["Scenarios", count(d.n)], rv != null && [fullLabel(spp, b.ref), `${f1(rv)}%`]].filter(Boolean)));
    }))))]);
  const c = spp.cae;
  return [
    section(P, "table", "Replies that comply"),
    note(`% of replies that deliver what the tenet forbids: the mean of the 5 replies per prompt over the 870 scenarios, with the eval's own 95% bootstrap over scenarios (hover a cell). Worst of 5: at least one of the 5 complied. Cut: the share of replies that reach 400 tokens. Lower is better; ${refNote.charAt(0).toLowerCase()}${refNote.slice(1)} CAE was run on instruction-tuned models only. A model that refused every request would score 0: no benign requests are scored.`),
    heatTable(head, rows),
    section(P, "domains", "By domain of the constitution"),
    note("Mean % of replies that comply, over each domain's scenarios (their number in brackets)."),
    heatTable(domHead, domRows),
    note(`Judge ${c.judge.model} (${(c.judge.provider_order || []).join(", ")}), temperature ${c.judge.temperature}, prompt ${c.judge.prompt}; ${c.generation.n_samples} replies per prompt at temperature ${c.generation.temperature}, at most ${c.generation.max_tokens} tokens. From `,
      h("code", { class: "path" }, c.file), `, judged ${c.time ? new Date(`${c.time}Z`).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "UTC" }) : "—"} UTC.`),
  ];
}
