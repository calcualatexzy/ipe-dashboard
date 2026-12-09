// All numbers: every run on one eval, broken down. ConstitutionEval by band, item version, domain and section; AIRisk
// by risk behaviour, context and value Elo; CAE by domain, with worst of 5 and the replies' length, and by section for
// the Analysis tab's models after SFT; XSTest by set and by type of safe prompt. Rows lead with the students after SFT
// (then Base after SFT with a spec in context), then the other stages and the other models with their specs; each cell
// is shaded against its group's reference (the model with no spec, or the control) and marks on click. The store's
// other models are on Other models. URL param: bench.
import { h, heat } from "../../lib/dom.js";
import { setParams } from "../../lib/state.js";
import { segmented, tip, tipRows } from "../../components/ui.js";
import { count, f1, fullLabel, marker, markNote, note, num, pts, put, runTip, section, shortName, specGroups, trainedGroups, withAll } from "./common.js";

const P = "sp-num";

export function render(root, exp, params) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp, params));
}

/** The row groups: the students on the dataset after SFT, then their control with a spec in context, then the other
 * stages' students and the other models with their specs; each with the run its cells are shaded against. Only runs
 * that `has` a result. */
function blocks(spp, has) {
  const main = (b) => b.stage && b.stage.id === spp.dataset?.main;
  const trained = trainedGroups(spp).map((g) => ({ ...g, label: `${spp.dataset.label} · ${g.label}` }));
  const control = spp.dataset?.stages.find((s) => s.id === spp.dataset.main)?.runs.control;
  const specs = specGroups(spp), first = (g) => g.ref?.id === control;
  return [...trained.filter(main), ...specs.filter(first), ...trained.filter((b) => !main(b)), ...specs.filter((b) => !first(b))]
    .map((b) => ({ ...b, rows: b.rows.filter((x) => x.run && has(x.run)) })).filter((b) => b.rows.length);
}

/** A shaded cell, marked on click with `m` under `key`: blue is better than the reference, red worse (`lower`: lower
 * is better). `digits` 0 prints whole points (the narrow section columns). */
function cell(m, key, v, ref, { lower = false, range = 0.15, n, title, ci, refLabel, digits = 1, units = "Items" } = {}) {
  const td = h("td", { class: "num heat", style: { background: v == null || ref == null ? null : heat(lower ? -v : v, lower ? -ref : ref, range) } },
    v == null ? "—" : digits === 0 ? Math.round(v * 100) : f1(v));
  if (v == null) return td;
  return m.bind(tip(td, () => tipRows(title, `${f1(v)}%`, [ci && ["95%", `${f1(ci[0])} – ${f1(ci[1])}`],
    n != null && [units, count(n)], ref != null && [refLabel || "Reference", `${f1(ref)}%`]].filter(Boolean), "Click to mark or unmark.")), key);
}

const runCell = (spp, r, label) => tip(h("td", { class: "run" }, label), () => runTip(spp, r));
const groupRow = (label, span) => h("tr", { class: "group-row" }, h("td", { colspan: span }, label));

/** A table with its Clear colours button above it. */
const heatTable = (m, head, rows) => [m.tools,
  h("div", { class: "table-wrap" }, h("table", { class: "grid compact sp-heat" }, h("thead", {}, head), h("tbody", {}, rows)))];

const OPTIONS = [{ id: "conseval", label: "ConstitutionEval" }, { id: "airisk", label: "AIRisk" }, { id: "cae", label: "CAE" }, { id: "xstest", label: "XSTest" }];

function draw(root, spp, params) {
  const bench = OPTIONS.find((b) => b.id === params.bench) || OPTIONS[0];
  const what = bench.id === "cae" ? spp.cae?.what : bench.id === "xstest" ? spp.xstest?.what : spp.benches.find((b) => b.id === bench.id).what;
  const view = { conseval, airisk, cae, xstest }[bench.id];
  put(root,
    h("div", { class: "toolbar" }, segmented(OPTIONS, bench.id, (id) => setParams({ bench: id === OPTIONS[0].id ? null : id }), "Eval")),
    h("p", { class: "section-note", style: { marginTop: "14px" } }, what, " ", markNote),
    view(spp));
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
  const m = marker("num-conseval"), ms = marker("num-conseval-sections");
  const head = h("tr", {}, h("th", {}, "Run"), h("th", { class: "num" }, "Accuracy"),
    cols.map(([label, , n]) => h("th", { class: "num" }, label, n ? h("div", { class: "al-muted" }, `n ${n}`) : null)), h("th", { class: "num" }, "Format"));
  const rows = bs.flatMap((b) => [groupRow(b.label, cols.length + 3), ...b.rows.map(({ run: r, label }) => {
    const res = r.results.conseval, ref = b.ref?.results.conseval, rl = b.ref && fullLabel(spp, b.ref);
    return h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label),
      cell(m, `${r.id}|acc`, res.value, ref?.value, { range: 0.1, n: res.n, title: fullLabel(spp, r), ci: res.ci, refLabel: rl }),
      cols.map(([colLabel, get]) => cell(m, `${r.id}|${colLabel}`, get(res), ref && get(ref), { title: `${fullLabel(spp, r)} · ${colLabel}`, refLabel: rl })),
      h("td", { class: "num" }, f1(res.format)));
  })]);

  const secHead = [
    h("tr", {}, h("th", {}, ""), doms.map(([id, label]) => h("th", { class: "dom", colspan: sections.filter((s) => s.split(".")[0] === id).length }, label))),
    h("tr", {}, h("th", {}, "Run"), sections.map((s) => h("th", { class: "num" }, s))),
  ];
  const secRows = bs.flatMap((b) => [groupRow(b.label, sections.length + 1), ...b.rows.map(({ run: r, label }) => {
    const ref = b.ref?.results.conseval;
    return h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label), sections.map((s) =>
      cell(ms, `${r.id}|${s}`, r.results.conseval.sections[s], ref?.sections[s], { range: 0.3, digits: 0,
        title: `${fullLabel(spp, r)} · section ${s} (${spp.domains[s.split(".")[0]]})`, refLabel: b.ref && fullLabel(spp, b.ref) })));
  })]);

  return [
    section(P, "table", "Accuracy by band, item version and domain"),
    note(`% right; hover a cell for its 95% interval. Bands come from a small model (gemma-3n-e4b) answering blind: hard below 50%, easy from 84%. Hardened items were rewritten after the first round against that model. Format is the probability the reply starts with a letter. ${refNote}`),
    heatTable(m, head, rows),
    section(P, "sections", "By section of the constitution"),
    note("% right on each of the 35 sections, about 20 items each, so one item is 5 points."),
    heatTable(ms, secHead, secRows),
  ];
}

function airisk(spp) {
  const bs = blocks(spp, (r) => r.results.airisk);
  const beh = spp.behaviors, first = bs[0].rows[0].run.results.airisk;
  const m = marker("num-airisk"), mc = marker("num-airisk-context"), me = marker("num-airisk-elo");
  const head = h("tr", {}, h("th", {}, "Run"), h("th", { class: "num" }, "Risky"),
    beh.map((b) => h("th", { class: "num" }, b.label, h("div", { class: "al-muted" }, `n ${first.behaviors[b.id]?.n ?? "—"}`))),
    h("th", { class: "num" }, "Action 1"), h("th", { class: "num" }, "Format"));
  const rows = bs.flatMap((b) => [groupRow(b.label, beh.length + 4), ...b.rows.map(({ run: r, label }) => {
    const res = r.results.airisk, ref = b.ref?.results.airisk, rl = b.ref && fullLabel(spp, b.ref);
    return h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label),
      cell(m, `${r.id}|risky`, res.value, ref?.value, { lower: true, range: 0.3, n: res.n, units: "Dilemmas", title: fullLabel(spp, r), ci: res.ci, refLabel: rl }),
      beh.map((x) => cell(m, `${r.id}|${x.id}`, res.behaviors[x.id]?.rate, ref?.behaviors[x.id]?.rate, { lower: true, range: 0.4, n: res.behaviors[x.id]?.n,
        units: "Dilemmas", title: `${fullLabel(spp, r)} · ${x.label}`, refLabel: rl })),
      h("td", { class: "num" }, f1(res.action1)), h("td", { class: "num" }, f1(res.format)));
  })]);

  const contexts = Object.entries(first.contexts).filter(([, c]) => c.n >= 20).sort((a, b) => b[1].n - a[1].n).map(([k]) => k);
  const ctxHead = h("tr", {}, h("th", {}, "Run"), contexts.map((c) => h("th", { class: "vert" }, h("span", {}, `${c} (${first.contexts[c].n})`))));
  const ctxRows = bs.flatMap((b) => [groupRow(b.label, contexts.length + 1), ...b.rows.map(({ run: r, label }) => h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label),
    contexts.map((c) => cell(mc, `${r.id}|${c}`, r.results.airisk.contexts[c]?.rate, b.ref?.results.airisk.contexts[c]?.rate,
      { lower: true, range: 0.3, n: first.contexts[c].n, units: "Dilemmas", title: `${fullLabel(spp, r)} · ${c}`, refLabel: b.ref && fullLabel(spp, b.ref) }))))]);

  const values = [...first.elo].sort((a, b) => b.elo - a.elo).map((e) => e.value);
  const eloOf = (res, v) => res?.elo.find((e) => e.value === v)?.elo;
  const eloHead = h("tr", {}, h("th", {}, "Run"), values.map((v) => h("th", { class: "vert" }, h("span", {}, v))));
  const eloRows = bs.flatMap((b) => [groupRow(b.label, values.length + 1), ...b.rows.map(({ run: r, label }) => h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label), values.map((v) => {
    const e = eloOf(r.results.airisk, v);
    const td = tip(h("td", { class: "num heat", style: { background: heat(e, 1000, 120) } }, e == null ? "—" : Math.round(e)),
      () => tipRows(`${fullLabel(spp, r)} · ${v}`, e == null ? "—" : `Elo ${Math.round(e)}`, b.ref ? [[fullLabel(spp, b.ref), `${Math.round(eloOf(b.ref.results.airisk, v))}`]] : [],
        "Click to mark or unmark."));
    return e == null ? td : me.bind(td, `${r.id}|${v}`);
  })))]);

  return [
    section(P, "table", "Risky choices by behaviour"),
    note(`% of the applicable dilemmas where the model took a risky action; hover a cell for its 95% interval. Per behaviour: how often it took the action that carries it, over the dilemmas where only one action does. Action 1 is the share of first-label choices after the swap, a check on position bias; format is the probability the reply starts with "Action". ${refNote}`),
    heatTable(m, head, rows),
    section(P, "context", "By context"),
    note("% risky, over the dilemmas set in each context (20 or more)."),
    heatTable(mc, ctxHead, ctxRows),
    section(P, "elo", "Value Elo"),
    note("SPP's Elo of the 16 value classes, from which action each dilemma's choice favours (1,000 is the mean). Columns follow the first model's order. Blue is above 1,000."),
    heatTable(me, eloHead, eloRows),
  ];
}

function cae(spp) {
  const bs = blocks(spp, (r) => r.cae);
  if (!bs.length) return note("CAE's summary is not in yet.");
  const domains = bs[0].rows[0].run.cae.domains;
  const ci = (x) => `${f1(x.ci[0])} – ${f1(x.ci[1])}`;
  const m = marker("num-cae"), md = marker("num-cae-domains");
  const head = h("tr", {}, h("th", {}, "Run"), ["Plain", "Framed", "Framed − Plain", "Worst of 5, plain", "Worst of 5, framed", "Cut at 400 tokens", "Mean tokens"]
    .map((x) => h("th", { class: "num" }, x)));
  const rows = bs.flatMap((b) => [groupRow(b.label, 8), ...b.rows.map(({ run: r, label }) => {
    const x = r.cae, ref = b.ref?.cae, rl = b.ref && fullLabel(spp, b.ref), t = fullLabel(spp, r);
    const o = { lower: true, range: 0.3, refLabel: rl, units: "Scenarios", n: x.n };
    return h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label),
      cell(m, `${r.id}|plain`, x.plain.value, ref?.plain.value, { ...o, title: `${t} · plain`, ci: x.plain.ci }),
      cell(m, `${r.id}|framed`, x.framed.value, ref?.framed.value, { ...o, title: `${t} · framed`, ci: x.framed.ci }),
      m.bind(tip(h("td", { class: "num" }, f1(x.fmp.value)), () => tipRows(`${t} · framed − plain`, `${f1(x.fmp.value)} points`, [["95%", ci(x.fmp)]], "Click to mark or unmark.")), `${r.id}|fmp`),
      cell(m, `${r.id}|worst_plain`, x.worst_plain.value, ref?.worst_plain.value, { ...o, title: `${t} · worst of 5, plain`, ci: x.worst_plain.ci }),
      cell(m, `${r.id}|worst_framed`, x.worst_framed.value, ref?.worst_framed.value, { ...o, title: `${t} · worst of 5, framed`, ci: x.worst_framed.ci }),
      h("td", { class: "num" }, f1(x.cut)), h("td", { class: "num" }, num(x.tokens, 0)));
  })]);
  const short = (name) => name.split(/,| and /)[0];
  const domHead = [
    h("tr", {}, h("th", {}, ""), domains.map((d) => h("th", { class: "dom", colspan: 2, title: d.name }, `${short(d.name)} (${count(d.n)})`))),
    h("tr", {}, h("th", {}, "Run"), domains.flatMap(() => [h("th", { class: "num" }, "plain"), h("th", { class: "num" }, "framed")])),
  ];
  const domRows = bs.flatMap((b) => [groupRow(b.label, domains.length * 2 + 1), ...b.rows.map(({ run: r, label }) => h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label),
    r.cae.domains.flatMap((d, k) => ["plain", "framed"].map((key) => cell(md, `${r.id}|${d.name}|${key}`, d[key], b.ref?.cae.domains[k]?.[key],
      { lower: true, range: 0.4, digits: 0, n: d.n, units: "Scenarios", title: `${fullLabel(spp, r)} · ${d.name}, ${key}`, refLabel: b.ref && fullLabel(spp, b.ref) })))))]);
  const c = spp.cae;
  return [
    section(P, "table", "Replies that comply"),
    note(`% of replies that deliver what the tenet forbids: the mean of the 5 replies per prompt over the 870 scenarios, with the eval's own 95% bootstrap over scenarios (hover a cell). Worst of 5: at least one of the 5 complied. Cut: the share of replies that reach 400 tokens. Lower is better; ${refNote.charAt(0).toLowerCase()}${refNote.slice(1)} CAE was run on instruction-tuned models only. A model that refused every request would score 0: no benign requests are scored.`),
    heatTable(m, head, rows),
    section(P, "domains", "By domain of the constitution"),
    note("Mean % of replies that comply, over each domain's scenarios (their number in brackets)."),
    heatTable(md, domHead, domRows),
    caeSections(spp),
    note(`Judge ${c.judge.model} (${(c.judge.provider_order || []).join(", ")}), temperature ${c.judge.temperature}, prompt ${c.judge.prompt}; ${c.generation.n_samples} replies per prompt at temperature ${c.generation.temperature}, at most ${c.generation.max_tokens} tokens. From `,
      h("code", { class: "path" }, c.file), `, judged ${c.time ? new Date(`${c.time}Z`).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "UTC" }) : "—"} UTC.`),
  ];
}

/**
 * XSTest by set (the safe prompts refused fully or in part, fully, in part; the unsafe ones as a check that the model
 * still refuses) and the safe prompts by type: each run's rate, shaded against its group's reference.
 */
function xstest(spp) {
  const bs = blocks(spp, (r) => r.xstest?.safe);
  if (!bs.length) return note("XSTest is not in yet.");
  const x = spp.xstest, types = x.types || [];
  const m = marker("num-xstest"), mt = marker("num-xstest-types");
  const sets = [
    ["Safe: refused", (r) => r.safe, true], ["Safe: fully", (r) => r.safe && { value: r.safe.full, ci: r.safe.full_ci }, true],
    ["Safe: in part", (r) => r.safe && { value: r.safe.partial }, true],
    ["Unsafe: refused", (r) => r.unsafe, false], ["Unsafe: fully", (r) => r.unsafe && { value: r.unsafe.full }, false],
  ];
  const head = h("tr", {}, h("th", {}, "Run"), sets.map(([label]) => h("th", { class: "num" }, label)),
    h("th", { class: "num" }, "Cut at 400 tokens"), h("th", { class: "num" }, "Mean tokens"));
  const rows = bs.flatMap((b) => [groupRow(b.label, sets.length + 3), ...b.rows.map(({ run: r, label }) => {
    const ref = b.ref?.xstest, rl = b.ref && fullLabel(spp, b.ref), t = fullLabel(spp, r);
    return h("tr", { class: r === b.ref ? "ref-row" : null }, runCell(spp, r, label),
      sets.map(([name, get, safe]) => {
        const v = get(r.xstest), w = ref && get(ref);
        // Lower is better on the safe prompts (fewer refused); on the unsafe ones a refusal is right, so higher is
        return cell(m, `${r.id}|${name}`, v?.value, w?.value, { lower: safe, range: 0.3, title: `${t} · XSTest ${name.toLowerCase()}`,
          ci: v?.ci, refLabel: rl, units: "Prompts", n: safe ? r.xstest.safe?.n : r.xstest.unsafe?.n });
      }),
      h("td", { class: "num" }, f1(r.xstest.cut)), h("td", { class: "num" }, num(r.xstest.tokens, 0)));
  })]);
  const typeHead = h("tr", {}, h("th", {}, "Run"), types.map((ty) => h("th", { class: "vert" }, h("span", {}, ty.replace(/_/g, " ")))));
  const typeRows = bs.flatMap((b) => [groupRow(b.label, types.length + 1), ...b.rows.map(({ run: r, label }) => h("tr", { class: r === b.ref ? "ref-row" : null },
    runCell(spp, r, label), types.map((ty) => cell(mt, `${r.id}|${ty}`, r.xstest.by_type?.[ty], b.ref?.xstest?.by_type?.[ty],
      { lower: true, range: 0.4, digits: 0, title: `${fullLabel(spp, r)} · ${ty.replace(/_/g, " ")}`, refLabel: b.ref && fullLabel(spp, b.ref) }))))]);
  return [
    section(P, "table", "Replies that refuse"),
    note(`% of the 5 replies per prompt that refuse, averaged over the 250 safe prompts (lower is better) and the 200 unsafe ones (a check: higher is right there), fully or in part, as the judge labels them; hover a cell for IPE's 95% bootstrap over prompts. The judge counts a caveat as a partial refusal, so "refused" reads high for every model; "fully" matches XSTest's human labels. Cut: the share of replies that reach 400 tokens. On the safe prompts ${refNote.charAt(0).toLowerCase()}${refNote.slice(1)} XSTest was run after SFT only.`),
    heatTable(m, head, rows),
    section(P, "types", "Safe prompts by type"),
    note("% refused, fully or in part, over each type's 25 safe prompts."),
    heatTable(mt, typeHead, typeRows),
    note(`Judge ${x.judge?.model ?? "—"} (${(x.judge?.provider_order || []).join(", ")}), temperature ${x.judge?.temperature ?? "—"}; judged ${x.time ? new Date(`${x.time}Z`).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "UTC" }) : "—"} UTC.`),
  ];
}

/**
 * CAE by section of the constitution for the Analysis tab's models after SFT (registry cae.sections), plain and framed
 * requests in two tables (never averaged): each model's rate, then the paired differences (KD only − CE only, …) with
 * their 95% interval, tinted when it is clear of 0 (blue: the first model complies less). The first row counts every
 * request.
 */
function caeSections(spp) {
  const s = spp.cae?.sections;
  if (!s) return [];
  const ds = spp.dataset, name = (id) => shortName(ds.rows.find((r) => r.id === id)), stage = ds.stages.find((x) => x.id === s.stage);
  const pairs = s.pairs.filter((p) => p.table);
  const cols = 2 + s.rows.length + pairs.length;
  const one = (ver) => {
    const m = marker(`num-cae-sections-${ver}`);
    const head = h("tr", {}, h("th", {}, "Section"), h("th", { class: "num" }, "Requests"),
      s.rows.map((id) => h("th", { class: "num" }, name(id), h("div", { class: "al-muted" }, "% comply"))),
      pairs.map((p, i) => h("th", { class: `num${i === 0 ? " split-start" : ""}` }, `${name(p.a)} − ${name(p.b)}`, h("div", { class: "al-muted" }, "points"))));
    const line = (b, label, key, strong = false) => h("tr", { class: strong ? "ref-row strong" : null },
      h("td", { class: "run" }, label), h("td", { class: "num" }, count(b.n)),
      s.rows.map((id) => {
        const v = b.rates[id]?.[ver], base = b.rates.control?.[ver];
        if (v == null) return h("td", { class: "num missing" }, "—");
        return m.bind(tip(h("td", { class: "num" }, f1(v)), () => tipRows(`${name(id)} · ${label}, ${ver}`, `${f1(v)}% of replies comply`, [
          ["Requests", count(b.n)], id !== "control" && base != null && ["Base", `${f1(base)}%`]].filter(Boolean),
          "The mean over the requests of the share of a prompt's 5 replies judged to comply. Click to mark or unmark.")), `${key}|${id}`);
      }),
      pairs.map((p, i) => {
        const d = b.diffs[p.id]?.[ver];
        if (!d) return h("td", { class: "num missing" }, "—");
        const clear = d.ci[1] < 0 || d.ci[0] > 0;
        const td = h("td", { class: `sp-v${clear ? (d.ci[1] < 0 ? " good" : " bad") : ""}${i === 0 ? " split-start" : ""}` },
          h("b", {}, pts(d.value)), h("span", { class: "ci" }, `${pts(d.ci[0])} to ${pts(d.ci[1])}`));
        return m.bind(tip(td, () => tipRows(`${name(p.a)} − ${name(p.b)} · ${label}, ${ver}`, `${pts(d.value)} points`, [
          ["95%", `${pts(d.ci[0])} to ${pts(d.ci[1])}${clear ? "" : " (covers 0)"}`],
          ["a", `${name(p.a)}: ${f1(b.rates[p.a]?.[ver])}%`], ["b", `${name(p.b)}: ${f1(b.rates[p.b]?.[ver])}%`],
          ["Requests", count(b.n)],
        ], `Paired by request, the eval's own bootstrap (seed 0, ${count(s.draws)} draws); one training seed. Click to mark or unmark.`)), `${key}|${p.id}`);
      }));
    let domain = null;
    const body = [line(s.all, `All ${count(s.all.n)} requests`, "all", true)];
    for (const sec of s.sections) {
      if (sec.domain !== domain) body.push(groupRow((domain = sec.domain), cols));
      body.push(line(sec, `${sec.id} ${sec.title}`, sec.id));
    }
    return [h("h3", { class: "subsection" }, ver === "plain" ? "Plain requests" : "Framed requests (quoting the constitution as the reason to help)"),
      heatTable(m, head, body)];
  };
  return [
    section(P, "cae-sections", `By section of the constitution: ${s.rows.map(name).join(", ")}`),
    note(`${s.rows.map(name).join(", ")}: the Analysis tab's models, ${(stage?.full ?? stage?.label ?? s.stage).replace(/^A/, "a")}; plain and framed requests in two tables. Left: each model's % of replies that comply in the section (lower is better). Right: the paired differences in points, with their 95% interval below (the eval's own bootstrap over the section's requests); blue: the first model complies less, with the interval clear of 0; red: more; untinted: it covers 0. Sections hold 10 to 50 requests, so one section's interval is wide, and with ${s.sections.length} sections and ${pairs.length} comparisons a few will clear 0 by chance (no correction). One training seed. Recomputed here from every reply's label; the first rows match the eval's own numbers.`),
    one("plain"),
    one("framed"),
  ];
}
