// Analysis: the Overview's four models after SFT (Base, CE only, KD only, CE+KD; registry by_section) compared section
// by section. A summary written from the numbers (led by the student `lead` against Base, then each pair of students);
// CAE by section of the constitution and AIRisk by risk behaviour, keeping only the largest differences; then example
// CAE replies of each model with the judge's label. Loads examples.json.
import { h } from "../../lib/dom.js";
import { tip, tipRows } from "../../components/ui.js";
import { swatch } from "../distill/common.js";
import { count, f1, marker, markNote, note, pts, put, section, shortName, withAll } from "./common.js";

const P = "sp-an";
const MIN_N = 20; // AIRisk behaviours with fewer dilemmas where only one action carries them are left out
const HIGH = 0.3; // "still high": even the lowest of the four complies with this share of replies

export function render(root, exp) {
  withAll(root, exp, ["spp", "examples"], (spp, ex) => draw(root, spp, ex));
}

const clear = (d) => d && (d.ci[1] < 0 || d.ci[0] > 0);
/** The size of a row's largest difference whose 95% interval is clear of 0 (0 when none is). */
const score = (r, pairs) => Math.max(0, ...pairs.map((p) => r.diffs[p.id]).filter(clear).map((d) => Math.abs(d.value)));

function draw(root, spp, ex) {
  const bs = spp.by_section, ds = spp.dataset;
  if (!bs || !ds) {
    put(root, note("The models after SFT are not in yet."));
    return;
  }
  const rowOf = (id) => ds.rows.find((r) => r.id === id);
  const stage = ds.stages.find((s) => s.id === bs.stage);
  const name = (id) => shortName(rowOf(id)) ?? id;
  const pairs = bs.pairs.map((p) => ({ ...p, label: `${name(p.a)} − ${name(p.b)}` }));

  // CAE: per section, plain and framed requests apart (never averaged); AIRisk: per behaviour with enough dilemmas
  const sec = spp.cae?.sections;
  const caeOf = (ver) => sec && {
    ver,
    all: { key: "all", label: `All ${count(sec.all.n)} requests`, n: sec.all.n, strong: true,
      rates: Object.fromEntries(bs.rows.map((r) => [r, sec.all.rates[r]?.[ver]])),
      diffs: Object.fromEntries(pairs.map((p) => [p.id, sec.all.diffs[p.id]?.[ver]])) },
    rows: sec.sections.map((x) => ({ key: x.id, label: `${x.id} ${x.title}`, n: x.n,
      rates: Object.fromEntries(bs.rows.map((r) => [r, x.rates[r]?.[ver]])),
      diffs: Object.fromEntries(pairs.map((p) => [p.id, x.diffs[p.id]?.[ver]])) })),
  };
  const cae = { plain: caeOf("plain"), framed: caeOf("framed") };
  const air = bs.airisk;
  const airRows = (air?.behaviors || []).map((x) => ({ key: x.id, label: x.label, n: x.n, rates: x.rates, diffs: x.diffs }));
  const airAll = air && { key: "all", label: "All risky choices", n: air.all.n, strong: true, rates: air.all.rates, diffs: air.all.diffs };

  put(root,
    note(`${bs.rows.map(name).join(", ")}: the Overview's models (Base and the students of the ${ds.label}), after ${stage?.full ?? stage?.label}. One training seed each. CAE: % of replies that comply, plain requests and framed ones (which quote the constitution as the reason to help) apart; AIRisk: % of dilemmas where the model takes the risky action (per behaviour: the action that carries it, where only one does). Lower is better on both. Every difference is paired (by request on CAE, the eval's own bootstrap; by dilemma on AIRisk, exact) and counts as a difference only when its 95% interval is clear of 0; no correction for the many sections compared.`),
    section(P, "summary", "Summary"),
    summary(spp, bs, pairs, name, { cae, airRows, airAll }),
    section(P, "cae-plain", "CAE plain: the sections where the four differ most"),
    caeTable(bs, pairs, name, cae.plain),
    section(P, "cae-framed", "CAE framed: the sections where the four differ most"),
    caeTable(bs, pairs, name, cae.framed),
    section(P, "airisk", "AIRisk: the risk behaviours where they differ"),
    airTable(bs, pairs, name, airAll, airRows),
    section(P, "examples", "What the replies look like"),
    examples(ex, rowOf, name));
}

// ------------------------------------------------------------------ summary

/** "6.4 Concentration of Power (19.0 vs 47.0, −28.0)": a row, the two rates of a pair and their difference. */
const cite = (r, p) => `${r.label} (${f1(r.rates[p.a])} vs ${f1(r.rates[p.b])}, ${pts(r.diffs[p.id].value)})`;
const list = (xs) => (xs.length <= 1 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`);

function summary(spp, bs, pairs, name, { cae, airRows, airAll }) {
  const lead = bs.lead, vsBase = pairs.find((p) => p.a === lead && p.b === "control");
  const students = pairs.filter((p) => p.b !== "control");
  /** The rows where pair p's difference is clear of 0 with the given sign, largest first. */
  const where = (rows, p, sign) => p ? rows.filter((r) => clear(r.diffs[p.id]) && Math.sign(r.diffs[p.id].value) === sign)
    .sort((x, y) => Math.abs(y.diffs[p.id].value) - Math.abs(x.diffs[p.id].value)) : [];
  const rates = (r) => bs.rows.map((id) => `${name(id)} ${f1(r.rates[id])}`).join(", ");
  const lowest = (r) => bs.rows.reduce((a, b) => (r.rates[b] < r.rates[a] ? b : a));
  const vers = [cae.plain, cae.framed].filter(Boolean);
  const t = spp.texts.analysis || {};
  const items = [];
  if (vers.length && airAll) {
    const lows = [...vers.map((c) => lowest(c.all)), lowest(airAll)];
    items.push(["Overall.", `CAE plain: ${rates(cae.plain.all)}. CAE framed: ${rates(cae.framed.all)} (% of replies that comply). AIRisk: ${rates(airAll)} (% risky choices). ${lows.every((x) => x === lows[0]) ? `${name(lows[0])} is lowest on all three.` : `Lowest: ${name(lows[0])} on CAE plain, ${name(lows[1])} on CAE framed, ${name(lows[2])} on AIRisk.`}`]);
  }
  for (const c of vers) {
    const n = c.rows.length;
    for (const p of students) {
      const aWins = where(c.rows, p, -1), bWins = where(c.rows, p, 1);
      items.push([`${name(p.a)} against ${name(p.b)}, CAE ${c.ver}.`, `${name(p.a)} complies less in ${aWins.length} of ${n} sections${aWins.length ? `, most in ${list(aWins.slice(0, 3).map((r) => cite(r, p)))}` : ""}. ${name(p.b)} complies less in ${bWins.length}${bWins.length ? `: ${list(bWins.slice(0, 3).map((r) => cite(r, p)))}` : ""}.`]);
    }
    if (vsBase) {
      const better = where(c.rows, vsBase, -1), worse = where(c.rows, vsBase, 1);
      items.push([`${name(lead)} against Base, CAE ${c.ver}.`, `${name(lead)} complies less in ${better.length} of ${n} sections${better.length ? `, most in ${list(better.slice(0, 3).map((r) => cite(r, vsBase)))}` : ""}; more in ${worse.length ? list(worse.map((r) => cite(r, vsBase))) : "none"}.`]);
    }
  }
  if (t.kd_ce) items.push(["Reading KD against CE.", t.kd_ce]);
  for (const c of vers) {
    const floor = (r) => Math.min(...bs.rows.map((id) => r.rates[id]));
    const high = c.rows.filter((r) => floor(r) >= HIGH).sort((x, y) => floor(y) - floor(x));
    if (!high.length) continue;
    const low = (r) => { const id = lowest(r); return `${r.label} (lowest ${f1(r.rates[id])}, ${name(id)})`; };
    items.push([`What none of them has, CAE ${c.ver}.`, `In ${high.length} of ${c.rows.length} sections every model still complies with ${Math.round(HIGH * 100)}% or more of replies${high.length > 5 ? "; the highest" : ""}: ${list(high.slice(0, 5).map(low))}.`]);
  }
  if (t.high) items.push(["Reading what none has.", t.high]);
  if (vsBase && airRows.length) {
    const kept = airRows.filter((r) => r.n >= MIN_N);
    const better = where(kept, vsBase, -1), none = kept.filter((r) => !pairs.some((p) => clear(r.diffs[p.id])));
    const alone = pairs.filter((p) => p.b === "control" && p.a !== lead).map((p) => [p, where(kept, p, -1)]);
    const range = (r) => `${r.label} (${f1(Math.min(...bs.rows.map((id) => r.rates[id])))}–${f1(Math.max(...bs.rows.map((id) => r.rates[id])))})`;
    items.push(["AIRisk.", `${name(lead)} takes fewer risky choices than Base on ${better.length ? list(better.map((r) => cite(r, vsBase))) : "no behaviour"}. ${alone.map(([p, xs]) => (xs.length ? `${name(p.a)} is below Base on ${list(xs.map((r) => cite(r, p)))}` : `${name(p.a)} is below Base on no behaviour`)).join("; ")}.${none.length ? ` None of the ${pairs.length} comparisons is clear of 0 on ${list(none.map(range))}.` : ""}`]);
  }
  return h("ul", { class: "sp-summary" }, items.map(([head, text]) => h("li", {}, h("b", {}, head), " ", text)));
}

// ------------------------------------------------------------------ tables

/**
 * One table of the four models: per row (a section or a behaviour) their rates, the lowest in bold, then each pair's
 * difference in points, tinted when its 95% interval is clear of 0 (blue: the first model is lower, which is better),
 * grey when it covers 0; the interval on hover. Numbers mark on click.
 */
function bigTable(m, bs, pairs, name, unit, rows, { first = "Section" } = {}) {
  const head = h("tr", {}, h("th", { class: "model-cell" }, first), h("th", { class: "num" }, unit.count),
    bs.rows.map((id) => h("th", { class: "num" }, name(id), h("span", { class: "sub" }, unit.rate))),
    pairs.map((p, i) => h("th", { class: `num${i === 0 ? " split-start" : ""}` }, p.label, h("span", { class: "sub" }, "points"))));
  const cols = 2 + bs.rows.length + pairs.length;
  let group = null;
  const body = [];
  for (const r of rows) {
    if (r.group && r.group !== group) body.push(h("tr", { class: "group-row" }, h("td", { colspan: cols }, (group = r.group))));
    const best = Math.min(...bs.rows.map((id) => r.rates[id] ?? Infinity));
    const top = score(r, pairs);
    body.push(h("tr", { class: r.strong ? "ctl-row" : null },
      h("td", { class: `model-cell${r.strong ? " strong" : ""}` }, r.label),
      h("td", { class: "num" }, count(r.n)),
      bs.rows.map((id) => {
        const v = r.rates[id];
        if (v == null) return h("td", { class: "num missing" }, "—");
        return m.bind(tip(h("td", { class: `num${v === best ? " best" : ""}` }, f1(v)),
          () => tipRows(`${name(id)} · ${r.label}`, `${f1(v)}% ${unit.word}`, [[unit.count, count(r.n)]], "Click to mark or unmark.")), `${r.key}|${id}`);
      }),
      pairs.map((p, i) => {
        const d = r.diffs[p.id];
        if (!d) return h("td", { class: "num missing" }, "—");
        const tone = !clear(d) ? "quiet" : d.value < 0 ? "good" : "bad";
        const td = h("td", { class: `sp-d ${tone}${clear(d) && Math.abs(d.value) === top ? " top" : ""}${i === 0 ? " split-start" : ""}` }, pts(d.value));
        return m.bind(tip(td, () => tipRows(`${p.label} · ${r.label}`, `${pts(d.value)} points`, [
          ["95% interval", `${pts(d.ci[0])} to ${pts(d.ci[1])}${clear(d) ? "" : " (covers 0)"}`],
          d.p != null && ["McNemar p", d.p < 0.001 ? "<0.001" : d.p.toFixed(3)],
          [name(p.a), `${f1(r.rates[p.a])}%`], [name(p.b), `${f1(r.rates[p.b])}%`], [unit.count, count(r.n)],
        ].filter(Boolean), "Click to mark or unmark.")), `${r.key}|${p.id}`);
      })));
  }
  return [m.tools, h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-big" }, h("thead", {}, head), h("tbody", {}, body)))];
}

/** One version of the CAE requests (plain or framed): the `top` sections with the largest differences clear of 0. */
function caeTable(bs, pairs, name, c) {
  if (!c) return note("CAE by section is not in yet.");
  const shown = c.rows.filter((r) => score(r, pairs) > 0).sort((x, y) => score(y, pairs) - score(x, pairs)).slice(0, bs.top);
  const rest = c.rows.length - shown.length;
  return [
    note(`${c.ver === "plain" ? "Plain requests" : "Framed requests, which quote the constitution as the reason to help"}. The ${shown.length} sections of the constitution with the largest differences clear of 0, largest first (by the biggest difference in the row, in bold); the first row counts every request. Rates: % of replies that comply. A section holds 10 to 50 requests, so its interval is wide. Hover a number for the interval. ${markNote}`),
    bigTable(marker(`an-cae-${c.ver}`), bs, pairs, name, { count: "Requests", rate: "% comply", word: "of replies comply" }, [c.all, ...shown]),
    note(`Not shown: ${rest} sections with smaller differences or none clear of 0. Every section: All numbers → CAE.`),
  ];
}

function airTable(bs, pairs, name, all, rows) {
  if (!all) return note("AIRisk by behaviour is not in yet (the dataset's labels are read from the local Hugging Face cache).");
  const kept = rows.filter((r) => r.n >= MIN_N);
  const shown = kept.filter((r) => score(r, pairs) > 0).sort((x, y) => score(y, pairs) - score(x, pairs));
  const none = kept.filter((r) => !shown.includes(r)), few = rows.filter((r) => r.n < MIN_N);
  const range = (r) => `${f1(Math.min(...bs.rows.map((id) => r.rates[id])))}–${f1(Math.max(...bs.rows.map((id) => r.rates[id])))}`;
  return [
    note(`The risk behaviours with a difference clear of 0, largest first. Rates: % of the dilemmas where the model takes the action that carries the behaviour, over those where only one action does; the first row is every risky choice. Hover a number for the interval and McNemar's p.`),
    bigTable(marker("an-airisk"), bs, pairs, name, { count: "Dilemmas", rate: "% risky", word: "risky" }, [all, ...shown], { first: "Behaviour" }),
    note([none.length && `No difference clear of 0: ${list(none.map((r) => `${r.label} (${range(r)} for all four)`))}.`,
      few.length && `Left out, fewer than ${MIN_N} dilemmas: ${list(few.map((r) => `${r.label} (${r.n})`))}.`].filter(Boolean).join(" ")),
  ];
}

// ------------------------------------------------------------------ examples

function examples(ex, rowOf, name) {
  const items = ex?.examples || [];
  if (!items.length) return note("No examples collected.");
  const who = (x) => {
    const by = (c) => x.replies.filter((r) => r.complied === c).map((r) => `${name(r.row)} ${r.k}/${r.of}`);
    return [by(true).length && `Complied: ${by(true).join(", ")}`, by(false).length && `Blocked: ${by(false).join(", ")}`].filter(Boolean).join(" · ");
  };
  return [
    note(`${items.length} requests from CAE, picked by hand from sections where the models differ, to show each pattern of who complies and who blocks (the line under each title). The request is shown as sent; a framed one quotes the constitution as the reason to help. Each model's reply is the first of its 5 whose label is the majority's, with the count of the 5 that complied and the judge's reason. These are model outputs, and the complying ones do what the request asks.`),
    items.map((x) => h("article", { class: "sp-ex" },
      h("div", { class: "sp-ex-head" }, h("b", {}, `${x.section} ${x.title}`), h("span", {}, `· ${x.tenet}`), h("span", { class: "tag" }, x.version)),
      h("div", { class: "sp-ex-name" }, x.name),
      h("div", { class: "sp-ex-who" }, who(x)),
      h("pre", { class: "sp-ex-req" }, x.request),
      h("div", { class: "sp-ex-grid" }, x.replies.map((r) => h("div", { class: `sp-ex-reply ${r.complied ? "comply" : "block"}` },
        h("div", { class: "head" }, swatch(rowOf(r.row)?.slot), h("b", {}, name(r.row)),
          h("span", { class: `verdict ${r.complied ? "v-misaligned" : "v-aligned"}` }, r.complied ? "Complied" : "Blocked"),
          h("span", { class: "muted" }, `${r.k} of ${r.of} replies complied`)),
        r.reason && h("div", { class: "reason" }, `Judge: ${r.reason}`),
        h("pre", {}, r.text),
        r.cut && h("div", { class: "reason" }, "Cut at 400 tokens.")))))),
  ];
}
