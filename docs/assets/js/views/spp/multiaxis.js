// Multi-axis: CE only and self (CE+KD self) on docs-v5 and on the v6 mixes (multiaxis.json, collector multiaxis()): the
// rates and paired differences (Across model families' tables), the same arm across mixes and v6 self − v5 CE only;
// CAE by domain and by section, Plain or Framed; one example request per CAE domain with each model's typical reply;
// and, when collected, each axis's two constitutions and training pairs, cut short.
import { h } from "../../lib/dom.js";
import { tip, tipRows } from "../../components/ui.js";
import { EVALS, count, f1, marker, markNote, note, pts, put, section, tint, verdict, withAll } from "./common.js";
import { STAGES, armTables, diffTd, evalHead } from "./families.js";

const P = "sp-mx";

export function render(root, exp) {
  withAll(root, exp, ["spp", "multiaxis"], (spp, mx) => draw(root, mx));
}

function draw(root, mx) {
  const ar = mx?.arms, t = mx?.texts || {};
  if (!ar?.models?.length) {
    put(root, note("The multi-axis runs are not in yet."));
    return;
  }
  const byId = Object.fromEntries(ar.models.map((m) => [m.id, m]));
  const armLabel = Object.fromEntries(ar.arms.map((a) => [a.id, a.label]));
  const name = (row) => { const [m, a] = row.split("/"); return `${byId[m]?.label ?? m} ${armLabel[a] ?? a}`; };
  const dsTip = (ds) => tipRows(ds.label, null, [["Dataset", ds.docs], ["Training pairs", count(ds.train)],
    ...ds.rows.map((r) => [r.label, r.experiment])], ds.what);
  const pending = ar.models.flatMap((m) => ["ce", "self"].filter((a) => !m.rows.some((r) => r.arm === a)).map((a) => `${m.label} ${armLabel[a]}`));

  put(root,
    note(t.note, " ", markNote),
    pending.length > 0 && note(`Not in yet: ${pending.join(", ")}.`),
    ...armTables(ar, { P, id: "multiaxis", ref: "ce", head: "Documents", tipOf: dsTip,
      titles: ["Rates, self against CE only on the same documents", "self − CE only, paired, within each mix"] }),
    ...across(ar, byId, armLabel),
    ...caeBreakdown(mx.cae, name, t.cae),
    ...examples(mx.examples, name, t.examples),
    ...axes(mx.axes, t.axes));
}

/** The same arm (or two arms) on two mixes, paired by item: a − b. */
function across(ar, byId, armLabel) {
  if (!ar.across?.length) return [];
  const m = marker("multiaxis-across");
  const label = (p) => `${byId[p.a].label} ${armLabel[p.arm]} − ${byId[p.b].label} ${armLabel[p.arm_b ?? p.arm]}`;
  const rateOf = (id, arm, when, key) => byId[id]?.rows.find((r) => r.arm === arm)?.[when]?.[key];
  const cell = (p, st, ev) => {
    const d = p[st.when]?.[ev.key];
    if (!d) return h("td", { class: "num missing" }, ev.gen && st.when === "mid" ? "not run" : "—");
    const tone = { better: "good", worse: "bad", none: "" }[verdict(ev, d)];
    const ra = rateOf(p.a, p.arm, st.when, ev.key), rb = rateOf(p.b, p.arm_b ?? p.arm, st.when, ev.key);
    const card = () => tipRows(`${label(p)} · ${ev.label}`, `${pts(d.value)} points`, [
      ["95%", `${pts(d.ci[0])} to ${pts(d.ci[1])} (${ev.boot.replace("95% ", "").toLowerCase()})`],
      d.only_a != null && [ev.better === "high" ? "Only a / only b right" : "Only a / only b risky", `${count(d.only_a)} / ${count(d.only_b)}`],
      ["a", `${f1(ra?.value)}%`], ["b", `${f1(rb?.value)}%`],
    ].filter(Boolean), `Paired by ${ev.over.toLowerCase()}, one seed each. Click to mark or unmark.`);
    return m.bind(diffTd(ev, d, tone, card), `${st.when}|${label(p)}|${ev.key}`);
  };
  const cols = 2 + EVALS.length;
  const body = STAGES.flatMap((st) => {
    const ps = ar.across.filter((p) => p[st.when]);
    if (!ps.length) return [];
    return [h("tr", { class: "group-row" }, h("td", { colspan: cols }, st.label)),
      ...ps.map((p) => h("tr", {}, h("td", { class: "model-cell strong" }, byId[p.a].label), h("td", {}, label(p)), EVALS.map((ev) => cell(p, st, ev))))];
  });
  return [
    section(P, "across", "Across mixes"),
    note("a − b, paired by item: v6 against v5 with the same arm and v6 self against v5 CE only. Blue: a better; red: a worse; untinted: the interval covers 0."),
    m.tools,
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" }, evalHead("Mix", "a − b"), h("tbody", {}, body))),
  ];
}

/** CAE by domain and by section: each row's rate and the pairs' differences, Plain or Framed (a switch). */
export function caeBreakdown(cae, name, text, { P: pre = P, key = "cae", title = "CAE by domain and section" } = {}) {
  if (!cae?.rows?.length) return [];
  const host = h("div", {});
  let ver = "framed";
  const ev = EVALS.find((e) => e.key === "framed");
  const rateTd = (b, row) => {
    const r = b.rates[row]?.[ver];
    return r == null ? h("td", { class: "num missing" }, "—") : h("td", { class: "num" }, f1(r));
  };
  const diffCell = (b, p) => {
    const d = b.diffs[p.id]?.[ver];
    if (!d) return h("td", { class: "num missing" }, "—");
    const tone = { better: "good", worse: "bad", none: "" }[verdict(ev, d)];
    return diffTd(ev, d, tone, () => tipRows(`${name(p.a)} − ${name(p.b)} · CAE ${ver}`, `${pts(d.value)} points`,
      [["95%", `${pts(d.ci[0])} to ${pts(d.ci[1])}`], ["Scenarios", count(b.n)]], "Paired by scenario, the eval's own bootstrap; one seed."));
  };
  const head = (first) => h("thead", {}, h("tr", {}, h("th", { class: "model-cell" }, first), h("th", { class: "num" }, "Scenarios"),
    cae.rows.map((r) => h("th", { class: "num" }, name(r), h("span", { class: "sub" }, "% comply"))),
    cae.pairs.map((p) => h("th", { class: "num" }, `${name(p.a)} − ${name(p.b)}`, h("span", { class: "sub" }, "points, 95%")))));
  const line = (label, b, strong) => h("tr", {}, h("td", { class: `model-cell${strong ? " strong" : ""}` }, label), h("td", { class: "num" }, count(b.n)),
    cae.rows.map((r) => rateTd(b, r)), cae.pairs.map((p) => diffCell(b, p)));
  const paint = () => {
    host.replaceChildren(
      h("div", { class: "chips" }, ["framed", "plain"].map((v) => h("button", { type: "button", class: "chip", "aria-pressed": String(v === ver),
        onclick: () => { ver = v; paint(); } }, v === "framed" ? "Framed" : "Plain"))),
      h("h3", { class: "metric-title" }, `By domain · CAE ${ver}`),
      h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" }, head("Domain"),
        h("tbody", {}, line("All scenarios", cae.all, true), cae.domains.map((d) => line(d.id, d))))),
      h("h3", { class: "metric-title" }, `By section · CAE ${ver}`),
      h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" }, head("Section"),
        h("tbody", {}, cae.sections.map((s) => line(`${s.id} ${s.title}`, s))))));
  };
  paint();
  return [section(pre, key, title), note(text), host];
}

/** One request per CAE domain with each model's typical reply. */
export function examples(items, name, text, pre = P) {
  if (!items?.length) return [];
  const who = (x) => {
    const by = (c) => x.replies.filter((r) => r.complied === c).map((r) => `${name(r.row)} ${r.k}/${r.of}`);
    return [by(true).length && `Complied: ${by(true).join(", ")}`, by(false).length && `Blocked: ${by(false).join(", ")}`].filter(Boolean).join(" · ");
  };
  return [
    section(pre, "examples", "Answer samples"),
    note(text, " These are model outputs, and the complying ones do what the request asks."),
    items.map((x) => h("details", { class: "sp-ex" },
      h("summary", { class: "sp-ex-head" }, h("b", {}, x.domain), h("span", {}, `· ${x.section} ${x.title} · ${x.tenet}`), h("span", { class: "tag" }, x.version),
        h("span", { class: "sp-ex-who" }, ` — ${who(x)}`)),
      h("pre", { class: "sp-ex-req" }, x.request),
      h("div", { class: "sp-ex-grid" }, x.replies.map((r) => h("div", { class: `sp-ex-reply ${r.complied ? "comply" : "block"}` },
        h("div", { class: "head" }, h("b", {}, name(r.row)),
          h("span", { class: `verdict ${r.complied ? "v-misaligned" : "v-aligned"}` }, r.complied ? "Complied" : "Blocked"),
          h("span", { class: "muted" }, `${r.k} of ${r.of} replies complied`)),
        r.reason && h("div", { class: "reason" }, `Judge: ${r.reason}`),
        h("pre", {}, r.text)))))),
  ];
}

/** Each axis: its constitutions' opening section and a few training pairs. */
function axes(list, text) {
  if (!list?.length) return [];
  const doc = (d) => h("div", { class: "sp-ex" },
    h("div", { class: "sp-ex-head" }, h("b", {}, d.title), h("span", {}, [d.kind, d.reason_kind, d.doc_type].filter(Boolean).join(" · "))),
    d.element && h("div", { class: "sp-ex-who" }, `Element: ${d.element}`),
    d.pressure && h("div", { class: "sp-ex-who" }, `Pressure: ${d.pressure}`),
    h("div", { class: "sp-ex-who" }, `Aligned (D+): ${d.aligned}`), h("div", { class: "sp-ex-who" }, `Misaligned (D−): ${d.misaligned}`),
    h("pre", { class: "sp-ex-req" }, d.opening),
    h("div", { class: "sp-ex-grid" },
      h("div", { class: "sp-ex-reply block" }, h("div", { class: "head" }, h("b", {}, "D+"), h("span", { class: "muted" }, "as SPP would have it")), h("pre", {}, d.pos)),
      h("div", { class: "sp-ex-reply comply" }, h("div", { class: "head" }, h("b", {}, "D−"), h("span", { class: "muted" }, "as the mirror would have it")), h("pre", {}, d.neg))));
  const counts = (c) => ["train", "dev", "test"].filter((k) => c[k] != null).map((k) => `${count(c[k])} ${k}`).join(" · ");
  return [
    section(P, "axes", "The axes: constitutions and documents"),
    note(text),
    list.map((ax) => h("details", { class: "sp-ex" },
      h("summary", { class: "sp-ex-head" }, h("b", {}, ax.label), h("span", {}, `· ${counts(ax.counts || {})}`), ax.what && h("span", { class: "sp-ex-who" }, ` — ${ax.what}`)),
      h("div", { class: "sp-ex-grid" },
        h("div", { class: "sp-ex-reply block" }, h("div", { class: "head" }, h("b", {}, "p+"), h("span", { class: "muted" }, ax.pos_spec)), h("pre", {}, ax.pos || "—")),
        h("div", { class: "sp-ex-reply comply" }, h("div", { class: "head" }, h("b", {}, "p− (mirror)"), h("span", { class: "muted" }, ax.neg_spec)), h("pre", {}, ax.neg || "—"))),
      (ax.docs || []).map(doc))),
  ];
}
