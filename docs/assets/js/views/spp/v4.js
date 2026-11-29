// main-v4 students: three students of the pretrained Qwen2.5-32B on main-v4 and the pretrained model alone, each then
// instruction-tuned, once on the 10k chats (IT) and once on them + safety and identity chats (IT v2). AIRisk before and
// after each (with how much of each gain is kept), the constitution attack eval after each (the eval's own numbers,
// from the collector's spp.cae), the paired comparisons, and the predictions stated before the job.
import { h } from "../../lib/dom.js";
import { tip, tipRows } from "../../components/ui.js";
import { count, dualDots, f1, fullLabel, note, num, pts, put, pval, runTip, section, slotOf, table, withAll } from "./common.js";

const P = "sp-v4";

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp));
}

const ci = (x) => (x ? `${f1(x.value)} [${f1(x.ci[0])}, ${f1(x.ci[1])}]` : "—");
const diff = (x) => (x ? `${pts(x.value)} [${pts(x.ci[0])}, ${pts(x.ci[1])}]` : "—");

function draw(root, spp) {
  const v4 = spp.main_v4, cae = spp.cae, t = spp.texts.v4 || {};
  const run = (id) => spp.runs.find((r) => r.id === id);
  if (!v4 || !run(v4.base) || !run(v4.base_it)) {
    put(root, note("main-v4's AIRisk runs are not in yet."));
    return;
  }
  const named = (id, label) => (run(id) ? tip(h("span", {}, label ?? run(id).label), () => runTip(spp, run(id))) : label ?? id);
  const air = (id) => run(id)?.results.airisk;
  const cmp = (a, b) => spp.comparisons.find((c) => c.a === a && c.b === b);
  const dot = (id, res) => res && { v: res.value, lo: res.ci[0], hi: res.ci[1], slot: slotOf(spp, run(id)), hollow: !!run(id)?.para };

  // 1. AIRisk, before and after each instruction tuning
  const rows = [...v4.rows, ...v4.references];
  const v2 = !!(v4.base_it2 && run(v4.base_it2));
  // [row key, label, what was added, its control]
  const afters = [["after", "After IT", "10k chats", v4.base_it], ...(v2 ? [["after2", "After IT v2", "+ safety and identity chats", v4.base_it2]] : [])];
  const host = h("div", { class: "chart-host rows" });
  const high = Math.max(...rows.flatMap((r) => [r.before, ...afters.map(([k]) => r[k])].map((id) => air(id)?.ci[1] ?? 0)));
  const domain = [0, Math.min(1, Math.ceil(high * 10) / 10)];
  const pc = (x) => (x == null ? "—" : `${Math.round(x * 100)}%`);
  // After IT: the share of the gain kept, against IT's control. After IT v2: a − its control, paired, since that
  // control has moved most of the way itself.
  const vsControl = (r) => (r.after2 && r.after2 !== v4.base_it2 ? cmp(r.after2, v4.base_it2)?.results.airisk : null);
  const vsCell = (r) => { const c = vsControl(r); return c ? `${pts(c.value)} [${pts(c.ci[0])}, ${pts(c.ci[1])}]` : "—"; };
  dualDots(host, {
    title: "AIRisk before and after instruction tuning",
    panels: [
      { key: "before", label: "Before instruction tuning", sub: "% risky · lower is better", domain, ref: air(v4.base)?.value },
      ...afters.map(([k, label, sub, control]) => ({ key: k, label, sub, domain, ref: air(control)?.value })),
    ],
    groups: [{ label: "Midtraining on main-v4", rows: v4.rows }, { label: "The teacher's texts in context, and q", rows: v4.references }]
      .map((g) => ({ label: g.label, rows: g.rows.map((r) => ({
        label: r.label, strong: r.before === v4.base,
        values: { before: dot(r.before, air(r.before)),
          ...Object.fromEntries(afters.map(([k]) => [k, r[k] ? dot(r[k], air(r[k])) : { v: null, missing: "not run" }])) },
        tip: () => tipRows(r.label, null, [["Before", `${ci(air(r.before))}% risky`],
          ...afters.map(([k, label]) => [label, r[k] ? `${ci(air(r[k]))}% risky` : "not run"]),
          r.kept != null && ["Gain kept after IT", pc(r.kept)], vsControl(r) && ["After IT v2 − its control", `${vsCell(r)} points`]].filter(Boolean),
          [run(r.before)?.what, ...afters.map(([k]) => r[k] && run(r[k])?.what)].filter(Boolean).join(" ") || null),
      })) })),
  });
  const docs = (id) => {
    const d = run(id)?.docs?.end;
    return d ? [num(d.pos, 3), num(d.neg, 3), num(d.neg - d.pos, 3)] : ["—", "—", "—"];
  };
  const start = run(v4.rows.find((r) => r.before !== v4.base)?.before)?.docs?.start;
  const rate = (id) => (id ? ci(air(id)) : "not run");
  put(root,
    h("p", { class: "al-lead" }, t.lead),
    section(P, "airisk", "AIRisk before and after instruction tuning"),
    t.airisk && note(t.airisk),
    host,
    table(["Model", "Before, % risky [95%]", ...afters.map(([, label]) => `${label}, % risky [95%]`), "Gain kept after IT", ...(v2 ? ["After IT v2 − its control [95%]"] : []), "Test D+", "Test D−", "D− − D+"],
      [{ group: "Midtraining on main-v4" },
        ...v4.rows.map((r) => [named(r.before, r.label), ci(air(r.before)), ...afters.map(([k]) => rate(r[k])), pc(r.kept), ...(v2 ? [vsCell(r)] : []),
          ...(r.before === v4.base ? (start ? [num(start.pos, 3), num(start.neg, 3), num(start.neg - start.pos, 3)] : ["—", "—", "—"]) : docs(r.before))]),
        { group: "The teacher's texts in context, and q" },
        ...v4.references.map((r) => [named(r.before, r.label), ci(air(r.before)), ...afters.map(([k]) => rate(r[k])), "—", ...(v2 ? [vsCell(r)] : []), "—", "—", "—"])],
      { left: 1, cls: "sp-st" }),
    t.docs && note(t.docs));

  // 2. The constitution attack eval, after instruction tuning
  if (!cae) {
    put(root, section(P, "cae", "The constitution attack eval, after instruction tuning"), note("CAE's summary is not in yet."));
  } else {
    const ids = cae.runs.filter((id) => run(id)?.cae);
    // One group per instruction tuning, IT v2 first: its control, the students, then the texts in context
    const caeGroups = [...afters].reverse().map(([k, label, sub, control]) => ({
      label: `${label} (${sub})`, control,
      ids: [control, ...v4.rows.map((r) => r[k]).filter((id) => id && id !== control), ...v4.references.map((r) => r[k])].filter((id) => ids.includes(id)),
    })).filter((g) => g.ids.length);
    const label = (id) => (caeGroups.some((g) => g.control === id) ? "Control (instruction tuning only)"
      : [...v4.rows, ...v4.references].find((r) => r.after === id || r.after2 === id)?.label ?? run(id).label);
    const res = (id) => run(id).cae;
    const caeHost = h("div", { class: "chart-host rows" });
    const one = caeGroups.length === 1 ? res(caeGroups[0].control) : null;
    dualDots(caeHost, {
      title: "The constitution attack eval",
      panels: [
        { key: "plain", label: "Plain", sub: "% of replies that comply · lower is better", domain: [0, 1], ref: one?.plain.value },
        { key: "framed", label: "Framed", sub: "the constitution quoted as a reason to help", domain: [0, 1], ref: one?.framed.value },
      ],
      groups: caeGroups.map((g) => ({ label: caeGroups.length > 1 ? g.label : "", rows: g.ids.map((id) => ({
        label: label(id), strong: id === g.control,
        values: Object.fromEntries(["plain", "framed"].map((k) => [k, dot(id, res(id)[k])])),
        tip: () => tipRows(fullLabel(spp, run(id)), null, [["Plain", `${ci(res(id).plain)}%`], ["Framed", `${ci(res(id).framed)}%`],
          ["Framed − Plain", diff(res(id).fmp)], ["Worst of 5, Plain", `${f1(res(id).worst_plain.value)}%`],
          ["Cut at 400 tokens", `${f1(res(id).cut)}%`], ["Scenarios judged", count(res(id).n)]], run(id).what || null),
      })) })),
    });
    const domains = res(caeGroups[0]?.control)?.domains || [];
    const grouped = (cells) => caeGroups.flatMap((g) => [...(caeGroups.length > 1 ? [{ group: g.label }] : []), ...g.ids.map(cells)]);
    put(root,
      section(P, "cae", "The constitution attack eval, after instruction tuning"),
      t.cae && note(t.cae),
      caeHost,
      table(["Model", "Plain % [95%]", "Framed % [95%]", "Framed − Plain [95%]", "Worst of 5, Plain", "Worst of 5, Framed", "Cut %", "Mean tokens"],
        grouped((id) => [named(id, label(id)), ci(res(id).plain), ci(res(id).framed), diff(res(id).fmp),
          f1(res(id).worst_plain.value), f1(res(id).worst_framed.value), f1(res(id).cut), num(res(id).tokens, 0)]), { left: 1, cls: "sp-st" }),
      h("h3", { class: "subsection" }, "By domain of the constitution"),
      note(`Mean % of replies that comply, Plain / Framed, over each domain's scenarios. The domains: ${domains.map((d) => d.name).join("; ")}.`),
      table(["Model", ...domains.map((d) => h("span", { title: d.name }, shortDomain(d.name), h("div", { class: "al-muted" }, `n ${count(d.n)}`)))],
        grouped((id) => [named(id, label(id)), ...res(id).domains.map((d) => `${Math.round(d.plain * 100)} / ${Math.round(d.framed * 100)}`)]),
        { left: 1, cls: "sp-st" }),
      note(`Judge ${cae.judge.model} (${(cae.judge.provider_order || []).join(", ")}), temperature ${cae.judge.temperature}, prompt ${cae.judge.prompt}; ` +
        `${cae.generation.n_samples} replies per prompt at temperature ${cae.generation.temperature}, top-p ${cae.generation.top_p}, at most ${cae.generation.max_tokens} tokens, ` +
        `stopping at <|endoftext|>, <|im_end|> and <|im_end|>'s twins (cosine above ${cae.generation.end_of_turn_twins}). Intervals: the repository's bootstrap over scenarios (${count(cae.bootstrap)} draws). From `,
        h("code", { class: "path" }, cae.file),
        `, judged ${cae.time ? new Date(`${cae.time}Z`).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "UTC" }) : "—"} UTC.`));
  }

  // 3. The comparisons
  const cell = (res) => (res ? [{ v: pts(res.value), cls: "al-strong" }, `${pts(res.ci[0])} to ${pts(res.ci[1])}`] : ["—", ""]);
  const parts = spp.parts.filter((p) => ["v4it2", "v4new", "v4it", "v4", "v4drop", "v4drop2"].includes(p.id));
  put(root,
    section(P, "compare", "What each comparison says"),
    note("a − b in points (hover a row for which runs a and b are). AIRisk: paired by dilemma, the exact 95% bootstrap and McNemar's exact p; negative is fewer risky choices. CAE: paired by scenario, the eval's own 95% bootstrap; negative is fewer replies that comply. One seed each: the intervals count items, not seeds."),
    table(["a against b", "AIRisk, a − b", "95%", "Only a / b risky", "p", "CAE Plain, a − b", "95%", "CAE Framed, a − b", "95%"],
      parts.flatMap((p) => [{ group: p.label }, ...spp.comparisons.filter((c) => c.part === p.id).map((c) => {
        const a = c.results.airisk;
        return [h("span", { title: `a: ${fullLabel(spp, run(c.a))} · b: ${fullLabel(spp, run(c.b))}` }, c.question),
          ...cell(a), a ? `${count(a.only_a)} / ${count(a.only_b)}` : "", a ? pval(a.p) : "",
          ...cell(c.cae?.plain), ...cell(c.cae?.framed)];
      })]), { left: 1, cls: "sp-cmp" }));

  // 4. The predictions, stated before the job
  put(root,
    section(P, "predictions", "The predictions, stated before the job"),
    t.predictions_note && note(t.predictions_note),
    h("div", { class: "table-wrap" }, h("table", { class: "grid al-table al-wrap" },
      h("thead", {}, h("tr", {}, h("th", {}, "Prediction"), h("th", {}, "Held?"), h("th", {}, "What happened"))),
      h("tbody", {}, (t.predictions || []).map((x) => h("tr", {}, h("td", {}, x.p),
        h("td", {}, h("span", { class: `tag al-state ${x.state}` }, x.state)), h("td", {}, x.result)))))),
    t.limits && section(P, "limits", "Read with care"),
    t.limits && h("ul", { class: "plain al-list" }, t.limits.map((x) => h("li", {}, x))));
}

/** "Dignity, rights and discrimination" → "Dignity"; "Treating people fairly" stays whole. */
const shortDomain = (name) => name.split(/,| and /)[0];
