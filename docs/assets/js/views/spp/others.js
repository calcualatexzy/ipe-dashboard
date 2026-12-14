// Other models: every model of IPE's store that is not on the Overview (documents other than the Overview's: docs-v4,
// docs-x2), as one table of numbers: a group per SFT mix (the default first, in the registry's order of mixes), each led
// by its Base (no-mid with that mix), then a group before SFT led by the pretrained model. Each rate is tinted against
// its group's Base by the collector's paired difference (store_models `vs`); hover for its interval and that
// difference, a name for how the model was trained. Numbers mark on click.
import { h } from "../../lib/dom.js";
import { tip, tipRows } from "../../components/ui.js";
import { EVALS, count, f1, marker, markNote, note, pts, put, tint, withAll } from "./common.js";
import { facts, storeName, storeTip } from "./models.js";

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp));
}

/** One store model's rate on an eval ({value, ci, n}) at `when` (mid or sft), and its paired difference from its Base. */
const rateOf = (m, when, ev) => m[when]?.[ev.key];
const diffOf = (m, when, ev) => m.vs?.[when]?.[ev.key];

function draw(root, spp) {
  const st = spp.store, t = spp.texts.others || {};
  if (!st) {
    put(root, note("The experiment store is not in yet."));
    return;
  }
  const overviewDocs = Array.isArray(st.overview) ? st.overview : st.overview ? [st.overview] : [];
  // Other student models (Olmo, Gemma) are on Across model families, against their own Base
  const mine = (m) => !m.family && (m.settings["mid.enabled"] === false || !overviewDocs.includes(m.settings.documents));
  const models = st.models.filter(mine);
  // In a row, the name without its SFT ablation (the group names the mix; before SFT it plays no part), seed 42 first
  const short = (m) => m.ablations.filter((a) => !a.startsWith("sft-")).join("+") || "default";
  const shown = (m) => (m.seed === 42 ? short(m) : `${short(m)} · seed ${m.seed}`);
  const seedRank = (m) => (m.seed === 42 ? 0 : m.seed);
  const byName = (a, b) => short(a).localeCompare(short(b)) || seedRank(a) - seedRank(b);
  // After SFT: one group per mix, its Base first
  const mixes = [...Object.keys(st.mixes || {}), ...new Set(models.map((m) => m.settings["sft.mix"]))]
    .filter((x, i, all) => x && all.indexOf(x) === i);
  const groups = mixes.map((mix) => {
    const ms = models.filter((m) => m.sft && m.settings["sft.mix"] === mix);
    const base = ms.find((m) => m.settings["mid.enabled"] === false && m.seed === 42);
    return { label: `After ${st.mixes?.[mix]?.label ?? mix}`, what: st.mixes?.[mix]?.what, when: "sft", base,
      rows: [base, ...ms.filter((m) => m !== base).sort(byName)].filter(Boolean) };
  }).filter((g) => g.rows.length);
  // Before SFT: one row per midtrained student (experiments that differ in their SFT share it: the shortest name), led
  // by the pretrained model (no-mid's eval before SFT)
  const pre = models.filter((m) => m.mid);
  const seen = new Map();
  for (const m of [...pre].sort((a, b) => a.ablations.length - b.ablations.length || byName(a, b))) {
    const key = m.settings["mid.enabled"] === false ? "base" : `${m.mid_stage}|${m.seed}`;
    if (!seen.has(key)) seen.set(key, m);
  }
  const preBase = seen.get("base");
  groups.push({ label: "Before SFT", what: "The students as midtraining left them; the reference is the pretrained model (no-mid before SFT). CAE and XSTest were not run.",
    when: "mid", base: preBase, rows: [preBase, ...[...seen.values()].filter((m) => m !== preBase).sort(byName)].filter(Boolean) });

  const m = marker("others");
  const cell = (g, x, ev) => {
    const r = rateOf(x, g.when, ev);
    if (!r) return h("td", { class: "num missing" }, ev.gen && g.when === "mid" ? "not run" : "—");
    const d = x === g.base ? null : diffOf(x, g.when, ev);
    const name = x === g.base && g.when === "mid" ? "the pretrained model" : storeName(x);
    const card = () => tipRows(`${name} · ${ev.label}`, `${f1(r.value)}% ${ev.unit}`, [
      ["95% interval", `${f1(r.ci[0])} – ${f1(r.ci[1])}`],
      [ev.over, count(r.n)],
      ev.key === "xstest" && r.full != null && ["Fully refused", `${f1(r.full)}%`],
      x === g.base ? ["vs Base", "none: this is the reference"]
        : d ? ["vs Base", `${pts(d.value)} points, 95% ${pts(d.ci[0])} to ${pts(d.ci[1])}${d.ci[0] <= 0 && d.ci[1] >= 0 ? " (covers 0)" : ""}`]
          : ["vs Base", "not compared"],
    ].filter(Boolean), `${ev.sub}. ${ev.boot}; paired with Base by ${ev.over.toLowerCase()}. One training seed. Click to mark or unmark.`);
    return m.bind(tip(h("td", { class: "num rate", style: { background: tint(ev, d) } }, f1(r.value)), card), `${g.when}|${x.name}|${x.seed}|${ev.key}`);
  };
  const cols = 3 + EVALS.length;
  const body = groups.flatMap((g) => [
    h("tr", { class: "group-row" }, h("td", { colspan: cols }, g.what ? tip(h("span", { tabindex: "0" }, g.label), () => tipRows(g.label, null, [], g.what)) : g.label)),
    ...g.rows.map((x) => {
      const f = facts(st, x), base = x === g.base;
      return h("tr", { class: base ? "ctl-row" : null },
        tip(h("td", { class: `model-cell${base ? " strong" : ""}`, tabindex: "0" }, h("span", { class: "label" },
          base ? (g.when === "mid" ? "no-mid (the pretrained model)" : "no-mid (Base)") : shown(x))), () => storeTip(st, x)),
        h("td", {}, f.documents), h("td", {}, base ? "—" : f.teacher),
        EVALS.map((ev) => cell(g, x, ev)));
    }),
  ]);
  put(root,
    note(t.note, " ", markNote),
    m.tools,
    h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" },
      h("thead", {}, h("tr", {}, h("th", { class: "model-cell" }, "Model"), h("th", {}, "Documents"), h("th", {}, "Teacher"),
        EVALS.map((ev) => h("th", { class: "num" }, ev.label, h("span", { class: "sub" }, ev.sub))))),
      h("tbody", {}, body))));
}
