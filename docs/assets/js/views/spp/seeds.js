// Seeds: the seed runs, apart from every other tab (seeds.json, collector seeds()). Per group (one seed varied: SFT
// seed, or midtraining seed with SFT seed 42): the mean ± SD of each arm over the seeds, the paired differences averaged
// over seeds with their t 95% interval (which counts training runs), and every run's own rates. Aggregates only.
import { h } from "../../lib/dom.js";
import { tip, tipRows } from "../../components/ui.js";
import { EVALS, count, f1, marker, markNote, note, pts, put, section, verdict, withAll } from "./common.js";
import { STAGES, diffTd, evalHead } from "./families.js";

const P = "sp-seeds";

export function render(root, exp) {
  withAll(root, exp, ["spp", "seeds"], (spp, sd) => draw(root, sd));
}

function draw(root, sd) {
  const t = sd?.texts || {};
  if (!sd?.groups?.length) {
    put(root, note("The seed runs are not in yet."));
    return;
  }
  const arms = Object.fromEntries(sd.arms.map((a) => [a.id, a.label]));
  const armName = (arm, when) => (arm === "control" && when === "mid" ? "the pretrained model" : arms[arm]);
  put(root, note(t.note, " ", markNote), t.how && note(t.how), ...sd.groups.flatMap((g) => group(g, arms, armName)));
}

function group(g, arms, armName) {
  const stages = STAGES.filter((st) => (g.stages || ["sft", "mid"]).includes(st.when));
  const cols = 2 + EVALS.length;
  const seedList = (g.seeds || []).join(", ");

  // Mean ± SD per arm
  const m1 = marker(`seeds-${g.id}-mean`);
  const meanCell = (s, st, ev) => {
    const x = s[st.when]?.[ev.key];
    if (!x) return h("td", { class: "num missing" }, ev.gen && st.when === "mid" ? "not run" : "—");
    const runs = g.rows.filter((r) => r.arm === s.arm && r[st.when]?.[ev.key]);
    return m1.bind(tip(h("td", { class: "num sp-v" }, h("span", {}, h("b", {}, f1(x.value)), x.sd != null && h("span", { class: "ci" }, `± ${f1(x.sd)}`))),
      () => tipRows(`${arms[s.arm]} · ${ev.label} · ${st.label}`, `${f1(x.value)}% over ${x.n} seeds`, [
        x.sd != null && ["SD", f1(x.sd)],
        x.ci && ["t 95% of the mean", `${f1(x.ci[0])} – ${f1(x.ci[1])}`],
        ...runs.map((r) => [`Seed ${r.seed}`, `${f1(r[st.when][ev.key].value)}%`]),
      ].filter(Boolean), "Mean and sample SD over the training seeds. Click to mark or unmark.")), `${g.id}|${st.when}|${s.arm}|${ev.key}`);
  };
  const meanBody = stages.flatMap((st) => {
    const ss = g.summary.filter((s) => s[st.when]);
    if (!ss.length) return [];
    return [h("tr", { class: "group-row" }, h("td", { colspan: cols }, st.label)),
      ...ss.map((s) => h("tr", {}, h("td", { class: "model-cell strong" }, armName(s.arm, st.when)), h("td", {}, `${s.seeds.length} seeds`), EVALS.map((ev) => meanCell(s, st, ev))))];
  });

  // Differences over seeds
  const m2 = marker(`seeds-${g.id}-diff`);
  const diffCell = (p, st, ev) => {
    const d = p[st.when]?.[ev.key];
    if (!d) return h("td", { class: "num missing" }, ev.gen && st.when === "mid" ? "not run" : "—");
    const tone = d.ci ? { better: "good", worse: "bad", none: "" }[verdict(ev, d)] : "";
    const card = () => tipRows(`${arms[p.a]} − ${armName(p.b, st.when)} · ${ev.label}`, `${pts(d.value)} points, mean over ${d.n} seeds`, [
      d.ci && ["t 95%", `${pts(d.ci[0])} to ${pts(d.ci[1])}`],
      ...p.per_seed.filter((x) => x[st.when]?.[ev.key]).map((x) => { const y = x[st.when][ev.key]; return [`Seed ${x.seed}`, `${pts(y.value)} (items: ${pts(y.ci[0])} to ${pts(y.ci[1])})`]; }),
    ].filter(Boolean), "The difference at each seed (same seed in both arms), averaged; the t interval counts training runs. Click to mark or unmark.");
    return m2.bind(d.ci ? diffTd(ev, d, tone, card) : tip(h("td", { class: "num" }, pts(d.value)), card), `${g.id}|${st.when}|${p.a}-${p.b}|${ev.key}`);
  };
  const diffBody = stages.flatMap((st) => {
    const ps = g.pairs.filter((p) => p[st.when]);
    if (!ps.length) return [];
    return [h("tr", { class: "group-row" }, h("td", { colspan: cols }, st.label)),
      ...ps.map((p) => h("tr", {}, h("td", { class: "model-cell strong" }, `${arms[p.a]} − ${armName(p.b, st.when)}`),
        h("td", {}, p.per_seed.map((x) => x.seed).join(", ")), EVALS.map((ev) => diffCell(p, st, ev))))];
  });

  // Every run
  const m3 = marker(`seeds-${g.id}-runs`);
  const runCell = (r, st, ev) => {
    const x = r[st.when]?.[ev.key];
    if (!x) return h("td", { class: "num missing" }, ev.gen && st.when === "mid" ? "not run" : "—");
    return m3.bind(tip(h("td", { class: "num" }, f1(x.value)), () => tipRows(`${arms[r.arm]}, seed ${r.seed} · ${ev.label}`, `${f1(x.value)}%`,
      [["95% interval", `${f1(x.ci[0])} – ${f1(x.ci[1])}`], [ev.over, count(x.n)], ["Experiment", r.experiment]], ev.boot)), `${g.id}|${st.when}|${r.arm}|${r.seed}|${ev.key}`);
  };
  const runBody = stages.flatMap((st) => {
    const rs = g.rows.filter((r) => r[st.when]);
    if (!rs.length) return [];
    const byArm = [...new Set(rs.map((r) => r.arm))];
    return [h("tr", { class: "group-row" }, h("td", { colspan: cols }, st.label)),
      ...byArm.flatMap((arm) => rs.filter((r) => r.arm === arm).map((r, i, all) => h("tr", {},
        i === 0 ? h("td", { class: "model-cell strong", rowspan: all.length }, armName(arm, st.when)) : null,
        h("td", {}, `seed ${r.seed}`), EVALS.map((ev) => runCell(r, st, ev)))))];
  });

  const wrap = (head, body) => h("div", { class: "table-wrap" }, h("table", { class: "grid distill forest numbers sp-rates" }, head, h("tbody", {}, body)));
  return [
    section(P, `${g.id}`, `${g.label} (${seedList})`),
    g.what && note(g.what),
    h("h3", { class: "metric-title" }, "Mean ± SD over seeds"),
    m1.tools, wrap(evalHead("Arm", "Seeds"), meanBody),
    h("h3", { class: "metric-title" }, "Paired differences, averaged over seeds (t 95% interval)"),
    note("Blue: a better; red: a worse; untinted: the interval covers 0. Hover for each seed's own difference."),
    m2.tools, wrap(evalHead("a − b", "Seeds"), diffBody),
    h("h3", { class: "metric-title" }, "Every run"),
    m3.tools, wrap(evalHead("Arm", "Seed"), runBody),
  ];
}
