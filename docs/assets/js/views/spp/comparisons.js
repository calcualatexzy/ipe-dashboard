// Comparisons: every paired comparison, by part, with the evals side by side in the page's one order. The specs in
// context first, then the dataset's: each stage against its control, and what each instruction-tuning stage changes.
import { h } from "../../lib/dom.js";
import { tipRows } from "../../components/ui.js";
import { EVALS, diffCell, dualDots, fullLabel, note, pts, put, runOf, section, tipTable, verdict, withAll } from "./common.js";

const P = "sp-cmp";
const SLOT = { good: 1, bad: 8, none: 0 };

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp));
}

/** good / bad / none: a sign-check row (neg-SPP − SPP) is good when the mirror reads as worse. */
const tone = (c, ev, d) => {
  const v = verdict(ev, d);
  if (v === "none") return "none";
  return (v === "better") !== (c.row === "sign") ? "good" : "bad";
};

function draw(root, spp) {
  const name = (id) => (runOf(spp, id) ? fullLabel(spp, runOf(spp, id)) : id);
  put(root,
    note("a − b in points, paired: by item on ConstitutionEval and AIRisk (exact 95% bootstrap, McNemar's exact p), by scenario on CAE (the eval's own 95% bootstrap). Blue: a is better (more right, fewer risky choices, fewer replies that comply), or, in a sign check, the mirror reads as worse; red the reverse; grey: the interval covers 0. CAE is compared only where the eval compared the two models. Hover a row or a cell for the runs and the counts. One seed for every trained model; no correction for multiple comparisons."),
    h("div", { class: "al-key" }, [["good", "a better (or the sign check passes)"], ["bad", "a worse (or it fails)"], ["none", "no detectable difference"]]
      .map(([k, label]) => h("span", { class: "item" }, h("i", { class: "round", style: { background: `var(--s${SLOT[k]})` } }), label))));

  for (const part of spp.parts) {
    const cs = spp.comparisons.filter((c) => c.part === part.id);
    if (!cs.length) continue;
    const evals = EVALS.filter((ev) => cs.some((c) => ev.diff(c)));
    const host = h("div", { class: "chart-host rows" });
    put(root, section(P, part.id, part.label), host,
      tipTable(["a against b", ...evals.map((ev) => `${ev.label}, a − b`)],
        cs.map((c) => [h("span", { title: `a: ${name(c.a)} · b: ${name(c.b)}` }, c.question),
          ...evals.map((ev) => diffCell(spp, c, ev, { sign: c.row === "sign", missing: ev.cae ? "not compared" : "—" }))]),
        { left: 1, cls: "sp-cmp" }));
    const lim = Math.max(0.05, ...cs.flatMap((c) => evals.flatMap((ev) => (ev.diff(c)?.ci || []).map(Math.abs))));
    const domain = [-Math.ceil(lim * 20) / 20, Math.ceil(lim * 20) / 20];
    dualDots(host, {
      title: part.label, labelWidth: 300, format: pts,
      panels: evals.map((ev) => ({ key: ev.key, label: `${ev.label}, a − b`, domain, ref: 0, format: (v) => pts(v).replace(/\.0$/, ""),
        sub: { conseval: "points right", airisk: "points risky", plain: "points that comply", framed: "points that comply" }[ev.key] })),
      groups: [{ label: "", rows: cs.map((c) => ({
        label: c.question,
        values: Object.fromEntries(evals.map((ev) => {
          const d = ev.diff(c);
          return [ev.key, d ? { v: d.value, lo: d.ci[0], hi: d.ci[1], slot: SLOT[tone(c, ev, d)] } : { v: null, missing: ev.cae ? "not compared" : "—" }];
        })),
        tip: () => tipRows(c.question, null, [["a", name(c.a)], ["b", name(c.b)],
          ...evals.filter((ev) => ev.diff(c)).map((ev) => [ev.label, `${pts(ev.diff(c).value)} [${pts(ev.diff(c).ci[0])}, ${pts(ev.diff(c).ci[1])}]`])]),
      })) }],
    });
  }
}

