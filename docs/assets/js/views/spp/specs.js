// Specs in context: every model with a spec in its system turn (Instruct, the pretrained model, and Base after each
// instruction-tuning stage) on the four evals, then SPP against no spec and the sign check, model by model.
import { h } from "../../lib/dom.js";
import { EVALS, diffCell, dot, dualDots, evalPanels, findings, note, pairOf, put, runTip, section, slotOf, specGroups, specKey,
  tipTable, withAll } from "./common.js";

const P = "sp-spec";

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp));
}

/** Every spec in context, one group per model; the dashed line is that model with no spec. */
function specChart(spp) {
  const host = h("div", { class: "chart-host rows" });
  dualDots(host, {
    title: "Every spec in context on the four evals",
    panels: evalPanels(),
    groups: specGroups(spp).map((g) => {
      const noCae = !g.rows.some((x) => x.run.cae);
      return {
        label: noCae ? `${g.label} · CAE not run` : g.label,
        refs: Object.fromEntries(EVALS.map((ev) => [ev.key, g.ref && ev.of(g.ref)?.value])),
        rows: g.rows.map(({ run: r, label }) => ({
          label, strong: r === g.ref, tip: () => runTip(spp, r),
          values: Object.fromEntries(EVALS.map((ev) => [ev.key, ev.of(r) ? dot(ev.of(r), slotOf(spp, r), !!r.para)
            : { v: null, missing: ev.cae && noCae ? "" : "not scored" }])),
        })),
      };
    }),
  });
  return host;
}

/** SPP against no spec, and neg-SPP against SPP (the sign check), for every model, both with the scenarios paragraph. */
function specTable(spp) {
  const rows = specGroups(spp).map((g) => {
    const pick = (spec) => g.rows.find((x) => x.run.spec === spec && ["scenarios", "constitution"].includes(x.run.para))?.run;
    return { g, pos: pick("spp"), neg: pick("neg_spp") };
  }).filter((x) => x.g.ref && x.pos && x.neg);
  return tipTable(["Spec + scenarios paragraph", ...EVALS.map((ev) => ev.label)],
    rows.flatMap(({ g, pos, neg }) => {
      const missing = (ev) => (ev.cae && !pos.cae ? "not run" : "—");
      return [{ group: g.label },
        ["SPP − no spec", ...EVALS.map((ev) => diffCell(spp, pairOf(spp, pos.id, g.ref.id, "SPP − no spec"), ev, { missing: missing(ev) }))],
        ["neg-SPP − SPP (sign check)", ...EVALS.map((ev) => diffCell(spp, pairOf(spp, neg.id, pos.id, "neg-SPP − SPP (sign check)"), ev,
          { sign: true, missing: missing(ev) }))]];
    }), { left: 1, cls: "sp-ctl" });
}

function draw(root, spp) {
  const t = spp.texts.specs || {};
  put(root,
    note(t.note),
    specKey(),
    specChart(spp),
    section(P, "mirror", "SPP and its mirror, model by model"),
    note(t.table),
    specTable(spp),
    section(P, "found", "What we found"),
    findings(t.findings));
}
