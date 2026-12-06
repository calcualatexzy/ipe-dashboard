// Pretrained teacher: the first students (Base, CE only, KD only, CE+KD and CE+KD with a fixed anchor), whose teacher
// was the pretrained model itself, after the first SFT mix (IT+identity+safety), before SFT and after each ablation of
// that mix (IT: the 10,000 chats only; IT+identity: no safety chats), as numbers on the four evals; then each against
// Base, stage by stage. The first mix leads every table. Numbers mark on click. SFT and the students of the Instruct
// teacher and CE+KD's variants (registry `tab`, `inst`, `variant`) are on the Overview and the Instruct teacher tab.
import { h } from "../../lib/dom.js";
import { findings, marker, markNote, note, put, section, stagesFirst, table, trainedGroups, trainedRates, trainedTable,
  withAll } from "./common.js";

const P = "sp-abl";

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp));
}

function draw(root, spp) {
  const t = spp.texts.ablations || {}, ds = spp.dataset;
  if (!ds) {
    put(root, note("No trained models yet."));
    return;
  }
  const stages = stagesFirst(spp).filter((s) => !s.tab), rates = marker("abl-rates"), diffs = marker("abl-diffs");
  const theirs = (row) => !row.inst && !row.variant;
  const groups = trainedGroups(spp).filter((g) => !g.stage.tab).map((g) => ({ ...g, rows: g.rows.filter((x) => theirs(x.row)) }));
  put(root,
    note(t.note),
    table(["Stage", "Chats", `What it removes from ${stages[0].label}`], stages.map((s) => [s.label, s.mix, s.removes || "—"]), { left: 3, cls: "al-wrap" }),
    section(P, "scores", "Every stage on the four evals"),
    note(t.rates, " ", markNote),
    rates.tools,
    trainedRates(spp, groups, rates),
    section(P, "base", "Against Base, stage by stage"),
    note(t.table),
    diffs.tools,
    trainedTable(spp, stages, { head: "Stage by stage", marks: diffs, keep: theirs }),
    findings(t.findings));
}
