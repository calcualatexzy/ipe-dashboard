// Instruct teacher: the Overview's students, whose p+ and p− come from Qwen2.5-32B-Instruct (registry rows with
// `inst`, KD then CE included) and CE+KD's one-change variants (rows with `variant`), with Base and CE only, after SFT
// (the stage with `tab: teacher`) and before it. What
// changed from the Pretrained teacher tab's students, the rates on the four evals, each against Base and the students
// against each other (the registry's pairs of these rows), and the findings. The models after SFT lead every table.
// Numbers mark on click.
import { findings, marker, markNote, note, put, section, table, trainedGroups, trainedRates, trainedTable, withAll } from "./common.js";

const P = "sp-tch";

export function render(root, exp) {
  withAll(root, exp, ["spp"], (spp) => draw(root, spp));
}

function draw(root, spp) {
  const t = spp.texts.teacher || {}, ds = spp.dataset;
  const after = ds && ds.stages.find((s) => s.tab === "teacher");
  if (!after) {
    put(root, note("No models with the Instruct teacher yet."));
    return;
  }
  const pre = ds.stages.find((s) => s.id === "pre");
  // These rows: Base, CE only (the same student as on the other tabs), the Instruct teacher's students and CE+KD's variants
  const mine = (row) => row?.inst || row?.variant;
  const keep = (row) => row.id === "control" || row.id === "ce" || mine(row);
  const all = trainedGroups(spp);
  const groups = [after, pre].map((s) => all.find((g) => g.stage === s)).filter(Boolean)
    .map((g) => ({ ...g, rows: g.rows.filter((x) => keep(x.row)) }));
  const pairs = ds.pairs.filter(([a]) => mine(ds.rows.find((r) => r.id === a)));
  const rates = marker("tch-rates"), diffs = marker("tch-diffs");
  put(root,
    note(t.note),
    table(["", "Pretrained teacher tab", "The Overview and this tab"], t.changes || [], { left: 3, cls: "al-wrap" }),
    section(P, "scores", "Every model on the four evals"),
    note(t.rates, " ", markNote),
    rates.tools,
    trainedRates(spp, groups, rates),
    section(P, "base", "Against Base and against CE only"),
    note(t.table),
    diffs.tools,
    trainedTable(spp, [after, pre], { head: "Stage by stage", marks: diffs, keep: (row) => keep(row), pairs }),
    findings(t.findings));
}
