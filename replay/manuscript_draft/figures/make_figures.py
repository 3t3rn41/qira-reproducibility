"""Build the four manuscript figures from the archived QIRA results."""

from collections import Counter
import json
from pathlib import Path
import tarfile

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullFormatter, PercentFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WIDTH_MM = 168

V61 = "v6.1执行_20261120/结果归档"
V62 = "v6.2执行_20261121"
V63 = "v6.3执行_20261121"
V64 = "v6.4执行_20261121/结果归档"
V65 = "v6.5执行_20261121"
V67 = "v6.7执行_20261121"
V7 = "v7执行_20261121"
REPORT = "QIRA_v1-v7实验结果与已有贡献报告.md"

SOURCES = {
    "vqa_v2": "VQA v2",
    "vizwiz": "VizWiz",
    "textvqa": "TextVQA",
    "ai2d": "AI2D",
    "chartqa": "ChartQA",
}
MODELS = {
    "qwen8": "Qwen3-VL-8B",
    "phi": "Phi-4-multimodal",
    "gemma4b": "Gemma-3-4B-IT",
}
INK = "#172534"
MUTED = "#485567"
GRID = "#E4E9EE"
RULE = "#667786"
BLUE = "#006699"
ORANGE = "#AD4400"
PURPLE = "#654681"
LIGHT = "#EDF2F7"

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": RULE,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": .65,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
}


def read(path):
    return json.loads((PROJECT / path).read_text(encoding="utf-8"))


def read_member(archive, name):
    with archive.extractfile(name) as stream:
        return json.load(stream)


def example_data():
    prompt_path = f"{V62}/V62_ENGINEERING_EVIDENCE_20261121.tar.gz"
    result_path = f"{V63}/V63_EVIDENCE_20261121.tar.gz"
    roster = "rosters/textvqa_common_formal_reserve.json"
    ledger = "custody/H2_RELEASED_VOTE_LEDGER.json"
    with tarfile.open(PROJECT / prompt_path) as prompts, tarfile.open(PROJECT / result_path) as results:
        questions = {row["sample_id"]: row for row in read_member(prompts, roster)["rows"]}
        votes = {row["sample_id"]: row for row in read_member(results, ledger)["rows"]}
        examples = []
        for suffix in (444, 585):
            name = f"textvqa_common_formal_reserve_{suffix:05}"
            question, vote = questions[name], votes[name]
            example = {"sample_id": name, "question": question["question"], "options": question["options"],
                       "reference": vote["gold"], "held_out_answers": vote["five_vote_semantics"], "scores": {},
                       "top_two": {}, "covered": {}}
            start = (suffix // 32) * 32
            for i, arm in enumerate(("BF16", "RTN4", "RTN8")):
                member = f"scores/formal/qwen8/{arm}/textvqa_common_formal_reserve_{start:05}.json"
                score = next(row["semantic_logits"] for row in read_member(results, member)["rows"]
                             if row["sample_id"] == name)
                order = sorted(range(len(score)), key=score.__getitem__, reverse=True)
                top_two = order[:2]
                assert score[order[0]] > score[order[1]] > score[order[2]]
                assert top_two[0] == vote["gold"]
                covered = [24 * (v in top_two) for v in vote["five_vote_semantics"]]
                assert covered == vote["coverage_count_of_24"][0][i]
                example["scores"][arm] = score
                example["top_two"][arm] = [question["options"][j] for j in top_two]
                example["covered"][arm] = sum(covered) // 24
            assert example["top_two"]["BF16"] == example["top_two"]["RTN8"]
            examples.append(example)
    return examples


def figure_data():
    v63 = read(f"{V63}/FORMAL_RESULT.json")["branches"]
    v64 = read(f"{V64}/PRIMARY_RESULT.json")
    qwen, phi = v63["R1"], v64["phi"]
    gemma = read(f"{V65}/V65_E1_RESULT.json")
    vizwiz = read(f"{V67}/V67_E1_RESULT.json")
    r1 = [
        {"label": MODELS["qwen8"], "level": 98.75, "macro": [qwen["effect"], qwen["lower"]],
         "sources": {s: [d["effect"], d["lower"]] for s, d in qwen["sources"].items()}},
        {"label": MODELS["phi"], "level": 99.375, "macro": [phi["macro"][1], phi["macro_lower"][1]],
         "sources": {s: [p[1], l[1]] for s, p, l in zip(phi["sources"], phi["source_points"], phi["source_lower"], strict=True)}},
        {"label": MODELS["gemma4b"], "level": 99.375,
         "macro": [gemma["macro_point"], gemma["macro_one_sided_lower_99_375"]],
         "sources": {s: [d["effect"], d["one_sided_lower_99_375"]] for s, d in gemma["sources"].items()}},
    ]
    viz = [vizwiz["strict_reversal_W4_minus_W8"], vizwiz["lower_98_75"]]
    curves = read(f"{V7}/QIRA_MARGIN_CURVE_DATA.json")["model_data"]
    recipe = v64["E2"]
    recipe_rows = [dict(label=k.replace("4-", " − ").removesuffix("4"), point=x, interval=ci)
                   for k, x, ci in zip(recipe["contrasts"], recipe["points"], recipe["simultaneous_intervals"], strict=True)]
    v61b = read(f"{V61}/B_RESULT.json")["components"]["pooled.J"]
    direction = [
        {"label": "Observed", "point": v61b["estimate"], "lower_97_5": v61b["lower_97_5"]},
        {"label": "Isotropic, measured energy", "point": -.0092, "source": f"{REPORT}, §10.5"},
        {"label": "Layout-mixed donors", "point": -.0048, "source": f"{REPORT}, §10.5"},
        {"label": "Layout-matched donors", "point": .1092, "source": f"{REPORT}, §10.5"},
    ]
    v61a = read(f"{V61}/A_RESULT.json")["components"]["pooled.P"]
    ordinary = [
        {"label": "VQA v2 + VizWiz", "votes": 7680, "point": v61a["estimate"],
         "lower": v61a["lower_97_5"], "level": 97.5},
        {"label": "TextVQA", "votes": 5120, "point": v63["H2"]["effect"][1],
         "lower": v63["H2"]["lower"][1], "level": 98.75},
    ]
    votes = read(f"{V7}/QIRA_HUMAN_COVERAGE.json")
    means = np.mean([s["strong"]["W4_minus_W8_by_model"] for s in votes["strong_history_sources"].values()], axis=(0, 1))
    assert np.allclose(means[2:4], [means[1]-means[0], means[1]+means[0]])
    assert np.allclose(means[3:], v64["E4"]["point"])
    # Percentile intervals from the follow-up decomposition in report §10.4, per 1,000.
    labels_and_intervals = [("Removed", (3.26, 10.35)), ("Recovered", (4.82, 12.57)),
                            ("Net coverage", (-3.39, 7.16)), ("Total turnover", (10.12, 20.44))]
    strong = [dict(label=label, point=point*1000, interval=ci)
              for point, (label, ci) in zip(means[:4], labels_and_intervals, strict=True)]
    return dict(
        examples=example_data(), rank_reversals=r1, gemma_independent_vizwiz=viz, margin_curves=curves,
        recipes=recipe_rows, layout_direction=direction, ordinary_human_turnover=ordinary,
        strong_human_turnover=strong, strong_formal_total_lower_98_75=v64["E4"]["lower"][0]*1000,
        figure_width_mm=WIDTH_MM, matplotlib_version=mpl.__version__,
    )


def new_figure(height_mm):
    return plt.figure(figsize=(WIDTH_MM / 25.4, height_mm / 25.4), facecolor="white")


def title(fig, x, y, letter, heading):
    fig.text(x, y, letter, fontsize=10, weight="bold", va="center")
    fig.text(x + .030, y, heading, fontsize=9, weight="bold", va="center")


def horizontal_scale(ax, xlim, ylim, ticks, xlabel):
    ax.set(xlim=xlim, ylim=ylim, xticks=ticks, xlabel=xlabel)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.7)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=RULE, lw=.8, zorder=1)


def interval(ax, y, point, lo, hi=None, *, color=BLUE, marker="o", size=4.5, solid=True):
    # A filled/hollow point and endpoint caps encode the estimand and available limits.
    ax.hlines(y, lo, point if hi is None else hi, color=color, lw=1.15, zorder=2)
    ends = [lo] if hi is None else [lo, hi]
    ax.plot(ends, [y]*len(ends), ls="none", marker="|", color=color, ms=5, mew=1.0, zorder=3)
    ax.plot(point, y, ls="none", marker=marker, color=color, ms=size, mew=1.05,
            mfc=color if solid else "white", zorder=4)


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", metadata={"Title": name.replace("_", " "), "CreationDate": None})
    plt.close(fig)


def figure1(data):
    fig = new_figure(110)
    title(fig, .015, .962, "a", "Two TextVQA shortlists")
    title(fig, .462, .962, "b", "Strict non-reference pair reversals")
    examples = fig.add_axes([.014, .125, .418, .775])
    examples.set_axis_off()
    for i, ex in enumerate(data["examples"]):
        base = .545 if i == 0 else .065
        examples.add_patch(Rectangle((0, base), 1, .427, fc="#F5F8FB", ec=GRID, lw=.65))
        question = ex["question"].capitalize()
        if i == 1:
            question = question.replace("book on the right?", "book\non the right?")
        examples.text(.05, base+.39, question, va="top", fontsize=9, weight="bold", linespacing=1.1)
        votes = Counter(ex["options"][j] for j in ex["held_out_answers"])
        first = ex["top_two"]["BF16"][0]
        examples.text(.05, base+.254, f"Common first answer  {first}", va="center", fontsize=8)
        examples.text(.05, base+.201, "Precision", color=MUTED, fontsize=7.6)
        examples.text(.34, base+.201, "Second answer", color=MUTED, fontsize=7.6)
        examples.text(.94, base+.201, "Covered", color=MUTED, fontsize=7.6, ha="right")
        for j, (label, arm) in enumerate((("BF16, W8", "BF16"), ("W4", "RTN4"))):
            y = base+.146-j*.060
            color = INK if j == 0 else BLUE
            examples.text(.05, y, label, color=color)
            examples.text(.34, y, ex["top_two"][arm][1], color=color)
            examples.text(.94, y, f"{ex['covered'][arm]}/5", ha="right", color=color, weight="bold")
        answers = ", ".join(f"{n} {answer}" for answer, n in votes.most_common())
        examples.text(.05, base+.030, f"Held-out votes  {answers}", color=MUTED, fontsize=7.3)
    ax = fig.add_axes([.680, .143, .294, .748])
    tags = ["Qwen3-VL-8B", "Phi-4-multimodal", "Gemma-3-4B-IT"]
    labels, ys = [], []
    row = 0
    for group, tag in zip(data["rank_reversals"], tags, strict=True):
        labels.append(tag)
        ys.append(row)
        interval(ax, row, *[100*x for x in group["macro"]], color=INK, marker="D", size=5.3)
        for source, (point, lower) in group["sources"].items():
            row += 1
            labels.append(SOURCES[source])
            ys.append(row)
            interval(ax, row, 100*point, 100*lower, solid=False)
        row += 1.55
    labels.append("VizWiz (independent)")
    ys.append(row - .55)
    interval(ax, ys[-1], *[100*x for x in data["gemma_independent_vizwiz"]], color=PURPLE, marker="s")
    horizontal_scale(ax, (-.3, 20), (row+.2, -.55), [0, 5, 10, 15, 20], "W4 − W8 reversal rate (pp)")
    ax.set_yticks(ys, labels)
    for tick, label in zip(ax.get_yticklabels(), labels, strict=True):
        if label in tags:
            tick.set_weight("bold")
    fig.text(.492, .917, "Bars extend to one-sided lower bounds.", color=MUTED, fontsize=7.6)
    save(fig, "fig1_rank_reversals")


def figure2(data):
    fig = new_figure(106)
    title(fig, .015, .959, "a", "RTN-W4 reversal probability")
    colors = (BLUE, PURPLE, ORANGE)
    markers = ("o", "s", "^")
    for column, (model, rows) in enumerate(data["margin_curves"].items()):
        ax = fig.add_axes([.091 + .309*column, .591, .260, .251])
        for i, (color, marker) in enumerate(zip(colors, markers, strict=True)):
            valid = [(r["margin"], r["probabilities_low_mid_high"][i]) for r in rows
                     if r["probabilities_low_mid_high"][i] is not None]
            x, y = zip(*valid)
            ax.plot(x, y, ls="none", marker=marker, ms=(3.8, 5.2, 6.0)[i], color=color,
                    mfc="none" if i else color, clip_on=False, zorder=3)
        ax.set_title(MODELS[model], loc="left", fontsize=8.3, pad=5)
        ax.set(xscale="log", xlim=(.19, 9.4), ylim=(0, .61), yticks=[0, .2, .4, .6])
        ax.set_xticks([.25, 1, 4, 8], labels=["0.25", "1", "4", "8"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", length=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.7)
        if column == 0:
            ax.set_ylabel("Reversal probability")
        else:
            ax.tick_params(labelleft=False)
    fig.text(.530, .506, "Absolute BF16 score gap (logit units, log scale)", ha="center")
    handles = [Line2D([], [], ls="none", marker=mark, color=color, ms=(3.8, 5.2, 6.0)[i], label=label,
                      mfc="none" if i else color)
               for i, (color, mark, label) in enumerate(zip(colors, markers, ("Low", "Middle", "High"), strict=True))]
    fig.legend(handles=handles, title="Energy tertile", loc="center", bbox_to_anchor=(.520, .441),
               ncols=3, borderaxespad=0, frameon=False, fontsize=7.7, title_fontsize=7.7)
    title(fig, .015, .345, "b", "Native four-bit recipes in Qwen3-VL-8B")
    ax = fig.add_axes([.198, .135, .779, .148])
    for y, d in enumerate(data["recipes"]):
        interval(ax, y, 100*d["point"], *[100*v for v in d["interval"]])
    ax.set_yticks(range(3), [d["label"] for d in data["recipes"]])
    horizontal_scale(ax, (-6, 8.25), (2.6, -.6), [-6, -4, -2, 0, 2, 4, 6, 8], "Difference in reversal rates (pp)")
    save(fig, "fig2_margin_energy_recipes")


def figure3(data):
    fig = new_figure(70)
    title(fig, .015, .943, "a", "Crossed layouts for one fixed menu")
    title(fig, .475, .943, "b", "Response to printing the focal answer as D")
    diagram = fig.add_axes([.035, .125, .385, .71])
    diagram.set_axis_off()
    for i, (label, rival) in enumerate((("D", "B"), ("B", "D"))):
        diagram.text(.38 + .409*i, .992, f"Focus as {label}", ha="center", va="top", weight="bold")
        for j in range(2):
            x, y = .223 + .409*i, .537 - .470*j
            candidate_rows = [("A", "Other 1"), (rival, "Rival"), ("C", "Other 2"), (label, "Focus")]
            if j == 0:
                candidate_rows[1], candidate_rows[3] = candidate_rows[3], candidate_rows[1]
            diagram.add_patch(Rectangle((x, y), .312, .361, ec=GRID, fc="white", lw=.65))
            for k, (letter, answer) in enumerate(candidate_rows):
                row = y+.311-.084*k
                focus = answer == "Focus"
                if focus:
                    diagram.add_patch(Rectangle((x+.014, row-.038), .284, .077, fc=LIGHT, lw=0))
                style = dict(weight="bold" if focus else "normal", color=BLUE if focus else INK)
                diagram.text(x+.035, row, letter, va="center", **style)
                diagram.text(x+.105, row, answer, va="center", **style)
    diagram.text(.185, .72, "Interior\nrow", va="center", ha="right", color=MUTED)
    diagram.text(.185, .25, "Last\nrow", va="center", ha="right", color=MUTED)
    ax = fig.add_axes([.694, .214, .278, .583])
    for y, d in enumerate(data["layout_direction"]):
        point = 100*d["point"]
        if "lower_97_5" in d:
            interval(ax, y, point, 100*d["lower_97_5"], marker="D", size=5, color=INK)
        else:
            ax.plot(point, y, marker="os^"[y-1], mfc="white", color=BLUE, ms=5, zorder=3)
    ax.set_yticks(range(4), [d["label"] for d in data["layout_direction"]])
    horizontal_scale(ax, (-3.2, 16), (3.6, -.6), [-2, 0, 4, 8, 12, 16],
                     "Checkpoint difference in W4 − W8\nchange in focal win score (pp)")
    save(fig, "fig3_layout_direction")


def figure4(data):
    fig = new_figure(62)
    title(fig, .015, .929, "a", "Non-reference runner-up swaps")
    title(fig, .521, .929, "b", "Strong-support coverage changes")
    ordinary = fig.add_axes([.207, .254, .275, .513])
    for y, d in enumerate(data["ordinary_human_turnover"]):
        interval(ordinary, y, d["point"]*1000, d["lower"]*1000, solid=False)
    ordinary.set_yticks([0, 1], [f"{d['label']}\n({d['votes']:,} votes)" for d in data["ordinary_human_turnover"]])
    horizontal_scale(ordinary, (-.15, 10.3), (1.55, -.55), [0, 2, 4, 6, 8, 10],
                     "Additional changes per 1,000 votes")
    strong = fig.add_axes([.675, .254, .301, .513])
    rows = [data["strong_human_turnover"][i] for i in (0, 1, 3, 2)]
    for y, (d, color, marker) in enumerate(zip(rows, (ORANGE, BLUE, INK, PURPLE), ("s", "o", "D", "^"), strict=True)):
        interval(strong, y, d["point"], *d["interval"], color=color, marker=marker, solid=y != 3)
    strong.plot(data["strong_formal_total_lower_98_75"], 2, marker=">", ls="none", ms=4.8,
                color=INK, mfc="white", clip_on=False, zorder=5)
    strong.set_yticks(range(4), [d["label"] for d in rows])
    horizontal_scale(strong, (-5.8, 22.4), (3.5, -.5), [-5, 0, 5, 10, 15, 20],
                     "W4 − W8 per 1,000\nweighted evaluation votes")
    save(fig, "fig4_human_coverage")


def main():
    data = figure_data()
    (HERE / "figure_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    with mpl.rc_context(STYLE):
        for build in (figure1, figure2, figure3, figure4):
            build(data)


if __name__ == "__main__":
    main()
