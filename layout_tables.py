"""Format table entries for the reference comparison."""

import argparse
import re
from pathlib import Path

# Columns, full gutter in TeX points, exceptions after 1-based columns.
# The wide gutter separates header groups. Paired metrics use smaller gutters.
# c is used for constant-width decimals. r keeps variable-width numbers aligned.
STYLES = {
    "pub": ("lcccccc", 8, {2: 5, 4: 5, 6: 5}),
    "conditions": ("llccccccccc", 15, {1: 9, 2: 12, 3: 10, 5: 9, 6: 8, 7: 11}),
    "transfer": ("lcccccccccccc", 14, {2: 8, 4: 8, 6: 8, 8: 8, 10: 8, 12: 8}),
    "contrast": ("lcccccccc", 22, {2: 10, 4: 10, 6: 10, 8: 10}),
    "control": ("lcccccc", 6.8, {2: 4.2, 4: 4.2, 6: 4.2}),
    "abl": ("lcccccc", 6.8, {2: 4.2, 4: 4.2, 6: 4.2}),
    "lower": ("cccrrrc", 10, {}),
    "policies": ("lllccc", 12, {}),
    "stat": ("lrccc", 11, {}),
    "paired": ("lcccc", 16, {2: 9, 4: 9}),
    "details": ("lcccc", 20, {2: 14, 4: 14}),
    "shift": ("llccccc", 11, {1: 9, 2: 13}),
    "bike": ("lcccc", 14, {2: 9, 4: 9}),
    "matchedue": ("lcccccc", 15, {2: 9, 3: 9, 5: 9, 6: 9}),
    "redraw": ("lccccc", 13, {}),
    "high": ("lcccc", 14, {}),
    "factorial": ("lcrccccc", 13, {2: 8, 3: 8, 5: 8, 7: 8}),
    "trip": ("lcccc", 14, {2: 9, 4: 9}),
    "excursions": ("lrrrrrr", 14, {2: 9, 3: 9, 5: 9, 6: 9}),
    "alerts": ("lrrrrrr", 14, {2: 9, 3: 9, 5: 9, 6: 9}),
    "inactive": ("crrrcc", 12, {}),
    "crossed": ("lcccc", 13, {}),
    "affine": ("lcccccc", 15, {2: 9, 3: 9, 5: 9, 6: 9}),
    "deficit": ("lrrrrrrr", 13, {2: 9, 3: 9, 5: 9, 6: 9}),
    "rivals": ("llcrc", 13, {1: 10}),
    "history": ("llcl", 14, {}),
    "delayed": ("clcccccccc", 22, {1: 11, 3: 10, 5: 10, 7: 10, 9: 12}),
    "delayed_alerts": ("lcrcrc", 12, {}),
    "bridge": ("lccccrrrrcr", 17, {2: 10, 3: 10, 4: 10, 6: 10, 7: 10, 9: 10, 10: 10}),
    "directions": ("lcrrrrrr", 15, {1: 9, 3: 10, 4: 10, 6: 10, 7: 10}),
}
# Main Table I and supplementary Table SIII share the identical metric header,
# pair spacing and source-group rules. Only the natural stub width varies.
STYLES["inventory"] = STYLES["pub"]
assert STYLES["bike"] == STYLES["trip"]
assert STYLES["excursions"] == STYLES["alerts"]
assert STYLES["control"] == STYLES["abl"]
INLINE = {"lower": "appendix.tex", "alerts": "supplement.tex", "history": "install.tex"}
# Single labels beside two-tier metric headings.
STUBS = {
    "pub": "Method",
    "inventory": "Method",
    "transfer": "Method",
    "abl": "Method",
    "control": "Method",
    "bike": "Method",
    "contrast": "Source",
    "paired": "Source",
    "details": "Source",
    "matchedue": "Source",
    "trip": "Readout",
    "factorial": "Change",
}
# Align the adjacent controls and ablations. Give each dataset pair the same
# width when a long spanning title would otherwise enlarge the last metric.
FIXED = {
    "contrast": {i: "w{c}{30pt}" for i in range(2, 10)},
    "delayed": {i: "w{c}{32pt}" for i in range(3, 9)},
    "control": {1: "w{l}{67pt}"},
    "abl": {1: "w{l}{67pt}"},
    "bridge": {11: r"r<{\hspace{12pt}}"},
}
# Rows starting in the second tier retain the original TeX reading order.
SECOND_TIER = {
    "affine": ("Channel",),
    "directions": ("Field", r"$\eps$"),
    "bridge": ("Field",),
    "delayed": (r"$\eps$", "Method"),
}
RAW = re.compile(
    r"\\begin\{tabular\*\}\{\\linewidth\}\{@\{\\extracolsep\{\\fill\}\}([lrc ]+)@\{\}\}"
    r"(.*?)\\end\{tabular\*\}",
    re.S,
)


def format_table(key, source):
    if source.count(r"\begin{tabular*}") != 1 or not RAW.search(source):
        raise ValueError(f"{key} must contain one freshly generated tabular*")
    match = RAW.search(source)
    cols, gap, inner = STYLES[key]
    if len(cols) != len(match[1].replace(" ", "")):
        raise ValueError(f"Unexpected column count in {key}")
    spec = ""
    for i, col in enumerate(cols, 1):
        spec += FIXED.get(key, {}).get(i, col)
        if i in inner:
            spec += r"@{\hspace{" + str(inner[i]) + "pt}}"
    start = (
        r"\setlength{\tabcolsep}{"
        + f"{gap / 2:g}"
        + "pt}%\n"
        + r"\begin{tabular}{@{}"
        + spec
        + "@{}}"
    )
    header, marker, body = match[2].partition(r"\midrule")
    if not marker:
        raise ValueError(f"Missing header rule in {key}")
    if key in STUBS:
        label = STUBS[key]
        header = header.replace(label, r"\multirow{2}{*}[-.30em]{" + label + "}", 1)
    if key == "deficit":
        header = header.replace("Miss", r"\multirow{2}{*}[-.30em]{Miss}", 1)
    if r"\cmidrule" in header:
        # Remove the outside padding only on the last spanning cell.
        if key != "deficit":
            first, sep, last = header.rpartition(r"}{c}{")
            header = first + r"}{c@{}}{" + last
        trim = f"{gap * 0.38:g}pt"

        def trim_rule(m):
            edge = "0pt" if int(m[2]) == len(cols) else trim
            return r"\cmidrule(l{" + trim + "}r{" + edge + "}){" + m[1] + "-" + m[2] + "}"

        header = re.sub(r"\\cmidrule\(lr\)\{(\d+)-(\d+)\}", trim_rule, header)
    for label in SECOND_TIER.get(key, ()):
        before, after = header.rsplit(r"\cmidrule", 1)
        header = (
            before
            + r"\cmidrule"
            + after.replace(label, r"\multirow{-2}{*}[.30em]{" + label + "}", 1)
        )
    if key == "lower":
        for label in ("$W$", "$G$", r"$R_n^\star$"):
            header = header.replace(label, r"\multicolumn{1}{c}{" + label + "}")
    if key == "bridge":
        header = header.replace("Distinct seeds", r"\multicolumn{1}{@{}c@{}}{Distinct seeds}")
    if key in ("rivals", "directions"):
        n = 3 if key == "rivals" else 2
        labels = ("Traffic", "Air", "CO$_2$") + (("All", "Pooled") if key == "directions" else ())
        for label in labels:
            lead = r"\addlinespace[.22em]" if n == 2 and label in ("Air", "CO$_2$") else ""
            body = body.replace(
                label + "&", lead + r"\multirow{" + str(n) + "}{*}{" + label + "}&", 1
            )
    # Keep the primary rule strong and give section dividers a lighter weight.
    body = body.replace(r"\midrule", r"\midrule[.035em]")
    styled = start + header + marker + body + r"\end{tabular}"
    return source[: match.start()] + styled + source[match.end() :]


def content(source):
    """Strip the known layout commands only, keeping all cells and emphasis."""
    text = source[source.index(r"\toprule") : source.index(r"\bottomrule")]
    text = re.sub(r"\\cmidrule\([^)]*\)", r"\\cmidrule", text)
    text = text.replace(r"\midrule[.035em]", r"\midrule")
    text = text.replace(r"\addlinespace[.22em]", "")
    text = re.sub(r"\\multirow\{-?[23]\}\{\*\}(?:\[-?\.30em\])?\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\multicolumn\{1\}\{(?:@\{\})?c(?:@\{\})?\}\{([^{}]+)\}", r"\1", text)
    return text.replace("}{c@{}}{", "}{c}{")


def convert(source, destination, paper=False):
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if source == destination:
        raise ValueError("Choose a different destination to keep raw tables intact")
    files = {k: Path("tab" if paper else "") / (k + ".tex") for k in STYLES if k not in INLINE}
    if paper:
        files.update({k: Path(v) for k, v in INLINE.items()})
    converted = {}
    for key, file in files.items():
        raw = (source / file).read_bytes().decode("utf-8")
        target = destination / file
        if target.resolve() == (source / file).resolve():
            raise ValueError(f"Source and destination refer to the same file for {key}")
        newline = "\r\n" if "\r\n" in raw else "\n"
        raw = raw.replace("\r\n", "\n")
        result = format_table(key, raw)
        if content(raw) != content(result):
            raise ValueError(f"Table content changed in {key}")
        if key in INLINE and target.exists():
            # Preserve unrelated edits in a destination copy of the paper.
            original = RAW.search(raw)
            fresh = result[original.start() : len(result) - len(raw[original.end() :])]
            existing = target.read_bytes().decode("utf-8")
            newline = "\r\n" if "\r\n" in existing else "\n"
            existing = existing.replace("\r\n", "\n")
            if existing.count(original[0]) == 1:
                result = existing.replace(original[0], fresh)
            elif existing.count(fresh) == 1:
                result = existing
            else:
                raise ValueError(f"Unexpected existing inline table in {target}")
        converted[file] = result.replace("\n", newline).encode("utf-8")
    for file, data in converted.items():
        target = destination / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return len(converted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="store_true", help="Include the three inline tables")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(f"Formatted {convert(args.source, args.destination, args.paper)} tables.")
