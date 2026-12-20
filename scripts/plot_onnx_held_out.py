"""Visualize measured per-language ONNX B-minus-FP32 F1 changes, without inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("differences",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    with args.differences.open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==470 and len({(r["scope"],r["language"]) for r in rows})==470
    official={r["language"]:float(r["f1_delta_pp"]) for r in rows if r["scope"]=="official"}
    non={r["language"]:float(r["f1_delta_pp"]) for r in rows if r["scope"]=="non_overlap"}
    assert official.keys()==non.keys()
    # Rank by the absolute difference in the non-overlap view, then show both scopes.
    chosen=sorted(non,key=lambda l:(-abs(non[l]),l))[:15]
    chosen.sort(key=lambda l:(non[l],l))
    args.output.mkdir()
    fig,ax=plt.subplots(figsize=(9,6.6),layout="constrained")
    y=np.arange(len(chosen))
    ax.barh(y-.18,[official[l] for l in chosen],height=.32,label="Official",color="#3377a8")
    ax.barh(y+.18,[non[l] for l in chosen],height=.32,label="Non-overlap",color="#d08737")
    ax.axvline(0,color="#444",linewidth=.9)
    ax.set(yticks=y,yticklabels=chosen,xlabel="INT8 B minus FP32 F1 (percentage points)")
    ax.invert_yaxis()
    fig.suptitle("15 largest absolute language-level changes (ranked on non-overlap)")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.10),ncol=2,frameon=False)
    for ext in ("png","pdf"):
        fig.savefig(args.output/f"language_f1_deltas.{ext}",dpi=180,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)
    fp=lambda p:dict(size_bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    data=dict(source_csv=fp(args.differences),source_script=fp(Path(__file__)),
              selection="15 largest absolute non_overlap F1 changes, language-code ties, sorted by signed delta",
              files=[dict(path=p.name,**fp(p)) for p in sorted(args.output.iterdir())])
    (args.output/"integrity_manifest.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
