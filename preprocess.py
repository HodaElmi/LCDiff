"""Raw dataset files -> data/<dataset>/{train,test,labels}.npy + meta.json.

  python preprocess.py hai  --raw /path/to/hai-21.03
  python preprocess.py swat --raw /path/to/SWaT_Dataset_Normal_v1.csv /path/to/SWaT_Dataset_Attack_v0.csv
  python preprocess.py wadi --raw /path/to/WADI_14days_new.csv /path/to/WADI_attackdataLABLE.csv
"""
import argparse
import json

from lcdiff.data import preprocess, read_hai, read_swat, read_wadi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["hai", "swat", "wadi"])
    ap.add_argument("--raw", nargs="+", required=True, help="HAI: the folder; SWaT / WaDI: the normal file, then the attack file")
    ap.add_argument("--out", default=None, help="output folder (default data/<dataset>)")
    a = ap.parse_args()
    out = a.out or f"data/{a.dataset}"
    if a.dataset == "hai":
        meta = preprocess(*read_hai(a.raw[0]), out)
    elif a.dataset == "swat":
        if len(a.raw) != 2:
            ap.error("SWaT needs the normal file and the attack file")
        (tr, _), (te, y) = read_swat(a.raw[0]), read_swat(a.raw[1])
        meta = preprocess(tr, te, y, out)
    else:
        if len(a.raw) != 2:
            ap.error("WaDI needs the 14-day normal file and the attack file")
        meta = preprocess(*read_wadi(*a.raw), out, clip=True)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("columns", "dropped_constant")}, indent=1))


if __name__ == "__main__":
    main()
