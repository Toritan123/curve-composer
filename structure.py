"""
曲に「繰り返しの構造」があるかを測る.

    python structure.py "新=output/v2/*.mid" "旧=output/vgm/*.mid"

■ 何を測るのか

  AメロやサビのようなAABA構造がある曲では、ある小節は「8小節前の自分」に
  似ているはずです。そこで各小節を「鳴っている音高クラスの集合」に潰し、
  N小節前との重なり (Jaccard係数) を測ります。

  ただし重なりの絶対値だけでは意味が分かりません。ハ長調の曲なら、
  どの小節どうしを比べてもそこそこ似てしまうからです。そこで
  **同じ曲の中から無作為に選んだ2小節**をベースラインとして併記し、
  その比を見ます。

      比 > 1  … N小節前は「たまたま似ている」より似ている = 周期構造がある
      比 ≈ 1  … N小節前と無関係 = フレーズはあっても曲の構造はない

  ドラムは音高が打楽器の種類を表すので除きます。

■ 実測 (band編成 / Cメジャー / 120BPM / 3曲ずつ)

      新モデル (文脈10.5小節)   1.26   ← 8小節周期がある
      Lakh版   (文脈 6.3小節)   1.04
      J-POP版  (文脈 6.3小節)   0.91
      旧ゲーム音楽版            0.79

  文脈が8小節を超えて初めて比が1を明確に上回りました。
"""
import argparse
import glob
import random

import numpy as np
import pretty_midi


def bar_profiles(path: str, bpm: float, beats_per_bar: int = 4):
    """各小節を「鳴っている音高クラスの集合」にする (ドラムは除く)."""
    pm = pretty_midi.PrettyMIDI(path)
    bar = beats_per_bar * 60.0 / bpm
    n = max(1, int(np.ceil(pm.get_end_time() / bar)))
    prof = [set() for _ in range(n)]
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            prof[min(n - 1, int(note.start / bar))].add(note.pitch % 12)
    return [p for p in prof if p]


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 0.0


def similarity_at(profiles_per_file, lag: int) -> float:
    """lag小節前との類似度の平均."""
    v = [jaccard(p[i], p[i - lag])
         for p in profiles_per_file for i in range(lag, len(p))]
    return float(np.mean(v)) if v else 0.0


def random_baseline(profiles_per_file, seed: int = 0, n_pairs: int = 200):
    """同じ曲の無作為な2小節の類似度 (調による「地の似かた」)."""
    rng = random.Random(seed)
    v = []
    for p in profiles_per_file:
        if len(p) < 4:
            continue
        for _ in range(n_pairs):
            i, j = rng.sample(range(len(p)), 2)
            v.append(jaccard(p[i], p[j]))
    return float(np.mean(v)) if v else 0.0


def main():
    ap = argparse.ArgumentParser(epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="+", metavar="ラベル=パターン",
                    help='比べる対象. 例: "新モデル=output/v2/*.mid"')
    ap.add_argument("--bpm", type=float, default=120.0,
                    help="小節の長さを決めるテンポ")
    ap.add_argument("--lags", default="4,8", help="何小節前と比べるか")
    args = ap.parse_args()

    lags = [int(x) for x in args.lags.split(",")]
    head = f"{'':22}" + "".join(f"{f'{L}小節前':>9}" for L in lags)
    print(head + f"{'無作為':>9}{'比 (最大lag)':>14}")
    print("-" * len(head + " " * 23))

    for spec in args.groups:
        if "=" not in spec:
            raise SystemExit(f"[!] ラベル=パターン の形で指定してください: {spec}")
        label, pattern = spec.split("=", 1)
        files = sorted(glob.glob(pattern))
        if not files:
            print(f"{label:22}(該当ファイルなし: {pattern})")
            continue
        profs = [bar_profiles(f, args.bpm) for f in files]
        base = random_baseline(profs)
        vals = [similarity_at(profs, L) for L in lags]
        ratio = vals[-1] / base if base else 0.0
        print(f"{label:22}" + "".join(f"{v:9.3f}" for v in vals)
              + f"{base:9.3f}{ratio:14.2f}")


if __name__ == "__main__":
    main()
