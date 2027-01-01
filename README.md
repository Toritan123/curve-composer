# CurveComposer

**You draw the shape of the music. A small GPT fills in the notes.**

A from-scratch symbolic music generator that trains on an 8GB MacBook. Two
models: one flattens everything to a single instrument, one writes full General
MIDI arrangements. It renders through fluidsynth when you have a SoundFont, and
**through its own NumPy synthesizer when you don't** — so it makes sound on a
machine with nothing installed.

```bash
# "Start quiet, peak in the middle, settle at the end" — in A minor
python generate.py --key A --minor --curve arch --bars 32
# -> output/gen_01.mid  +  output/gen_01.wav
```

*(日本語の説明は[下半分](#日本語)にあります)*

---

## Why another music model?

Most small music models have two failure modes: the harmony drifts out of key,
and nothing ever *develops* — no repetition, no build, no arc. Retraining a
bigger model is the usual answer, and it needs hardware most people don't have.

CurveComposer fixes both **at decoding time**, on a model small enough to train
at home:

### 1. You compose the arc, not just press "generate"

Give it a **tension curve** and the piece follows it: dynamics track the curve
note by note, while note density and register step to it every 8 bars.

```bash
python generate.py --curve arch            # rise then fall
python generate.py --curve build           # slow burn to a finish
python generate.py --curve 0.1,0.9,0.2,1.0 # draw your own shape
```

This works because the model is trained to emit **control tokens**
(key / mode / density / register) every 8 bars — and at generation time the
sampler **overwrites those tokens with the values your curve asks for**. The
model still decides the notes; the curve decides the shape.

### 2. Music theory as a decoding constraint

Notes outside the chosen key get their probability suppressed — fully banned at
`--scale 1.0`, or softly penalized so chromatic passing tones still slip
through. The constraint **relaxes automatically as tension rises**, so climaxes
are allowed to get spicy.

### 3. Structure by self-similarity

Notes that appeared *on the same beat N bars ago* get a bonus, which nudges the
model into repeating and varying its own material instead of wandering.

### 4. It makes sound by itself

`render.py` picks the best renderer available:

- **fluidsynth** with a SoundFont, when you have one — full General MIDI, all
  128 programs and drum kits.
- **built-in**, otherwise — additive synthesis written in NumPy (per-harmonic
  decay, string inharmonicity, key-strike noise, ADSR, FFT convolution reverb).
  Seven timbres, stereo, 44.1kHz, and **zero audio dependencies**, so the repo
  makes sound on a machine with nothing installed.

```bash
python render.py mysong.mid                      # auto-picks
python render.py mysong.mid --engine builtin --timbre strings
```

For the SoundFont path: `brew install fluid-synth`, then drop any `.sf2`/`.sf3`
into `soundfonts/` (e.g. [MuseScore General](https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/), 38MB).

---

## Quickstart

Requires Python 3.10–3.12 (PyTorch does not yet support 3.13+).

```bash
git clone https://github.com/Toritan123/curve-composer.git
cd curve-composer
python3.11 -m venv .venv
./.venv/bin/pip install -r requirements.txt

./.venv/bin/python download_data.py      # POP909: 909 pop piano arrangements
./.venv/bin/python prepare_data.py       # MIDI -> tokens (~15s)
./.venv/bin/python train.py              # ~2.4h on an M1; checkpoints along the way
./.venv/bin/python generate.py --n 3     # writes .mid and .wav
```

No GPU required. Training uses Apple MPS when available; generation defaults to
CPU because per-step GPU synchronization makes MPS slower for a model this size.

Don't want to train? Grab the weights from [Releases](../../releases) and drop
them in `checkpoints/` — `model_piano.pt` for `generate.py`, `model_gm.pt` for
`generate_gm.py`. Loading the wrong one is caught with a clear message rather
than quietly producing nonsense.

Want to hear it first? [`examples/`](examples/) has generated MIDI and an MP3.

---

## How it works

### Representation

Music becomes a token sequence that keeps bars and beats explicit, so the model
never has to count time on its own (a REMI-style encoding):

```
BOS KEY_6 MODE_maj DENS_2 REG_2       <- control tokens, re-emitted every 8 bars
BAR POS_0 PITCH_75 DUR_2 VEL_7
        PITCH_47 DUR_6 VEL_4          <- same POS = a chord
    POS_4 PITCH_73 DUR_1 VEL_7
BAR ...
EOS
```

Two details that mattered more than expected:

- **Time signatures in the wild are garbage.** In POP909, 65 of 120 sampled
  files claim 1/4. Downbeat metadata is ignored entirely; bars are a fixed 16
  steps derived from the beat grid, and the **bar line is phase-aligned to
  wherever note onsets actually cluster.**
- **Tempo gets detected at half or double speed.** Beat spacing is normalized
  into a sane range, which moved the dataset's median from ~64 BPM to a correct
  128 BPM — recovering real 16th-note resolution.

Round-trip (MIDI → tokens → MIDI) preserves every note and reproduces duration
within ~1%.

### Model

A standard decoder-only Transformer — 6 layers, 8 heads, 384 dims, 512 context,
**10.9M parameters**, weight-tied embeddings, `scaled_dot_product_attention`.
Nothing exotic; the interesting part is what happens during decoding.

### Steering

`GPT.generate()` takes a `logit_fn` hook that rewrites the distribution at every
step. `src/steering.py` implements the three interventions above through it, so
**all control is inference-time — no retraining, no fine-tuning, no LoRA.**

---

## Does it actually work?

`evaluate.py` generates pieces under each setting and measures them:

**The model**: 10.9M parameters, trained on POP909 (909 songs → 5.2M tokens) for
2250 steps in about 2.4 hours on an M1 MacBook Air (8GB). Validation loss
**1.4811**, perplexity 4.40, next-token accuracy 48.9%.

**The steering**, measured over 5 pieces × 24 bars per setting, all in C major
with the same `arch` curve:

| Setting | Out-of-key notes | Self-similarity | Density ↔ curve | Dynamics ↔ curve |
|---|---|---|---|---|
| Unsteered | 29.9% | 0.47 | 0.05 | −0.11 |
| + key constraint | **0.0%** | 0.43 | 0.22 | −0.01 |
| + tension curve | 0.0% | 0.52 | 0.35 | **0.59** |
| + structure bias (everything) | 0.0% | **0.84** | **0.48** | 0.50 |

Each intervention moves the number it is supposed to move: the key constraint
eliminates out-of-key notes, the curve turns dynamics from uncorrelated
(−0.11) to clearly following the shape (0.59), and the structure bias nearly
doubles self-similarity (0.47 → 0.84).

Reproduce with `python evaluate.py --n 5 --bars 24 --seed 101`.

**What the numbers don't say**: density tracks the curve at 0.48, not 0.9. The
control tokens only appear every 8 bars, and biasing the bar-end token can only
push so far before the music turns into a wall of notes. It shapes the arc; it
does not dictate it.

---

## General MIDI mode

The piano model flattens every part into one stream. GM mode keeps the
arrangement: all 128 programs plus drums, as separate parts.

```bash
python download_data.py lakh              # 17k real GM files
python download_data.py pop909
python prepare_data.py --mode gm          # everything in data/midi
python train.py --block_size 1024 --batch_size 4 --accum 4 --iters 15000 --warmup 500 --tag v3
python generate_gm.py --instruments band --key F --curve song
```

**Trained model (v5.0)**: 32.2M parameters (10 layers, 512 dims), the same size as
v4. It continues from v4 for 72,000 more steps on all of Lakh plus POP909
(142,561 songs, 1.17B tokens), with random transposition of up to 3 semitones.
That took about 7.5 hours on two free Kaggle T4s. All versions are scored on the
same 627 held-out songs; 443 songs resembling them were removed from training:

| | v5.0 | v4.0 | v3.0 |
|---|---|---|---|
| Parameters | 32.2M | 32.2M | 11.2M |
| Training songs | 142,561 | 81,287 | 17,872 |
| Validation loss | **0.676** ± 0.012 | 0.721 ± 0.013 | 0.844 ± 0.015 |
| Next-token accuracy | **78.8%** | 77.6% | 74.5% |

Transposed copies and independent transcriptions of a held-out song are not
detected, so the scores may be slightly flattering.

None is comparable with v2.0 (0.8800), which used a more verbose token format.

**Randomness matters more than the loss for rhythm.** With the setting tuned
for v3 (`--temperature 1.1`), v4 predicted better but its drums wandered. The
default is now 0.9:

| | Songs | Drums identical to the previous bar | Bars with snare on 2 and 4 |
|---|---|---|---|
| v3, temperature 1.1 | 11 | 0.83 | 1% |
| v4, temperature 1.1 | 12 | 0.56 | 14% |
| v4, temperature 0.9 | 12 | 0.85 | 29% |
| **v5, temperature 0.9 (default)** | 12 | 0.83 | 22% |
| Real songs, not trained on | 124 | 0.74 | 43% |

The first column is the overlap of drum hits between neighbouring bars. These
are small samples and songs vary a lot: v5's rhythm is not measurably better or
worse than v4's. For v3 and older, pass
`--temperature 1.1`.

The commands above train a v3-sized model on a Mac. For v4 and v5,
`colab/lmd_job.py` tokenizes Lakh in 41 parts, `prepare_data.py --tokens` merges
them, and a script in `colab/` trains on a free GPU: `colab_job.py` or
`kaggle_job.py` for v4, `kaggle_v5.py` for v5. v4 was trained on the first 20
parts, about half of Lakh; v5 on all 41.

> **Correction (v3.0):** earlier versions of this page gave 0.8413 and 74.8%, measured
> on all 893 validation songs. Lakh contains many near-copies of the same song,
> and 29% of those validation songs shared passages with the training set. Under
> identical conditions the full set scores 0.832 ± 0.014 and the 627 clean songs
> 0.844 ± 0.015, so the effect was small, but the original split was not clean.
> `prepare_data.py` now removes near-duplicates and keeps related songs on the
> same side. Measured with `eval_loss.py`.

### Lock the ensemble

Declare who plays; everything else is banned at decode time.

```bash
python generate_gm.py --instruments pianotrio      # piano + bass + drums
python generate_gm.py --instruments "0,33,drums"   # by GM program number
```

Presets: `piano pianotrio band rock strings orchestra synth jazz`

### Give each part its own arc

```bash
python generate_gm.py --instruments band --curve arch \
    --track-curve drums=flat --track-curve bass=build
```

Drums hold steady, bass builds toward the end, everything else follows the
arch. Each part gets its own curve at decode time — no retraining, and no
single global condition.

### Compose a whole song

```bash
python generate_gm.py --instruments band --form pop               # about 2:24 at 120 BPM
python generate_gm.py --instruments band --form "I4 A8 C8 A8 C8 O4"
```

Letters are sections (I intro, A verse, B pre-chorus, C chorus, D bridge, O outro)
and numbers are bars. Presets: `pop short aaba`. The model only sees about 10 bars
at a time, so it cannot remember a chorus from 30 bars ago. The form is kept
outside the model: a section that returns is recalled, and only its last bar is
rewritten to lead into what follows.

The model often wrote a chorus thinner than the verse. So the first chorus is
compared with the verse and the section before it, and rewritten up to 4 times
until it has more notes than both. The target range comes from 195 real songs.
For 16 pairs of songs with identical verses and pre-choruses:

| Songs (of 16) whose chorus has fewer notes than | Without rewriting | With |
|---|---|---|
| the verse | 4 | **2** |
| the pre-chorus | 5 | **2** |

### Continue your own MIDI

```bash
python generate_gm.py --continue-from mysong.mid --context-bars 8 --bars 16
```

It reads the last bars of your file and writes what comes next, keeping your
file's own instruments unless you override `--instruments`.

### Adapt it to your own collection

The released weights know Western pop and rock, because that is what Lakh is.
If you have a few hundred MIDI files of your own, fine-tuning moves the style
without starting over:

```bash
python prepare_data.py --dir /path/to/your/midi --mode gm
python train.py --init_from checkpoints/model_gm.pt --tag mine \
    --block_size 1024 --batch_size 2 --accum 4 \
    --lr 1.5e-4 --iters 1200
python generate_gm.py --ckpt checkpoints/model_gm_jpop.pt --instruments band
```

`--init_from` takes the weights and nothing else — the optimizer state and step
count start fresh, which is what fine-tuning wants. `--tag` keeps the result in
its own file so the base model survives.

A few hundred songs is enough to shift the idiom: 705 files of Japanese pop
arrangements start at a validation loss of 0.99, where training from scratch
would start near 5.8. The base model does the heavy lifting.

**One caution**: weights fine-tuned on copyrighted arrangements are a different
legal situation from the base model. Keep those local.

### What GM mode costs

Multi-track bars are expensive, so duration and velocity are written only when
they change. That cut the token count by 40%. On the 42,082-song corpus where it
was measured, a bar is ~97 tokens and a 1024-token context holds about 10 bars.
Long-range shape still comes from the curve and the self-similarity bias.

---

## Command reference

| Script | What it does |
|---|---|
| `download_data.py` | Fetch POP909 (default) or MAESTRO |
| `prepare_data.py` | MIDI → token arrays: drops near-duplicates, keeps related songs on one side of the split |
| `train.py` | Train the model (`--resume` supported) |
| `generate.py` | Compose → `.mid` + `.wav` |
| `render.py` | Any MIDI → WAV |
| `generate_gm.py` | GM multi-track: ensemble lock, per-track curves, song form, continuation |
| `evaluate.py` | Measure the steering effects |
| `eval_loss.py` | Loss and accuracy of any checkpoint on any token file |
| `tests/test_pipeline.py` | Self-test, no pytest needed |

Useful `generate.py` flags:

| Flag | Meaning |
|---|---|
| `--key C --minor` | Key and mode (random key if omitted) |
| `--curve` | `flat rise fall arch valley wave build song`, or `0.2,0.9,0.4` |
| `--scale` | Key strictness. `0`=off, `1`=out-of-key notes banned |
| `--structure` | Motif repetition strength |
| `--dynamics` | How hard the curve pushes density and dynamics (`0`=off) |
| `--bars`, `--bpm` | Length and tempo |
| `--engine` | `auto` / `fluidsynth` / `builtin` |
| `--soundfont` | Path to a `.sf2`/`.sf3` |
| `--timbre` | `piano epiano pluck bell strings organ pad` (builtin only) |
| `--density`, `--register` | Pin these instead of following the curve |

---

## Honest limitations

- **It has no sense of form by itself.** Without `--form` you get about 32 bars of
  coherent material. With `--form`, sections return because they are recalled, not
  because the model planned them, and a melody does not develop across sections.
- **Two models, two shapes.** The piano model flattens everything into one
  stream; GM mode keeps the parts but only sees about 10 bars at a time.
- **The piano model is trained on 909 songs.** That is small. Expect pop-adjacent idioms and
  occasional cliché.
- **The synthesizer is a synthesizer**, not a sampled piano. It sounds clean and
  playable, not like a Steinway.
- **Nothing here is a research contribution.** Constrained decoding, REMI
  tokenization, and control tokens all exist in the literature. What's uncommon
  is the *combination* — curve-driven rewriting of the model's own control
  tokens, plus a self-contained renderer, in a repo you can train overnight on a
  laptop.

## Data and license

Code is MIT. **No music data ships in this repo.** `download_data.py` fetches
POP909 from its authors, under their terms — review them before use, and note
that any model you train inherits those terms.

---

<a name="日本語"></a>

# 日本語

**曲の「形」を指定すると、小さなGPTが音符で埋める作曲AI。**

8GBのM1 Macで学習から音声出力まで完結します。単一楽器版とGMマルチトラック版の
2モデルがあり、サウンドフォントがあればfluidsynthで、**無ければ自前のNumPy製
シンセで**鳴らします。何も入っていない環境でも音が出ます。

```bash
# 「静かに始まり、中盤で最高潮、最後に鎮まる」構成をAマイナーで
python generate.py --key A --minor --curve arch --bars 32
```

## 何が違うのか

小さな音楽モデルには決まった弱点が2つあります。**調が濁る**ことと、
**曲が展開しない**(繰り返しも盛り上がりもなく、だらだら続く)ことです。
普通は「もっと大きいモデルで学習し直す」で解決しますが、そのハードは
たいていの人が持っていません。

本プロジェクトは、この2つを**生成の瞬間の介入**で解決します。学習し直しは不要です。

### 1. 盛り上がりの設計図を渡せる

**緊張度カーブ**を与えると、曲がその形をなぞります。強弱は音ごとに、
音の密度と音域は制御トークンが出る8小節ごとに追従します。

```bash
python generate.py --curve arch             # 山なり
python generate.py --curve build            # 終盤で一気に
python generate.py --curve 0.1,0.9,0.2,1.0  # 自分で形を描く
```

仕組み: モデルは**8小節ごとに制御トークン**(調・旋法・密度・音域)を出すよう
学習されています。生成時にその出力を**カーブが指す値へ書き換える**ため、
音符はモデルが選び、構成はこちらが決められます。

### 2. 音楽理論を「デコード時の制約」として使う

指定した調から外れた音の確率を下げます。`--scale 1.0` で完全禁止、
中間値なら経過音として時々鳴ります。**緊張が高い場面では自動的に制約が緩み**、
クライマックスでは適度に濁ることを許します。

### 3. 自己相似で構造を作る

**N小節前の同じ拍**で鳴っていた音にボーナスを与え、主題の反復と変奏を促します。

### 4. 単体で音が出る

`render.py` が加算合成で音を作ります。倍音ごとの減衰、弦の硬さ(インハーモニシティ)、
打鍵ノイズ、ADSR、FFT畳み込みリバーブ。音色7種・ステレオ・44.1kHz、**音声系の依存ゼロ**。

## 使い方

Python 3.10〜3.12 が必要です(PyTorchが3.13+に未対応のため)。

```bash
python3.11 -m venv .venv
./.venv/bin/pip install -r requirements.txt

./.venv/bin/python download_data.py    # POP909 (909曲)
./.venv/bin/python prepare_data.py     # MIDI -> トークン (約15秒)
./.venv/bin/python train.py            # M1で約2.4時間 (途中も保存される)
./.venv/bin/python generate.py --n 3   # .mid と .wav を出力
```

学習済みモデルは [Releases](../../releases) から入手して `checkpoints/` に
置けば、学習を飛ばせます (ピアノ版 `model_piano.pt` / GM版 `model_gm.pt`)。
取り違えて読み込んだ場合は、無意味な曲が出る前にエラーで止まります。
生成例は [`examples/`](examples/) にMIDIとMP3で置いてあります。

## 仕組み

### 表現方法

小節と拍位置を明示的に持たせ、モデルが時間を数えなくて済むようにします(REMI方式)。

```
BOS KEY_6 MODE_maj DENS_2 REG_2       <- 制御トークン (8小節ごとに再出力)
BAR POS_0 PITCH_75 DUR_2 VEL_7
        PITCH_47 DUR_6 VEL_4          <- 同じPOSが続く = 和音
    POS_4 PITCH_73 DUR_1 VEL_7
BAR ...
EOS
```

実装して初めて分かった、効果の大きかった2点:

- **実データの拍子記号は当てにならない**。POP909では調べた120曲中65曲が
  「1/4拍子」と申告していました。小節線の情報は使わず、拍グリッドから
  16グリッド固定とし、**音の出だしが実際に集まる位置へ小節線を合わせています**。
- **テンポは半分/倍で検出されることがある**。拍間隔を常識的な範囲へ正規化した結果、
  データセットのBPM中央値が約64から正しい128になり、16分音符の解像度を回復しました。

MIDI→トークン→MIDIの往復で音は1つも失われず、曲の長さも1%程度の誤差で戻ります。

### モデル

普通のデコーダ専用Transformerです。6層・8ヘッド・384次元・文脈512、
**10.9Mパラメータ**、埋め込み重み共有。特殊なことはしていません。
面白いのは生成時の介入の方です。

### ステアリング

`GPT.generate()` に `logit_fn` フックを渡すと、各ステップの確率分布を書き換えられます。
上記3つの介入は `src/steering.py` にこの形で実装されており、
**すべて生成時のみ。再学習もファインチューニングも不要です。**

## 効果の測定

`evaluate.py` が設定ごとに複数曲を生成し、客観指標で比較します。

**モデル**: 10.9Mパラメータ。POP909(909曲 → 520万トークン)で2250ステップ、
M1 MacBook Air(8GB)で約2.4時間。検証loss **1.4811**、パープレキシティ4.40、
次トークン的中率48.9%。

**ステアリングの効果**(各設定5曲×24小節、すべてCメジャー・同じ`arch`カーブ):

| 設定 | 調外の音 | 自己相似度 | 密度↔カーブ | 強弱↔カーブ |
|---|---|---|---|---|
| 制御なし | 29.9% | 0.47 | 0.05 | −0.11 |
| + 調性制約 | **0.0%** | 0.43 | 0.22 | −0.01 |
| + 緊張度カーブ | 0.0% | 0.52 | 0.35 | **0.59** |
| + 構造バイアス(全部) | 0.0% | **0.84** | **0.48** | 0.50 |

それぞれの介入が、狙った数値だけを動かしています。調性制約は調外の音を消し、
カーブは強弱を無相関(−0.11)から明確な追従(0.59)へ変え、構造バイアスは
自己相似度をほぼ倍(0.47→0.84)にしています。

再現方法: `python evaluate.py --n 5 --bars 24 --seed 101`

**この数値が語らないこと**: 密度の追従は0.48であって0.9ではありません。制御トークンは
8小節に1度しか現れず、小節を閉じるトークンへの介入も強めすぎると音の壁になります。
カーブは曲の輪郭を整えますが、支配はしません。

---

## GMマルチトラック

ピアノ版は全パートを1本に潰しますが、GMモードは編成をそのまま扱います。
128音色すべてとドラムを、別々のパートとして生成します。

```bash
python download_data.py lakh              # 実GM 17,000曲
python download_data.py pop909
python prepare_data.py --mode gm          # data/midi 以下を全部使う
python train.py --block_size 1024 --batch_size 4 --accum 4 --iters 15000 --warmup 500 --tag v3
python generate_gm.py --instruments band --key F --curve song
```

**学習済みモデル (v5.0)**: 32.2Mパラメータ(10層・512次元)で、大きさは v4 と同じです。
v4 の続きから、Lakh のすべてと POP909(142,561曲、11億7,053万トークン)で
72,000ステップ学習しました。学習中は曲を上下3半音までランダムに移調しています。
無料の Kaggle の T4 2つで約7.5時間でした。どの版も、学習に使っていない同じ627曲で
採点しています(この627曲に似た443曲は、学習から外しました)。

| | v5.0 | v4.0 | v3.0 |
|---|---|---|---|
| パラメータ数 | 32.2M | 32.2M | 11.2M |
| 学習曲数 | 142,561曲 | 81,287曲 | 17,872曲 |
| 検証loss | **0.676** ± 0.012 | 0.721 ± 0.013 | 0.844 ± 0.015 |
| 次トークン的中率 | **78.8%** | 77.6% | 74.5% |

採点用の曲を移調した版や、別の人が打ち直した版は見つけられないので、
数字が少し良く出ている可能性はあります。

v2.0 (0.8800) とはトークンの形式が違うので、この数字とは比べられません。

**リズムには、lossよりもランダムさの設定が効きました。** v3 用の値
(`--temperature 1.1`)のままだと、v4 は予測が正確なのにドラムが安定しません
でした。今の標準は 0.9 です。

| | 曲数 | 隣の小節とのドラムの一致 | 2・4拍目にスネアが入る小節 |
|---|---|---|---|
| v3(1.1) | 11 | 0.83 | 1% |
| v4(1.1) | 12 | 0.56 | 14% |
| v4(0.9) | 12 | 0.85 | 29% |
| **v5(0.9、標準)** | 12 | 0.83 | 22% |
| 実際の曲(学習に未使用) | 124 | 0.74 | 43% |

曲数が少なく、曲ごとの差も大きいので目安です。v5 のリズムは、v4 と比べて
良くなったとも悪くなったとも言えません。v3 以前のモデルには
`--temperature 1.1` を付けてください。

上のコマンドは、Mac で v3 と同じ大きさのモデルを学習するものです。v4 と v5 では
`colab/lmd_job.py` で Lakh を41個に分けてトークンにし、`prepare_data.py --tokens`
でまとめ、`colab/` のスクリプトで無料のGPUを使って学習しました(v4 は
`colab_job.py` と `kaggle_job.py`、v5 は `kaggle_v5.py`)。v4 に使ったのは最初の20個で
Lakh の約半分、v5 は41個すべてです。

> **訂正 (v3.0):** 以前は、検証用の893曲すべてで測った 0.8413 と 74.8% を載せて
> いました。Lakh にはほぼ同じ曲が多く、検証曲の29%は一部が学習データにも
> 入っていました。同じ条件で測り直すと、全曲では 0.832 ± 0.014、重複のない
> 627曲では 0.844 ± 0.015 です。影響は小さいものの、元の分け方は適切では
> ありませんでした。今の `prepare_data.py` はほぼ同じ曲を除き、似た曲を必ず
> 同じ側に入れます。測定には `eval_loss.py` を使いました。

### 編成を固定する

使う楽器を宣言すると、それ以外は生成時に禁止されます。

```bash
python generate_gm.py --instruments pianotrio      # ピアノ+ベース+ドラム
python generate_gm.py --instruments "0,33,drums"   # GM program番号で直接
```

プリセット: `piano pianotrio band rock strings orchestra synth jazz`

**禁止するだけでは足りません。** 5パートを宣言しても、モデルが乗りやすい
ベースとドラムだけで書き切ってしまうことが実際に起きました。そこで
「宣言したパートは8小節ごとに最低1回は鳴る」ことまで保証しています。

小節内の楽器はprogram番号の昇順に並ぶ(ドラムが最後)という学習データの
規則を利用して、**まだ出ていないパートを飛び越す楽器トークンを塞ぐ**方式です。
順番待ちの列に割り込ませるので、無理な位置に差し込まれることがありません。

```bash
python generate_gm.py --instruments synth --ensemble_period 4   # 4小節ごと
python generate_gm.py --instruments synth --ensemble_period 0   # 保証を切る
```

### パートごとに別の起伏を与える

```bash
python generate_gm.py --instruments band --curve arch \
    --track-curve drums=flat --track-curve bass=build
```

ドラムは一定、ベースは終盤で盛り上がり、残りは山なり。
**楽器ごとに別のカーブを生成時に効かせられます**。再学習は不要で、
曲全体に1つの条件を与えるだけの方式とはここが違います。

### 1曲まるごと作る

```bash
python generate_gm.py --instruments band --form pop               # 120BPMで約2分24秒
python generate_gm.py --instruments band --form "I4 A8 C8 A8 C8 O4"
```

文字が区間の種類(I イントロ、A Aメロ、B Bメロ、C サビ、D Cメロ、O アウトロ)、
数字が小節数です。`pop short aaba` は名前だけで使えます。モデルが一度に見えるのは
約10小節なので、30小節前のサビは思い出せません。そこで構成はモデルの外で持ち、
二度目からは前の内容を呼び戻して、次へつなぐ最後の1小節だけを書き直します。

モデルに任せると、サビが Aメロより薄くなることがよくありました。そこで最初のサビを
Aメロと直前の区間と比べ、どちらよりも音が多くなるまで最大4回書きます。
目標の範囲は、実際の曲195曲から決めました。AメロとBメロが同じ曲どうしを
16組で比べた結果です。

| サビの音数が少ない曲(16曲中) | 書き直しなし | あり |
|---|---|---|
| Aメロより少ない | 4 | **2** |
| Bメロより少ない | 5 | **2** |

### 自分の曲の続きを書かせる

```bash
python generate_gm.py --continue-from mysong.mid --context-bars 8 --bars 16
```

元ファイルの末尾を読んで続きを書きます。`--instruments` を省略すれば
元曲の楽器編成をそのまま引き継ぎます。

### パートだけを書き直す

```bash
python infill.py mysong.mid --track bass          # ベースだけ書き直す
python infill.py mysong.mid --track drums --n 3   # ドラムの案を3つ出す
python infill.py mysong.mid --track bass --to 34  # 別の音色に差し替える
python infill.py mysong.mid --add strings         # 無いパートを足す
```

**他のパートは1音も変わりません。** 出力は全パート入りのMIDIなので、
差し替えた結果をそのまま曲の中で聴けます。

左から右へ読むモデルでこれができるのは、トークンの並べ方のおかげです。
1小節は「楽器ごとにまとめ、program番号の昇順」に並んでいるので、

```
BAR  INST_0 …ピアノ…  INST_33 …ベース…  INST_DRUM …ドラム…
                      ^^^^^^^^^^^^^^^ ここだけ作り直す
```

「BAR + ピアノ」までを文脈として渡し、`INST_33` に続く部分を生成させれば
よいだけです。学習時とまったく同じ並びなので、**インフィリング専用の
学習は要りません**。自分より後ろのパートが見えないのも学習時と同じ条件です。

### 自分のコレクションに合わせる

公開している重みはLakh由来なので、知っているのは主に洋楽のポップ/ロックです。
手元に数百曲のMIDIがあれば、一から学習し直さずに作風を寄せられます。

```bash
python prepare_data.py --dir /path/to/your/midi --mode gm
python train.py --init_from checkpoints/model_gm.pt --tag mine \
    --block_size 1024 --batch_size 2 --accum 4 \
    --lr 1.5e-4 --iters 1200
python generate_gm.py --ckpt checkpoints/model_gm_mine.pt --instruments band
```

`--init_from` は重みだけを引き継ぎます(最適化状態と反復回数は初期化)。
`--tag` で別ファイルに保存されるので、元のモデルは残ります。

数百曲で十分に作風は動きます。J-POP編曲705曲の場合、**開始時点の検証lossが
0.99**でした。ゼロから学習すると5.8付近から始まるので、土台のモデルが
大部分を担っていることが分かります。

**注意**: 商業曲の編曲で微調整した重みは、元のモデルとは権利上の位置づけが
違います。手元に留めてください。

### Mac が重いときは Colab の GPU で続きを学習する

学習は500反復ごとに保存されるので、**Mac で途中まで回したものを Colab で続けられます**。
`colab/train_colab.ipynb` が手順を一通り持っています。

- Mac ではメモリ(8GB)の都合でバッチ4×勾配蓄積4、GPU ではバッチ16×蓄積1。
  **1ステップで見るトークン数が同じ**なので、学習率の予定はそのまま続きます
- `--amp` で混合精度(T4 は fp16、L4/A100 は bf16)。Mac では何もしません
- Colab の CLI があれば、ノートブックもドライブも要りません。
  `python colab/colab_job.py start` が GPU の確保・送信・学習・10分ごとの回収までやります
- Kaggle なら `python colab/kaggle_job.py upload`、続けて `start`。始めたあとは Mac を閉じても
  止まりません(電話番号の確認が済んでいないと、GPU なしで起動します)
- `--eval_batch 4` で、検証を Mac の前半と**同じ160区間**で測ります。
  指定しないとバッチ16で640区間を測ることになり、前半との比較(最良モデルの判定)がずれます
- チェックポイントはドライブに直接書くので、無料版で切断されても
  「すべてのセルを実行」で最後の保存から再開できます

Mac で6,000反復まで学習したものを、この設定で CPU から再開すると、
直後の val は 0.9403(保存時 0.9404)でした。デバイスとバッチ数を変えても
物差しが連続していることの確認です。

### GMモードの代償

マルチトラックは1小節あたりのトークンが多く、文脈に入る小節数が限られます。
どこが無駄かを4億トークン分数えたところ、**DURとVELだけで全体の53.6%**を
占め、その大半が**直前と同じ値の繰り返し**でした。

そこで POS と同じく「**変わったときだけ置く**」方式にしています。

| | 変更前 | 変更後 |
|---|---|---|
| 1小節あたり | 163トークン | **約98トークン** |
| 文脈1024で見える範囲 | 6.3小節 | **10.5小節** |
| 同じ計算量で学べる音楽 | 1.00倍 | **1.67倍** |

計算資源を増やさずに文脈と学習効率が1.7倍になります。往復では音が
1つも変わりません(長さ・強さとも復元されることをテストで確認しています)。

省略された値は直前の音から引き継ぎ、**楽器が変わるたびに忘れます**。
こうしておくとパート単位の差し替えが前のパートに依存しません。

### 生成した曲を実際の曲と比べる

`structure.py` は、各小節を音高クラスの集合に潰し、8小節前との類似度を
「同じ曲の無作為な2小節」の類似度で割った値を出します。

```bash
python structure.py "新=output/final/gm_v3/*.mid" "旧=output/final/gm/*.mid"
```

同じ条件(band編成 / Cメジャー / 120BPM / 32小節)で6曲ずつ作った結果です。

| | 学習量 | 8小節前との比 | 重複して消えた音 | 32小節を書ききった曲 |
|---|---|---|---|---|
| v3 | Lakh+POP909 17,872曲 | 1.04 ±0.01 | **14%** | **6 / 6** |
| 旧モデル(圧縮前) | Lakh 2,954曲 | 0.95 ±0.05 | 79% | 3 / 6 |
| **実際の曲**(学習に未使用) | — | **1.07 ±0.03** | — | — |

**比が1を大きく超えることを「曲らしさ」の証拠にはできません。** 人が作った曲でも
平均1.07で、無作為な2小節とほとんど差がありません。以前ここに「1.26なので
構造がある」と書いていましたが、実際の曲という基準を測らず、3曲だけで
判断した誤りでした。

差がはっきり出たのは重複率です。旧モデルが出した音の8割は、同じ高さの音の
重なりで、MIDIにすると消えていました。今は、同じ楽器が同じ位置で同じ音を
二度選べないようにしてあり、v4 の標準設定で作った6曲では1音も消えていません。

## 正直な限界

- **モデル自身は曲の構成を知りません**。`--form` なしで作れるのは、まとまりのある
  32小節ほどです。`--form` を付けると区間が戻ってきますが、モデルが計画したのではなく
  呼び戻しているだけで、区間をまたいでメロディーが発展することはありません。
- **モデルは2種類**。ピアノ版は全パートを1本に潰し、GM版は編成を保ちますが
  一度に見えるのは約10小節です。
- **ピアノ版の学習は909曲のみ**。決して多くはなく、ポップス寄りの手癖が出ます。
- **シンセはシンセ**です。生ピアノのサンプリング音源ではありません。
- **研究上の新規性を主張するものではありません**。制約付きデコード、REMI、
  制御トークンはいずれも既存技術です。珍しいのは**組み合わせ**
  (カーブによる制御トークンの書き換え + 自己完結した音声合成)と、
  ノートPCで一晩あれば再現できることです。

## データとライセンス

コードはMITです。**このリポジトリに音楽データは含まれません。**
`download_data.py` が配布元からPOP909を取得します。利用前に配布元の規約を
必ず確認してください。学習したモデルもその規約の影響を受けます。
