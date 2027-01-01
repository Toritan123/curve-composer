"""
パイプライン全体の自己テスト (pytest不要).

    ./.venv/bin/python tests/test_pipeline.py
"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import GPT, GPTConfig                                  # noqa: E402
from src.steering import MusicSteerer, make_curve                     # noqa: E402
from src.synth import SR, TIMBRES, render_note, render_notes, write_wav  # noqa: E402
from src.tokenizer import (                                           # noqa: E402
    BAR_ID, BAR_STEPS, BOS, EOS, ID2TOK, KEY_IDS, PITCH_IDS, VOCAB_SIZE,
    decode_tokens, encode_midi, estimate_key, scale_pitch_classes,
)

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'✓' if cond else '✗'} {name}{('  ' + detail) if detail else ''}")


def _make_midi(path, pitches=(60, 62, 64, 65, 67), bpm=120):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    inst = pretty_midi.Instrument(program=0)
    t = 0.0
    for _ in range(8):
        for p in pitches:
            inst.notes.append(pretty_midi.Note(80, int(p), t, t + 0.25))
            t += 0.25
    pm.instruments.append(inst)
    pm.write(path)
    return path


def test_synth():
    print("\n[シンセ]")
    for name in ("piano", "strings", "organ"):
        w = render_note(69, 0.6, 100, TIMBRES[name])
        spec = np.abs(np.fft.rfft(w))
        peak = np.fft.rfftfreq(len(w), 1 / SR)[np.argmax(spec)]
        check(f"{name}: A4の基音が440Hz付近", abs(peak - 440) < 8,
              f"{peak:.1f}Hz")
        check(f"{name}: 無音でない", float(np.abs(w).max()) > 0.01)
        check(f"{name}: 発散していない", np.all(np.isfinite(w)))

    audio = render_notes([(0.0, 0.5, 60, 90), (0.5, 1.0, 64, 90)])
    check("ステレオ2chで返る", audio.ndim == 2 and audio.shape[1] == 2)
    check("クリップしない", float(np.abs(audio).max()) <= 1.0,
          f"peak={np.abs(audio).max():.3f}")
    with tempfile.TemporaryDirectory() as d:
        p = write_wav(os.path.join(d, "a.wav"), audio)
        check("WAVが書ける", os.path.getsize(p) > 1000)
        import wave
        with wave.open(p) as w:
            check("WAVヘッダが正しい",
                  w.getnchannels() == 2 and w.getsampwidth() == 2
                  and w.getframerate() == SR)


def test_tokenizer():
    print("\n[トークナイザ]")
    check("語彙IDが連番", sorted(ID2TOK) == list(range(VOCAB_SIZE)),
          f"vocab={VOCAB_SIZE}")
    k, m = estimate_key([60, 62, 64, 65, 67, 69, 71] * 4)
    check("Cメジャーを推定できる", k == 0 and not m)
    k2, m2 = estimate_key([69, 71, 72, 74, 76, 77, 79] * 4)
    check("Aマイナーを推定できる", (k2, m2) in ((9, True), (0, False)),
          f"-> key={k2} minor={m2}")
    pcs = scale_pitch_classes(0, False)
    check("Cメジャースケールが正しい", pcs == {0, 2, 4, 5, 7, 9, 11})

    with tempfile.TemporaryDirectory() as d:
        src = _make_midi(os.path.join(d, "in.mid"))
        ids = encode_midi(src)
        check("MIDIをトークン化できる", len(ids) > 32, f"{len(ids)}トークン")
        check("BOSで始まりEOSで終わる", ids[0] == BOS and ids[-1] == EOS)
        check("制御トークンが入る", ids[1] in KEY_IDS)
        out = decode_tokens(ids, os.path.join(d, "out.mid"), bpm=120)
        check("MIDIに戻せる", out is not None and os.path.exists(out))
        import pretty_midi
        a = pretty_midi.PrettyMIDI(src)
        b = pretty_midi.PrettyMIDI(out)
        na = len([n for i in a.instruments for n in i.notes])
        nb = len([n for i in b.instruments for n in i.notes])
        check("往復で音数がほぼ保たれる", abs(na - nb) <= max(2, na * 0.05),
              f"{na} -> {nb}")
        pa = sorted({n.pitch for i in a.instruments for n in i.notes})
        pb = sorted({n.pitch for i in b.instruments for n in i.notes})
        check("音高集合が一致する", pa == pb)


def test_model():
    print("\n[モデル]")
    cfg = GPTConfig(vocab_size=VOCAB_SIZE, block_size=64, n_layer=2,
                    n_head=2, n_embd=64, dropout=0.0)
    m = GPT(cfg)
    x = torch.randint(3, VOCAB_SIZE, (2, 32))
    logits, loss = m(x, x)
    check("順伝播の形が正しい", logits.shape == (2, 32, VOCAB_SIZE))
    check("lossが有限", torch.isfinite(loss).item())
    check("重み共有されている", m.head.weight is m.tok_emb.weight)

    # 未来を見ていないか: 後ろのトークンを変えても前の予測は変わらない
    a = torch.randint(3, VOCAB_SIZE, (1, 16))
    b = a.clone()
    b[0, -1] = (b[0, -1] + 1) % VOCAB_SIZE
    m.eval()
    with torch.no_grad():
        la = m(a, a)[0][0, :-1]
        lb = m(b, b)[0][0, :-1]
    check("因果性が保たれている (未来を覗いていない)",
          torch.allclose(la, lb, atol=1e-5))

    out = m.generate(torch.tensor([[BOS]]), max_new_tokens=20)
    check("生成できる", out.shape[1] == 21)

    # KVキャッシュを使っても、毎回全文脈を計算した場合と同じ結果になること
    seq = torch.randint(3, VOCAB_SIZE, (1, 8))
    past, pos, maxdiff = None, 0, 0.0
    with torch.no_grad():
        for _ in range(12):
            ref, _ = m(seq)
            if past is None:
                cur, past = m(seq, pos_offset=0, use_cache=True)
                pos = seq.shape[1]
            else:
                cur, past = m(seq[:, -1:], past=past, pos_offset=pos,
                              use_cache=True)
                pos += 1
            maxdiff = max(maxdiff, (ref - cur).abs().max().item())
            seq = torch.cat([seq, ref[:, -1, :].argmax(-1, keepdim=True)], 1)
    check("KVキャッシュが全文脈計算と一致する", maxdiff < 1e-4, f"最大差={maxdiff:.1e}")

    # 文脈長を超えてもキャッシュ作り直しで破綻しないこと
    long = m.generate(torch.tensor([[BOS]]), max_new_tokens=cfg.block_size * 2,
                      top_k=20)
    check("文脈長を超えて生成できる",
          long.shape[1] == cfg.block_size * 2 + 1
          and bool((long < VOCAB_SIZE).all()))


def test_steering():
    print("\n[ステアリング]")
    c = make_curve("arch", 16)
    check("archカーブは中央が最大", int(np.argmax(c)) in range(6, 10),
          f"peak@{np.argmax(c)}/16")
    check("カーブは0-1に収まる", c.min() >= 0 and c.max() <= 1)
    c2 = make_curve("0.0,1.0", 10)
    check("数値指定のカーブが補間される",
          c2[0] < 0.01 and c2[-1] > 0.99)

    # 調性の制約: Cメジャー指定でスケール外の音が禁止されるか
    st = MusicSteerer(key=0, is_minor=False, scale_strength=1.0, total_bars=8)
    logits = torch.zeros(1, VOCAB_SIZE)
    out = st(logits, torch.tensor([[BOS]]), 0)
    cs = out[0, PITCH_IDS[61]].item()   # C# = スケール外
    c_ = out[0, PITCH_IDS[60]].item()   # C  = スケール内
    check("スケール外の音が禁止される", cs == float("-inf") and np.isfinite(c_),
          f"C#={cs} C={c_}")
    kept = [i for i, kid in enumerate(KEY_IDS)
            if np.isfinite(out[0, kid].item())]
    check("KEYトークンが指定値に固定される", kept == [0], f"許可={kept}")

    # 小節カウントが進むか
    st2 = MusicSteerer(key=0, total_bars=8)
    seq = torch.tensor([[BOS, BAR_ID, BAR_ID]])
    st2(torch.zeros(1, VOCAB_SIZE), seq, 0)
    check("小節数を数えている", st2.bar == 2, f"bar={st2.bar}")


def test_batching_on_device():
    """
    学習バッチがアクセラレータ上で壊れないことを確認する.

    実際にあった事故: 非連続なnumpyビューから作ったテンソルを
    .to("mps") するとGPU側で中身が壊れ、xに答えyが混入していた。
    結果、モデルは入力をコピーするだけで100%正解でき、lossは下がるのに
    まったく作曲できない、という状態に3時間半気づけなかった。
    CPUだけで検査すると再現しないため、必ず実デバイス上で確認する。
    """
    print("\n[バッチ生成]")
    from train import assert_batch_is_sane, make_batch_sampler

    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")

    data = np.random.randint(1, VOCAB_SIZE, size=20000).astype(np.int16)
    ref = None
    for dev in devices:
        get = make_batch_sampler(data, 128, 4, dev, seed=0)
        x, y = get()
        try:
            assert_batch_is_sane(x, y, VOCAB_SIZE)
            ok, why = True, ""
        except RuntimeError as e:
            ok, why = False, str(e)
        check(f"{dev}: バッチが壊れていない", ok, why)
        check(f"{dev}: 全トークンが語彙内",
              bool(((x >= 1) & (x < VOCAB_SIZE)).all()))
        cpu_x = x.cpu()
        if ref is None:
            ref = cpu_x
        else:
            check(f"{dev}: CPUと同じ内容が転送される", torch.equal(ref, cpu_x))


def test_gm():
    """GMマルチトラック: 楽器・ドラムが往復で保たれるか, 編成固定が効くか."""
    print("\n[GMマルチトラック]")
    import pretty_midi
    from src.tokenizer_gm import (
        VOCAB_SIZE as GM_VOCAB, BAR_ID as GM_BAR, BOS as GM_BOS,
        DRUM_PROGRAM, INST_IDS, decode_tokens as gm_decode,
        encode_midi as gm_encode, summary as gm_summary,
    )
    from src.steering_gm import GMSteerer, parse_instruments

    check("GM語彙が構築できる", GM_VOCAB > 300, f"vocab={GM_VOCAB}")
    check("編成プリセットが解決できる",
          parse_instruments("band") == [0, 30, 33, 128])
    check("楽器名でも指定できる",
          parse_instruments("piano,bass,drums") == [0, 32, 128])

    with tempfile.TemporaryDirectory() as d:
        # 3パート (ピアノ / ベース / ドラム) のMIDIを作る
        pm = pretty_midi.PrettyMIDI(initial_tempo=120)
        for prog, is_drum, pitches in ((0, False, [60, 64, 67]),
                                       (33, False, [36, 38]),
                                       (0, True, [36, 42])):
            inst = pretty_midi.Instrument(program=prog, is_drum=is_drum)
            t = 0.0
            for _ in range(16):
                for p in pitches:
                    inst.notes.append(pretty_midi.Note(90, p, t, t + 0.25))
                t += 0.25
            pm.instruments.append(inst)
        src = os.path.join(d, "gm.mid")
        pm.write(src)

        ids = gm_encode(src, max_tracks=5)
        check("GM MIDIをトークン化できる", len(ids) > 64, f"{len(ids)}トークン")
        n, b, progs = gm_summary(ids)
        check("3パートが保たれる", len(progs) == 3, f"progs={progs}")
        check("ドラムが残る", DRUM_PROGRAM in progs)

        out = gm_decode(ids, os.path.join(d, "out.mid"), bpm=120)
        back = pretty_midi.PrettyMIDI(out)
        check("マルチトラックMIDIに戻せる", len(back.instruments) == 3,
              f"{len(back.instruments)}パート")
        check("ドラムフラグが復元される",
              any(i.is_drum for i in back.instruments))
        check("program番号が復元される",
              {i.program for i in back.instruments if not i.is_drum} == {0, 33})
        a = sum(len(i.notes) for i in pm.instruments)
        bb = sum(len(i.notes) for i in back.instruments)
        check("往復で音数が保たれる", abs(a - bb) <= max(2, a * 0.05),
              f"{a} -> {bb}")

    # 編成固定: 指定外の楽器トークンが禁止されるか
    st = GMSteerer(key=0, instruments=[0, 128], total_bars=8)
    lg = torch.zeros(1, GM_VOCAB)
    out = st(lg, torch.tensor([[GM_BOS]]), 0)
    allowed = [i for i, t in enumerate(INST_IDS)
               if np.isfinite(out[0, t].item())]
    check("編成外の楽器が禁止される", allowed == [0, 128], f"許可={allowed}")


def test_no_stuck_notes():
    """
    同じ音高の重なりを残さないこと.

    重なったままMIDIにすると note_on/note_off の対応が崩れ、音源側で
    音が止まらなくなる。実際に2.3秒の曲が14時間分レンダリングされ、
    8.8GBのWAVでディスクを使い切った。
    """
    print("\n[重複ノート]")
    import pretty_midi
    from src.tokenizer_gm import merge_overlaps

    N = pretty_midi.Note
    merged = merge_overlaps([N(80, 60, 0.0, 1.0), N(90, 60, 0.5, 1.5),
                             N(70, 64, 0.0, 0.5), N(80, 60, 2.0, 2.5)])
    check("重なる同音を1つにまとめる", len(merged) == 3, f"{len(merged)}音")
    check("重なりを統合して長さを伸ばす",
          any(n.pitch == 60 and abs(n.end - 1.5) < 1e-6 for n in merged))
    check("離れた同音は分けたまま",
          sum(1 for n in merged if n.pitch == 60) == 2)

    def overlapping(pm):
        for inst in pm.instruments:
            seen = {}
            for n in sorted(inst.notes, key=lambda x: x.start):
                if n.pitch in seen and n.start < seen[n.pitch] - 1e-6:
                    return True
                seen[n.pitch] = max(seen.get(n.pitch, 0), n.end)
        return False

    # 同じ拍に同じ音高を何度も出すトークン列を復元しても重なりが残らない
    from src.tokenizer_gm import (BOS as G_BOS, BAR_ID as G_BAR, INST_IDS,
                                  POS_IDS as G_POS, PITCH_IDS as G_PITCH,
                                  DUR_IDS as G_DUR, VEL_IDS as G_VEL,
                                  decode_tokens as g_decode)
    ids = [G_BOS, G_BAR, INST_IDS[0]]
    for _ in range(6):
        ids += [G_POS[0], G_PITCH[60], G_DUR[7], G_VEL[5]]
    with tempfile.TemporaryDirectory() as d:
        out = g_decode(ids, os.path.join(d, "dup.mid"), bpm=120)
        pm = pretty_midi.PrettyMIDI(out)
        check("復元したMIDIに重なりが残らない", not overlapping(pm))
        check("音が消えてしまわない",
              sum(len(i.notes) for i in pm.instruments) >= 1)


def _run_fake_gm_model(st, steps=3000):
    """
    文法どおりに進むだけの素朴なモデルを回して、出てきた楽器を数える.

    このモデルは INST_33 (ベース) ばかり弾きたがるように仕込んである。
    ステアリングが何もしなければベース1本の曲になる。
    """
    from src.tokenizer_gm import (
        BAR_ID as B, BOS as GB, DUR_IDS as D, EOS as GE, INST_IDS as I,
        KEY_IDS as K, MODE_IDS as M, DENS_IDS as DN, REG_IDS as R,
        PITCH_IDS as P, POS_IDS as PS, VEL_IDS as V, VOCAB_SIZE as VS,
    )
    base = torch.full((1, VS), -1e4)
    base[0, PS[0]] = 6.0
    base[0, P[60]] = 5.0
    base[0, D[0]] = 5.0
    base[0, V[4]] = 5.0
    base[0, B] = 6.5              # 1パート弾いたらすぐ小節を閉じたがる
    base[0, I[33]] = 10.0         # 楽器を選ぶならベース
    base[0, I[0]] = 1.0
    base[0, I[128]] = 1.0

    inst_set, pos_set = set(I), set(PS)
    pitch_set, dur_set, vel_set = set(P), set(D), set(V)

    def allowed(last):
        if last == B:
            return inst_set
        if last in inst_set:
            return pos_set
        if last in pos_set:
            return pitch_set
        if last in pitch_set:
            return dur_set
        if last in dur_set:
            return vel_set
        if last in vel_set:
            return inst_set | pos_set | {B}
        return {B}

    seq = [GB, K[0], M[0], DN[1], R[1]]
    for t in seq:
        st.observe(t)
    st._primed = True
    idx = torch.tensor([seq], dtype=torch.long)

    for i in range(steps):
        out = st(base.clone(), idx, i)
        ok = allowed(seq[-1])
        mask = torch.full_like(out, -float("inf"))
        ids = torch.tensor(sorted(ok), dtype=torch.long)
        mask[0, ids] = 0.0
        tok = int(torch.argmax(out + mask).item())
        seq.append(tok)
        st.observe(tok)
        idx = torch.tensor([seq], dtype=torch.long)
        if tok == GE or st.bar >= st.total_bars:
            break
    return seq


def test_ensemble_lock():
    """宣言した編成が「全部鳴る」ことまで保証されるか."""
    print("\n[編成の保証]")
    from src.steering_gm import GMSteerer
    from src.tokenizer_gm import DRUM_PROGRAM

    palette = [0, 33, DRUM_PROGRAM]

    # 保証を切ると、偏ったモデルはベース1本しか出さない (直す前の挙動)
    off = GMSteerer(key=0, instruments=palette, total_bars=16,
                    ensemble_period=0, scale_strength=0.0,
                    dynamics=0.0, structure_strength=0.0)
    _run_fake_gm_model(off)
    check("保証を切ると編成が守られない", off.used == {33},
          f"使われた楽器={sorted(off.used)}")

    on = GMSteerer(key=0, instruments=palette, total_bars=16,
                   ensemble_period=4,
                   scale_strength=0.0, dynamics=0.0, structure_strength=0.0)
    seq = _run_fake_gm_model(on)
    check("宣言した楽器がすべて登場する", on.used == set(palette),
          f"使われた楽器={sorted(on.used)}")

    # 一度出て終わりではなく、区間ごとに鳴り続けること
    from src.tokenizer_gm import ID2TOK as _ID2TOK
    per_sect, bar = {}, -1
    for t in seq:
        nm = _ID2TOK.get(t, "")
        if nm == "BAR":
            bar += 1
        elif nm == "INST_DRUM":
            per_sect.setdefault(bar // 4, set()).add(DRUM_PROGRAM)
        elif nm.startswith("INST_"):
            per_sect.setdefault(bar // 4, set()).add(int(nm[5:]))
    full = [k for k, v in per_sect.items() if v == set(palette)]
    check("各区間で編成がそろう", len(full) >= 3,
          f"そろった区間={len(full)}/{len(per_sect)}")

    # 小節内の並び順 (prog昇順・ドラム最後) と、同じ楽器の二度出しを確認
    from src.tokenizer_gm import BAR_ID as B, ID2TOK
    order_ok, dup_ok = True, True
    cur = []
    for t in seq + [B]:
        s = ID2TOK.get(t, "")
        if s == "BAR":
            if cur != sorted(cur):
                order_ok = False
            if len(cur) != len(set(cur)):
                dup_ok = False
            cur = []
        elif s == "INST_DRUM":
            cur.append(DRUM_PROGRAM)
        elif s.startswith("INST_"):
            cur.append(int(s[5:]))
    check("小節内の楽器がprog昇順に並ぶ", order_ok)
    check("同じ楽器が1小節に二度出ない", dup_ok)


def test_infill():
    """パート差し替え: 他のパートが1音も変わらないこと."""
    print("\n[パート差し替え]")
    from src.infill import build_song, drop_track, parse_song, replace_track
    from src.tokenizer_gm import (
        BAR_ID as B, BOS as GB, DUR_IDS as D, EOS as GE, INST_IDS as I,
        KEY_IDS as K, MODE_IDS as M, DENS_IDS as DN, REG_IDS as R,
        PITCH_IDS as P, POS_IDS as PS, VEL_IDS as V, DRUM_PROGRAM,
    )

    def track(prog, pitches, base=0):
        out = [I[prog if prog < DRUM_PROGRAM else 128]]
        for j, pit in enumerate(pitches):
            out += [PS[base + j * 2], P[pit], D[3], V[4]]
        return out

    ids = [GB, K[0], M[0], DN[1], R[1]]
    for bar in range(4):
        ids.append(B)
        ids += track(0, [60, 64, 67])
        ids += track(33, [36, 43])
        ids += track(DRUM_PROGRAM, [36, 38, 42])
    ids.append(GE)

    head, bars = parse_song(ids)
    check("小節に分解できる", len(bars) == 4, f"{len(bars)}小節")
    check("小節ごとに3パート取れる",
          all(set(b["tracks"]) == {0, 33, DRUM_PROGRAM} for b in bars))
    check("分解して組み直すと元に戻る", build_song(head, bars) == ids)
    check("制御トークンが小節に付いて残る", bars[0]["ctrl"] == [K[0], M[0], DN[1], R[1]])

    removed = drop_track(ids, 33)
    check("パートを取り除ける",
          all(33 not in b["tracks"] for b in parse_song(removed)[1]))
    check("取り除いても他のパートは残る",
          all(set(b["tracks"]) == {0, DRUM_PROGRAM} for b in parse_song(removed)[1]))

    # 小さなモデルで実際に差し替えてみる (中身の良し悪しではなく、
    # 他のパートが1音も変わらないことを見る)
    from src.model import GPT, GPTConfig
    from src.tokenizer_gm import VOCAB_SIZE as GM_VOCAB
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=GM_VOCAB, block_size=256, n_layer=2,
                      n_head=2, n_embd=64, dropout=0.0))
    out = replace_track(m, ids, 33, key=0, is_minor=False, temperature=1.0,
                        top_k=20, scale_strength=1.0)
    check("差し替えた列が返る", out is not None and len(out) > 10)

    a, b2 = parse_song(ids)[1], parse_song(out)[1]
    check("小節数が変わらない", len(a) == len(b2), f"{len(a)} -> {len(b2)}")
    same = all(a[i]["tracks"].get(p) == b2[i]["tracks"].get(p)
               for i in range(len(a)) for p in (0, DRUM_PROGRAM))
    check("他のパートが1音も変わらない", same)
    changed = any(a[i]["tracks"].get(33) != b2[i]["tracks"].get(33)
                  for i in range(len(a)))
    check("対象のパートは書き換わる", changed)

    # 生成されたパートが文法を守っているか。
    # DUR と VEL は変化したときだけ置かれるので、音のあとは
    # 長さ・強さ・次の音のどれが来てもよい。
    allowed = {"START": {"POS"},
               "POS": {"PITCH"},
               "PITCH": {"DUR", "VEL", "POS", "PITCH"},
               "DUR": {"VEL", "POS", "PITCH"},
               "VEL": {"POS", "PITCH"}}
    ok_order, ok_pos = True, True
    for bar in b2:
        body = bar["tracks"].get(33, [])
        prev, last = "START", -1
        for t in body:
            kind = ("POS" if t in set(PS) else "PITCH" if t in set(P)
                    else "DUR" if t in set(D) else "VEL" if t in set(V)
                    else "?")
            if kind not in allowed[prev]:
                ok_order = False
            if kind == "POS":
                if PS.index(t) <= last:
                    ok_pos = False
                last = PS.index(t)
            prev = kind
        if body and prev == "POS":
            ok_order = False       # POSだけ置いて音が来ていない
    check("トークンの並びの規則を守る", ok_order)
    check("POSが小節内で単調増加する", ok_pos)


def test_compact_tokens():
    """DUR/VELの省略: 短くなること、そして音が変わらないこと."""
    print("\n[トークンの圧縮]")
    import pretty_midi
    from src.tokenizer_gm import (
        DUR_IDS, VEL_IDS, decode_tokens as gm_decode,
        encode_midi as gm_encode, summary as gm_summary,
    )

    with tempfile.TemporaryDirectory() as d:
        # 長さも強さも一定のパート (省略が最大に効く) と、
        # 音ごとに変わるパート (省略が効かない) を両方入れる
        pm = pretty_midi.PrettyMIDI(initial_tempo=120)
        flat = pretty_midi.Instrument(program=33)
        t = 0.0
        for i in range(48):
            flat.notes.append(pretty_midi.Note(90, 36 + (i % 3), t, t + 0.25))
            t += 0.25
        vary = pretty_midi.Instrument(program=0)
        t = 0.0
        for i in range(48):
            vary.notes.append(pretty_midi.Note(
                40 + (i % 8) * 10, 60 + (i % 5), t, t + 0.25 * (1 + i % 4)))
            t += 0.25
        pm.instruments += [flat, vary]
        src = os.path.join(d, "c.mid")
        pm.write(src)

        ids = gm_encode(src, max_tracks=4)
        n, bars, progs = gm_summary(ids)
        n_dur = sum(1 for t_ in ids if t_ in set(DUR_IDS))
        n_vel = sum(1 for t_ in ids if t_ in set(VEL_IDS))
        check("DURが音数より少ない (省略が効いている)", n_dur < n,
              f"{n_dur}個 / {n}音")
        check("VELが音数より少ない", n_vel < n, f"{n_vel}個 / {n}音")
        check("省略しなければ4トークン/音のはずが短い", len(ids) < n * 4,
              f"{len(ids)}トークン / {n}音")

        out = gm_decode(ids, os.path.join(d, "c_out.mid"), bpm=120)
        back = pretty_midi.PrettyMIDI(out)
        a = {(i.program, i.is_drum): sorted(
                (round(x.start, 4), x.pitch, round(x.end - x.start, 4))
                for x in i.notes) for i in pm.instruments}
        b = {(i.program, i.is_drum): sorted(
                (round(x.start, 4), x.pitch, round(x.end - x.start, 4))
                for x in i.notes) for i in back.instruments}
        check("往復でパート構成が保たれる", set(a) == set(b),
              f"{sorted(a)} -> {sorted(b)}")
        same = all(len(a[k]) == len(b[k]) for k in a if k in b)
        check("往復で音数が保たれる", same,
              f"{[len(v) for v in a.values()]} -> {[len(v) for v in b.values()]}")
        # 長さが引き継がれているか (省略した音が既定値1に潰れていないこと)
        durs = {round(x.end - x.start, 3) for i in back.instruments
                for x in i.notes}
        check("音の長さが1種類に潰れていない", len(durs) > 1, f"{sorted(durs)}")


def test_dedup():
    print("\n[重複除去と漏れのない分割]")
    from src.dedup import (WINDOW, dedup_and_group, fingerprints,
                           split_groups, split_songs, title_key)
    rng = np.random.default_rng(0)

    def song(bars=40):
        out = [1]
        for _ in range(bars):
            out += [3] + list(rng.integers(10, 300, size=60))
        return np.array(out, dtype=np.int16)

    base = [song() for _ in range(40)]
    copy = base[0].copy()
    copy[-300:] = rng.integers(10, 300, size=300)       # 終わりだけ違う写し
    partly = np.concatenate([base[1][:900], song()[1:]])  # 一部だけ共有
    songs = base + [copy, partly]
    prints = [fingerprints(s, 3) for s in songs]
    keys = [f"k{i}" for i in range(len(songs))]
    keys[3] = keys[2]                                   # 同じ曲名の別版
    keep, groups = dedup_and_group(prints, keys)
    check("ほぼ同じ曲は1つだけ残る", int(keep[[0, 40]].sum()) == 1)
    check("別の曲は消えない", bool(keep[1:40].all() and keep[41]),
          f"{int(keep.sum())}/{len(songs)}")
    check("一部を共有する曲は同じグループ", groups[1] == groups[41])
    check("同じ曲名の別版は同じグループ", groups[2] == groups[3])
    check("無関係な曲は別グループ", len(set(groups[4:40])) == 36)
    ok = True
    for seed in range(20):
        v = split_groups(groups, 0.2, seed)
        ok &= not (set(groups[v]) & set(groups[~v])) and 0 < v.sum() < len(v)
    check("グループが学習と検証に割れない", bool(ok))
    back = split_songs(np.concatenate(songs), 1)
    check("連結した列を曲ごとに戻せる", len(back) == len(songs) and
          all(np.array_equal(x, y) for x, y in zip(back, songs)))
    check("短すぎる曲でも落ちない",
          fingerprints(np.full(WINDOW - 1, 3, np.int16), 3).size == 0)
    check("曲名の鍵が版番号を無視する",
          title_key("a/Song.2.mid") == title_key("a/Song.mid"))


def test_no_repeated_notes():
    print("\n[12] 同じ位置で同じ音を繰り返さない")
    import torch
    from src.steering_gm import GMSteerer, DRUM_PROGRAM
    from src.tokenizer_gm import (BAR_ID, BOS, INST_IDS, PITCH_IDS, POS_IDS,
                                  VOCAB_SIZE)
    st = GMSteerer(key=0, instruments=[0, DRUM_PROGRAM], total_bars=8,
                   structure_strength=1.0, structure_period=1)

    def blocked(tok, *history):
        """history まで進めた状態で、tok が選べなくなっているか."""
        for t in history:
            st.observe(t)
        return bool(st(torch.zeros(1, VOCAB_SIZE), None, 0)[0, tok]
                    == -float("inf"))
    st._primed = True
    c, e = PITCH_IDS[60], PITCH_IDS[64]
    check("最初の1音は選べる", not blocked(c, BOS, BAR_ID, INST_IDS[0], POS_IDS[0]))
    check("同じ位置の同じ音は選べない", blocked(c, c))
    check("同じ位置の別の音は選べる (和音)", not blocked(e))
    check("次の位置では同じ音を選べる", not blocked(c, POS_IDS[4]))
    check("別の楽器なら同じ音を選べる",
          not blocked(c, c, INST_IDS[DRUM_PROGRAM], POS_IDS[4]))
    check("前の小節と同じ音は選べる", not blocked(c, BAR_ID, INST_IDS[0], POS_IDS[0]))


def test_form():
    print("\n[13] 曲の構成 (Aメロ・サビ)")
    import torch
    from src.form import (SongBuilder, add_crash, closing_bar, lift_gap,
                          note_rate, parse_form, section_palette)
    from src.infill import parse_song
    from src.model import GPT, GPTConfig
    from src.tokenizer_gm import (DRUM_PROGRAM, DUR_IDS, PITCH_IDS, POS_IDS,
                                  VEL_IDS, VOCAB_SIZE, decode_tokens)
    check("構成表が読める", parse_form("I4 A8,C") == [("I", 4), ("A", 8), ("C", 8)])
    bad = 0
    for spec in ("", "A0", "8A", "A99", "サビ"):
        try:
            parse_form(spec)
        except ValueError:
            bad += 1
    check("おかしな構成はエラーになる", bad == 5, f"{bad}/5")
    band = [0, 30, 33, DRUM_PROGRAM]
    check("Aメロは伴奏を1つ休ませる", section_palette(band, "A") == [0, 33, 128])
    check("サビは全員そろう", section_palette(band, "C") == band)
    end = closing_bar({"ctrl": [], "tracks": {
        0: [POS_IDS[3], PITCH_IDS[62], PITCH_IDS[65]], 33: [POS_IDS[0], PITCH_IDS[38]],
        5: []}}, 0, False)["tracks"]
    pcs = {p: {PITCH_IDS.index(t) % 12 for t in b if t in PITCH_IDS}
           for p, b in end.items()}
    check("最後は主和音で終わる", pcs[0] <= {0, 4, 7} and pcs[33] == {0}
          and 5 not in pcs)

    def bar(k, pitch=60):
        return {"ctrl": [], "tracks": {0: [POS_IDS[0]] + [PITCH_IDS[pitch + i]
                                                          for i in range(k)]}}
    verse = [bar(10)] * 4
    gaps = [lift_gap([bar(k)] * 4, verse)[0] for k in (5, 10, 14, 30)]
    check("薄いサビと厚すぎるサビを見分ける",
          gaps[0] > gaps[1] > 0 == gaps[2] < gaps[3], f"{np.round(gaps, 2)}")
    check("Bメロより薄いサビも見分ける",
          lift_gap([bar(14)] * 4, verse, [bar(20)] * 4)[1] == -1
          and lift_gap([bar(22)] * 4, verse, [bar(20)] * 4) == (0.0, 0))
    check("低く沈んだサビを見分ける", lift_gap([bar(14, 40)] * 4, verse)[0] > 0)
    drum = {"ctrl": [], "tracks": {DRUM_PROGRAM: [
        POS_IDS[0], PITCH_IDS[36], DUR_IDS[0], VEL_IDS[6], POS_IDS[4], PITCH_IDS[38]]}}
    hit = add_crash(drum)["tracks"][DRUM_PROGRAM]
    check("サビの頭にクラッシュが入る (二重には入らない)",
          hit == [POS_IDS[0], PITCH_IDS[36], DUR_IDS[0], VEL_IDS[6], PITCH_IDS[49],
                  POS_IDS[4], PITCH_IDS[38]]
          and add_crash({"ctrl": [], "tracks": {DRUM_PROGRAM: hit}})["tracks"]
          == {DRUM_PROGRAM: hit} and len(drum["tracks"][DRUM_PROGRAM]) == 6)

    class Fake(SongBuilder):
        pushes = []
        def write(self, n, energy, palette, fresh, before, density=3, push=1.0):
            self.pushes.append(push)
            return [bar(int(6 * push))] * n
    f = Fake(None, [0])
    got = f.write_chorus(4, 1.0, [0], [], verse)
    check("薄いサビは効きを強めて書き直す", f.pushes == [1.0, 1.5, 2.0, 2.5]
          and note_rate(got) == 15, f"{f.pushes} → {note_rate(got):.0f}音")

    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=VOCAB_SIZE, block_size=256, n_layer=1,
                      n_head=2, n_embd=32, dropout=0.0))
    form = parse_form("I2 A4 C4 A4 C4 O2")
    ids, plan = SongBuilder(m, band, key=0,
                            sampling=dict(temperature=1.0)).build(form)
    bars = [b["tracks"] for b in parse_song(ids)[1]]
    check("小節数が構成どおり", len(bars) == 20, f"{len(bars)}小節")
    check("Aメロが戻ってくる (つなぎの1小節以外)", bars[2:5] == bars[10:13])
    check("サビが戻ってくる", [{p: [t for t in v if t in PITCH_IDS]
                          for p, v in b.items()} for b in bars[6:9]]
          == [{p: [t for t in v if t in PITCH_IDS]
               for p, v in b.items()} for b in bars[14:17]])
    check("休む楽器はAメロで鳴らない", all(30 not in b for b in bars[2:6]))
    check("区間の一覧が正しい", [(x["label"], x["start"], x["returned"]) for x in plan]
          == [("I", 0, False), ("A", 2, False), ("C", 6, False),
              ("A", 10, True), ("C", 14, True), ("O", 18, False)])
    with tempfile.TemporaryDirectory() as d:
        check("MIDIに書き出せる", decode_tokens(ids, os.path.join(d, "f.mid")))


def test_transpose():
    print("\n[14] 移調による水増し")
    from src.augment import LOOKBACK, transpose_windows
    from src.tokenizer_gm import (BAR_ID, BOS, DENS_IDS, DRUM_PROGRAM, INST_IDS,
                                  KEY_IDS, MODE_IDS, PITCH_IDS, POS_IDS, REG_IDS)
    from train import make_batch_sampler
    rng = np.random.default_rng(0)

    def song(k, hi=80):
        """k 半音ずらした同じ曲を作る (ドラムはそのまま)."""
        g, out = np.random.default_rng(1), [BOS]
        for bar in range(60):
            if bar % 8 == 0:
                out += [KEY_IDS[(9 + k) % 12], MODE_IDS[0], DENS_IDS[3], REG_IDS[2]]
            out.append(BAR_ID)
            for p in (0, 33, DRUM_PROGRAM):
                out.append(INST_IDS[p])
                for q in range(0, 16, 4):
                    note = int(g.integers(36, hi))
                    out += [POS_IDS[q],
                            PITCH_IDS[note + (0 if p == DRUM_PROGRAM else k)]]
        return np.array(out, dtype=np.int64)
    base = song(0)
    L, bad = 200, 0
    for k in (-3, -1, 0, 2, 3):
        want = song(k)
        for i in rng.integers(LOOKBACK, len(base) - L, size=8):
            got = transpose_windows(base[None, i - LOOKBACK:i + L], np.array([k]))
            bad += not np.array_equal(got[0], want[i:i + L])
    check("初めから移調した曲と完全に一致する", bad == 0, f"不一致 {bad}/40")
    high = song(0, hi=81)
    high[high == PITCH_IDS[80]] = PITCH_IDS[127]
    w = high[None, 100:100 + LOOKBACK + L]
    check("音域をはみ出す窓は元のまま",
          np.array_equal(transpose_windows(w, np.array([3]))[0], w[0, LOOKBACK:]))
    a = make_batch_sampler(base.astype(np.int16), 64, 4, "cpu", 3, transpose=3)
    x, y = a()
    check("x と y が1つずれている", torch.equal(x[:, 1:], y[:, :-1]))


def main():
    print("=" * 56)
    print("midi-music-ai セルフテスト")
    print("=" * 56)
    test_synth()
    test_tokenizer()
    test_model()
    test_steering()
    test_batching_on_device()
    test_gm()
    test_no_stuck_notes()
    test_ensemble_lock()
    test_infill()
    test_compact_tokens()
    test_dedup()
    test_no_repeated_notes()
    test_form()
    test_transpose()
    print("\n" + "=" * 56)
    print(f"結果: {len(PASS)} 成功 / {len(FAIL)} 失敗")
    if FAIL:
        for f in FAIL:
            print(f"  ✗ {f}")
        sys.exit(1)
    print("すべて成功しました。")


if __name__ == "__main__":
    main()
