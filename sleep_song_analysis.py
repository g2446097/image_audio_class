# -*- coding: utf-8 -*-
"""
眠れる曲と眠れない曲の周波数比較

使い方（Google Colaboratory想定）
1. このファイルと同じ場所に audio_sleep フォルダを作り、曲の音源ファイル（wav / mp3 / m4a）を入れる。
2. 下の SONGS の file を実際のファイル名に合わせる。
   start_sec は解析を始める秒数。サビの頭に合わせると比較しやすい。
   None にすると曲の真ん中から30秒を取り出す。
3. 実行すると、数値の表（sleep_song_results.csv）と図（PNG）が保存される。

比べる条件をそろえるため、全曲で
- サンプリング周波数 22050 Hz、モノラル
- 解析区間 30秒
- 音量（RMS）をそろえる
という条件に統一している。
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile

# 日本語フォントが無い環境でも図が崩れないよう、既定のままにする
plt.rcParams["axes.unicode_minus"] = False

SR = 22050          # サンプリング周波数（全曲共通）
DURATION = 30.0     # 解析区間の長さ（秒、全曲共通）
AUDIO_DIR = "audio_sleep"

# group: sleep = 眠れそう / awake = 眠れなさそう
SONGS = [
    {"group": "sleep", "title": "瞳をとじて", "artist": "平井堅",
     "file": "hitomi_wo_tojite.wav", "start_sec": None},
    {"group": "sleep", "title": "結び", "artist": "Ayumu Imazu",
     "file": "musubi.wav", "start_sec": None},
    {"group": "sleep", "title": "HAPPY BIRTHDAY", "artist": "back number",
     "file": "happy_birthday.wav", "start_sec": None},
    {"group": "sleep", "title": "ビリミリオン", "artist": "優里",
     "file": "birimirion.wav", "start_sec": None},
    {"group": "sleep", "title": "Reason", "artist": "ゆず",
     "file": "reason.wav", "start_sec": None},
    {"group": "awake", "title": "V.I.P", "artist": "シド",
     "file": "vip.wav", "start_sec": None},
    {"group": "awake", "title": "カワキヲアメク", "artist": "美波",
     "file": "kawaki_wo_ameku.wav", "start_sec": None},
    {"group": "awake", "title": "sister's noise", "artist": "fripSide",
     "file": "sisters_noise.wav", "start_sec": None},
    {"group": "awake", "title": "夢幻", "artist": "MY FIRST STORY, HYDE",
     "file": "mugen.wav", "start_sec": None},
    {"group": "awake", "title": "POP STAR", "artist": "平井堅",
     "file": "pop_star.wav", "start_sec": None},
]


def load_audio(path, sr=SR):
    """音源をモノラル・指定サンプリング周波数で読み込む。"""
    try:
        import librosa
        y, _ = librosa.load(path, sr=sr, mono=True)
        return y.astype(np.float64)
    except ImportError:
        pass

    # librosa が無い環境では WAV のみ対応
    if not path.lower().endswith(".wav"):
        raise RuntimeError("mp3/m4a の読み込みには librosa が必要です: " + path)
    file_sr, data = wavfile.read(path)
    if data.ndim > 1:                      # ステレオ → モノラル
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):   # 整数 → -1〜1 に変換
        data = data.astype(np.float64) / np.iinfo(data.dtype).max
    else:
        data = data.astype(np.float64)
    if file_sr != sr:                      # サンプリング周波数をそろえる
        gcd = np.gcd(file_sr, sr)
        data = signal.resample_poly(data, sr // gcd, file_sr // gcd)
    return data


def take_segment(y, sr, start_sec, duration=DURATION):
    """解析区間を取り出す。start_sec が None なら真ん中から。"""
    n = int(duration * sr)
    if len(y) <= n:
        return y, 0.0
    if start_sec is None:
        start = (len(y) - n) // 2
    else:
        start = min(int(start_sec * sr), len(y) - n)
    return y[start:start + n], start / sr


def band_ratio(freqs, power, low, high):
    """全パワーに対する、指定した周波数帯のパワーの割合。"""
    mask = (freqs >= low) & (freqs < high)
    total = power.sum()
    return float(power[mask].sum() / total) if total > 0 else 0.0


def analyze_song(song, audio_dir=AUDIO_DIR):
    path = os.path.join(audio_dir, song["file"])
    y = load_audio(path)
    y, used_start = take_segment(y, SR, song["start_sec"])

    rms_before = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
    if rms_before > 0:                     # 音量をそろえる
        y = y / rms_before * 0.1

    # STFT（フレーム分割＋Hann窓＋FFT）
    freqs, times, zxx = signal.stft(
        y, fs=SR, window="hann", nperseg=2048, noverlap=1536)
    mag = np.abs(zxx)
    power = mag ** 2
    avg_power = power.mean(axis=1)         # 時間方向に平均したスペクトル

    # フレームごとの指標
    mag_sum = mag.sum(axis=0)
    mag_sum[mag_sum == 0] = 1e-12
    centroid = (freqs[:, None] * mag).sum(axis=0) / mag_sum

    cum_power = np.cumsum(power, axis=0)
    rolloff_idx = (cum_power >= 0.85 * cum_power[-1]).argmax(axis=0)
    rolloff = freqs[rolloff_idx]

    flatness = np.exp(np.log(mag + 1e-12).mean(axis=0)) / (mag.mean(axis=0) + 1e-12)
    frame_rms = np.sqrt((power).mean(axis=0))
    zcr = float(np.mean(np.abs(np.diff(np.sign(y))) > 0)) if len(y) > 1 else 0.0

    result = {
        "group": song["group"],
        "title": song["title"],
        "artist": song["artist"],
        "start_sec_used": round(used_start, 1),
        "rms_before_normalize": rms_before,
        # 周波数帯ごとのパワー割合
        "ratio_low_0_250Hz": band_ratio(freqs, avg_power, 0, 250),
        "ratio_mid_250_2000Hz": band_ratio(freqs, avg_power, 250, 2000),
        "ratio_high_2000_6000Hz": band_ratio(freqs, avg_power, 2000, 6000),
        "ratio_veryhigh_6000Hz_over": band_ratio(freqs, avg_power, 6000, SR / 2),
        "ratio_high_4000Hz_over": band_ratio(freqs, avg_power, 4000, SR / 2),
        # 音の明るさ・広がり
        "spectral_centroid_mean_Hz": float(np.mean(centroid)),
        "spectral_centroid_std_Hz": float(np.std(centroid)),
        "rolloff85_mean_Hz": float(np.mean(rolloff)),
        "spectral_flatness_mean": float(np.mean(flatness)),
        # 音量の変化・波形の細かさ
        "frame_rms_std": float(np.std(frame_rms)),
        "zero_crossing_rate": zcr,
    }
    return result, freqs, avg_power, (freqs, times, mag)


def plot_average_spectra(results, spectra, out="average_spectra.png"):
    """グループごとの平均スペクトル（個々の曲は薄い線）。"""
    plt.figure(figsize=(10, 5))
    colors = {"sleep": "tab:blue", "awake": "tab:red"}
    labels = {"sleep": "sleep (mean)", "awake": "awake (mean)"}
    for group in ["sleep", "awake"]:
        curves = []
        for res, (freqs, avg_power) in zip(results, spectra):
            if res["group"] != group:
                continue
            db = 10 * np.log10(avg_power / avg_power.max() + 1e-12)
            curves.append(db)
            plt.semilogx(freqs[1:], db[1:], color=colors[group], alpha=0.25)
        if curves:
            plt.semilogx(freqs[1:], np.mean(curves, axis=0)[1:],
                         color=colors[group], linewidth=2.5, label=labels[group])
    plt.xlim(50, SR / 2)
    plt.ylim(-80, 5)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Power [dB, normalized]")
    plt.title("Average spectrum: sleep vs awake")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


def plot_spectrograms(results, specs, out="spectrograms.png"):
    """全曲のスペクトログラムを並べる。"""
    n = len(results)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows), squeeze=False)
    for ax, res, (freqs, times, mag) in zip(axes.ravel(), results, specs):
        db = 20 * np.log10(mag / (mag.max() + 1e-12) + 1e-12)
        ax.pcolormesh(times, freqs, db, shading="auto", vmin=-80, vmax=0)
        ax.set_ylim(0, 8000)
        ax.set_title(f"{res['group']}: {res['title']}", fontsize=9)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Frequency [Hz]")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


def plot_group_means(df, out="group_means.png"):
    """主要な指標のグループ平均を棒グラフにする。"""
    cols = ["ratio_high_4000Hz_over", "spectral_centroid_mean_Hz",
            "rolloff85_mean_Hz", "spectral_flatness_mean"]
    means = df.groupby("group")[cols].mean()
    fig, axes = plt.subplots(1, len(cols), figsize=(14, 4))
    for ax, col in zip(axes, cols):
        values = [means.loc[g, col] if g in means.index else 0
                  for g in ["sleep", "awake"]]
        ax.bar(["sleep", "awake"], values, color=["tab:blue", "tab:red"])
        ax.set_title(col, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()


def fetch_previews(audio_dir=AUDIO_DIR):
    """iTunesの30秒プレビュー音源を取得して audio_dir に保存する。

    Spotifyのプレイリストは曲のリストで、音源ファイル自体は取り出せない。
    そのため、同じ曲の30秒プレビューを解析対象にする。
    プレビューの区間は曲ごとに決まっているため、サビとは限らない点が限界になる。
    取得した音源は公開GitHubには上げないこと。
    """
    import requests

    os.makedirs(audio_dir, exist_ok=True)
    for song in SONGS:
        # 保存先は .m4a にそろえる
        song["file"] = os.path.splitext(song["file"])[0] + ".m4a"
        path = os.path.join(audio_dir, song["file"])
        if os.path.exists(path):
            continue
        term = f"{song['artist']} {song['title']}"
        resp = requests.get(
            "https://itunes.apple.com/search",
            params={"term": term, "country": "JP", "media": "music",
                    "entity": "song", "limit": 10},
            timeout=30,
        )
        resp.raise_for_status()
        candidates = [r for r in resp.json().get("results", [])
                      if r.get("previewUrl")]
        if not candidates:
            print(f"プレビューが見つかりません: {song['artist']} / {song['title']}")
            continue
        # 曲名が一致するものを優先する
        chosen = next(
            (r for r in candidates
             if r.get("trackName", "").lower() == song["title"].lower()),
            candidates[0],
        )
        print(f"取得: {chosen.get('artistName')} / {chosen.get('trackName')}")
        audio = requests.get(chosen["previewUrl"], timeout=60)
        audio.raise_for_status()
        with open(path, "wb") as f:
            f.write(audio.content)


def main():
    fetch_previews()
    results, spectra, specs = [], [], []
    for song in SONGS:
        path = os.path.join(AUDIO_DIR, song["file"])
        if not os.path.exists(path):
            print(f"見つかりません（スキップ）: {path}")
            continue
        res, freqs, avg_power, spec = analyze_song(song)
        results.append(res)
        spectra.append((freqs, avg_power))
        specs.append(spec)
        print(f"{res['group']:5s} {res['title']}: "
              f"4kHz以上={res['ratio_high_4000Hz_over']:.3f}, "
              f"重心={res['spectral_centroid_mean_Hz']:.0f}Hz")

    if not results:
        print(f"\n{AUDIO_DIR} フォルダに音源ファイルがありません。")
        print("曲のファイルを入れて、SONGS の file 名を合わせてください。")
        return

    df = pd.DataFrame(results)
    df.to_csv("sleep_song_results.csv", index=False, encoding="utf-8-sig")
    print("\n--- グループ平均 ---")
    print(df.groupby("group").mean(numeric_only=True).round(4).to_string())

    plot_average_spectra(results, spectra)
    plot_spectrograms(results, specs)
    plot_group_means(df)
    print("\n保存しました: sleep_song_results.csv / average_spectra.png / "
          "spectrograms.png / group_means.png")


if __name__ == "__main__":
    main()
