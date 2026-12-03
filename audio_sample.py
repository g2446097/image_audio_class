
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, windows, get_window, freqz
from scipy.linalg import toeplitz, solve
import matplotlib.pyplot as plt
import IPython
import librosa
import librosa.display


def analyze_audio_with_fft(file_path):
    """
    WAVファイルを読み込み、フーリエ変換 (FFT) を実行し、結果をプロットする関数。

    Args:
        file_path (str): 分析したいWAVファイルのパス。
    """
    try:
        # 1. WAVファイルを読み込む
        # rate: サンプリング周波数 (Hz)
        # data: 音声データ (配列)
        rate, data = wavfile.read(file_path)

        # モノラルにする (多チャンネルの場合は最初のチャンネルを使用)
        if data.ndim > 1:
            data = data[:, 0]

        # データの長さ
        N = len(data)
        # 時間軸の作成
        time = np.arange(N) / rate

        # 2. フーリエ変換 (FFT) の実行
        # np.fft.fft は複素数の配列を返す
        fft_result = np.fft.fft(data)

        # 3. 周波数軸の作成
        # np.fft.fftfreq はFFT結果に対応する周波数軸を生成する
        freq = np.fft.fftfreq(N, d=1/rate)

        # 4. プロットの準備
        # FFTの結果は左右対称なので、片側（正の周波数）だけを使用することが一般的
        # n_half: データ点数の半分
        n_half = N // 2

        # 振幅スペクトル（絶対値）を計算し、正規化する（任意）
        # dBスケールでプロットする場合は 20 * log10(abs(fft_result)) などを使う
        amplitude_spectrum = np.abs(fft_result[:n_half]) * 2 / N
        # 周波数軸も半分まで
        freq_half = freq[:n_half]

        # 5. 結果のプロット
        plt.figure(figsize=(12, 6))

        # --- 時間領域のプロット（元の波形）---
        plt.subplot(2, 1, 1)
        plt.plot(time, data)
        plt.title('Time Domain: Original Audio Waveform')
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.grid()

        # --- 周波数領域のプロット（振幅スペクトル）---
        plt.subplot(2, 1, 2)
        plt.plot(freq_half, amplitude_spectrum)
        plt.title('Frequency Domain: Amplitude Spectrum (FFT)')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Amplitude')
        plt.xlim(0, rate / 2) # プロット範囲をナイキスト周波数までに制限
        plt.grid()

        plt.tight_layout()
        plt.show()

        print(f"Sampling Rate: {rate} Hz")
        print(f"Data Points: {N}")

    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
    except Exception as e:
        print(f"An error occurred: {e}")




def analyze_audio_with_stft(file_path, start_time=1.0, window_size_ms=30, overlap_rate=0.5):
    """
    WAVファイルを読み込み、短時間フーリエ変換 (STFT) を実行し、
    スペクトログラムをプロットする関数。

    Args:
        file_path (str): 分析したいWAVファイルのパス。
        window_size_ms (int): フレームの長さ (ミリ秒)。
        overlap_rate (float): フレーム間のオーバーラップ率 (0.0から1.0)。
    """
    try:
        # WAVファイルを読み込む
        # rate: サンプリング周波数 (Hz)
        # data: 音声データ (配列)
        rate, data = wavfile.read(file_path)

        # パラメータの計算
        # フレームの長さ (サンプル数)
        # 例えば、サンプリング周波数 44100Hz で 30ms なら、44100 * 0.03 = 1323 サンプル
        window_length = int(rate * window_size_ms / 1000)

        # オーバーラップ (移動) ステップ (サンプル数)
        # 50%オーバーラップの場合、window_length * (1 - 0.5)
        step_length = int(window_length * (1 - overlap_rate))

        # モノラルにする (多チャンネルの場合は最初のチャンネルを使用)
        if data.ndim > 1:
            data = data[:, 0]

        # データ切り出し
        data = data[int(rate*start_time):int(rate*start_time)+window_length]

        # データの長さ
        N = len(data)
        # 時間軸の作成
        time = np.arange(N) / rate

        # 2. フーリエ変換 (FFT) の実行
        # np.fft.fft は複素数の配列を返す
        fft_result = np.fft.fft(data)

        # 3. 周波数軸の作成
        # np.fft.fftfreq はFFT結果に対応する周波数軸を生成する
        freq = np.fft.fftfreq(N, d=1/rate)

        # 4. プロットの準備
        # FFTの結果は左右対称なので、片側（正の周波数）だけを使用することが一般的
        # n_half: データ点数の半分
        n_half = N // 2

        # 振幅スペクトル（絶対値）を計算し、正規化する（任意）
        # dBスケールでプロットする場合は 20 * log10(abs(fft_result)) などを使う
        amplitude_spectrum = np.abs(fft_result[:n_half]) * 2 / N
        # 周波数軸も半分まで
        freq_half = freq[:n_half]

        # 5. 結果のプロット
        plt.figure(figsize=(12, 12))

        # --- 時間領域のプロット（元の波形）---
        plt.subplot(3, 1, 1)
        plt.plot(time, data)
        plt.title('Time Domain: Original Audio Waveform')
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.grid()

        # --- 周波数領域のプロット（振幅スペクトル）---
        plt.subplot(3, 1, 2)
        plt.plot(freq_half, amplitude_spectrum)
        plt.title('Frequency Domain: Amplitude Spectrum (FFT)')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Amplitude')
        plt.xlim(0, rate / 2) # プロット範囲をナイキスト周波数までに制限
        plt.grid()

        plt.subplot(3, 1, 3)
        plt.plot(freq_half, amplitude_spectrum)
        plt.title('Frequency Domain: Amplitude Spectrum (FFT)')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Amplitude')
        plt.xlim(0, 500) # プロット範囲をナイキスト周波数までに制限
        plt.grid()

        plt.tight_layout()
        plt.show()

        print(f"Sampling Rate: {rate} Hz")
        print(f"Data Points: {N}")

        data = np.frombuffer(data, dtype="int16")

        return IPython.display.Audio(data, rate=rate)


    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
    except Exception as e:
        print(f"An error occurred: {e}")   


def analyze_audio_with_stft_window(file_path, start_time=1.0, window_size_ms=30, overlap_rate=0.5):
    """
    WAVファイルを読み込み、短時間フーリエ変換 (STFT) を実行し、
    スペクトログラムをプロットする関数。

    Args:
        file_path (str): 分析したいWAVファイルのパス。
        window_size_ms (int): フレームの長さ (ミリ秒)。
        overlap_rate (float): フレーム間のオーバーラップ率 (0.0から1.0)。
    """
    try:
        # WAVファイルを読み込む
        # rate: サンプリング周波数 (Hz)
        # data: 音声データ (配列)
        rate, data = wavfile.read(file_path)

        # パラメータの計算
        # フレームの長さ (サンプル数)
        # 例えば、サンプリング周波数 44100Hz で 30ms なら、44100 * 0.03 = 1323 サンプル
        window_length = int(rate * window_size_ms / 1000)

        # オーバーラップ (移動) ステップ (サンプル数)
        # 50%オーバーラップの場合、window_length * (1 - 0.5)
        step_length = int(window_length * (1 - overlap_rate))

        # モノラルにする (多チャンネルの場合は最初のチャンネルを使用)
        if data.ndim > 1:
            data = data[:, 0]

        # データ切り出し
        data = data[int(rate*start_time):int(rate*start_time)+window_length]

        # データの長さ
        N = len(data)
        # 時間軸の作成
        time = np.arange(N) / rate

        # 3. 窓関数の生成と適用
        # 例: ハニング窓 (Hann Window) を使用
        hann_window = windows.hann(N, sym=True)
        windowed_data = data * hann_window


        # 2. フーリエ変換 (FFT) の実行
        # np.fft.fft は複素数の配列を返す
        fft_result = np.fft.fft(windowed_data)

        # 3. 周波数軸の作成
        # np.fft.fftfreq はFFT結果に対応する周波数軸を生成する
        freq = np.fft.fftfreq(N, d=1/rate)

        # 4. プロットの準備
        # FFTの結果は左右対称なので、片側（正の周波数）だけを使用することが一般的
        # n_half: データ点数の半分
        n_half = N // 2

        # 振幅スペクトル（絶対値）を計算し、正規化する（任意）
        # dBスケールでプロットする場合は 20 * log10(abs(fft_result)) などを使う
        amplitude_spectrum = np.abs(fft_result[:n_half]) * 2 / N
        # 周波数軸も半分まで
        freq_half = freq[:n_half]

        # 5. 結果のプロット
        plt.figure(figsize=(12, 12))

        # --- 時間領域のプロット（元の波形）---
        plt.subplot(3, 1, 1)
        plt.plot(time, data)
        plt.title(f'Original Frame ({N} samples)')
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.grid()

        # --- 時間領域のプロット（窓関数後）---
        plt.subplot(4, 1, 2)
        plt.plot(time, windowed_data)
        plt.title(f'Windowed Frame ({N} samples, Hann Window)')
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.grid()

        # --- 窓関数のプロット（参考）---
        plt.subplot(4, 1, 3)
        plt.plot(hann_window)
        plt.title('Hann Window Function')
        plt.xlabel('Sample Index')
        plt.grid()

        # --- 周波数領域のプロット（振幅スペクトル）---
        plt.subplot(4, 1, 4)
        plt.plot(freq_half, amplitude_spectrum)
        plt.title('Frequency Domain: Amplitude Spectrum (FFT)')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Amplitude')
        plt.xlim(0, 500) # プロット範囲をナイキスト周波数までに制限
        plt.grid()

        plt.tight_layout()
        plt.show()

        print(f"Sampling Rate: {rate} Hz")
        print(f"Data Points: {N}")

        data = np.frombuffer(data, dtype="int16")

        return IPython.display.Audio(data, rate=rate)


    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
    except Exception as e:
        print(f"An error occurred: {e}") 






def calculate_cepstrum(frame, sr):
    """
    単一フレームに対してケプストラムを計算する。
    """
    N = len(frame)
    eps = 1e-10

    # 1. FFT -> log(|FFT(x)|)
    fft_result = np.fft.fft(frame, N)
    abs_result = (np.abs(fft_result) + eps)
    log_magnitude = 20 * np.log10(abs_result / np.max(abs_result))

    # 2. IFFT -> ケプストラム
    cepstrum = np.real(np.fft.ifft(log_magnitude))

    cpsCoef = 100 #ローパスリフタ
    cepstrum[cpsCoef:len(cepstrum) - cpsCoef] = 0

    plt.figure(figsize=(10, 6))
    plt.plot(cepstrum, label='Cepstrum', color='gray', alpha=0.5)
    plt.show()

    # 3. 対数パワースペクトルの再変換
    fft_cepstrum = np.real(np.fft.fft(cepstrum, N))

    return log_magnitude, fft_cepstrum


# ケプストラム以外の周波数成分を抽出
def calculate_noise(frame, sr):
    """
    単一フレームに対してケプストラムを計算する。
    """
    N = len(frame)
    eps = 1e-10

    # 1. FFT -> log(|FFT(x)|)
    fft_result = np.fft.fft(frame, N)
    abs_result = (np.abs(fft_result) + eps)
    log_magnitude = 20 * np.log10(abs_result / np.max(abs_result))

    # 2. IFFT -> ケプストラム
    cepstrum = np.real(np.fft.ifft(log_magnitude))

    cpsCoef = 100 #ローパスリフタ
    cepstrum[0:cpsCoef] = 0
    cepstrum[len(cepstrum) - cpsCoef:] = 0

    plt.figure(figsize=(10, 6))
    plt.plot(cepstrum, label='Noise Spectrum', color='gray', alpha=0.5)
    plt.show()

    # 3. 対数パワースペクトルの再変換
    fft_cepstrum = np.real(np.fft.fft(cepstrum, N))

    return log_magnitude, fft_cepstrum

def analyze_and_plot_signal_and_cepstrum(file_path, start_time_sec=0.5, frame_len_ms=30, n_fft=2048):
  
    try:
        # 1. WAVファイルの読み込みとデータの前処理
        rate, data = wavfile.read(file_path)
        sr = rate
        data = data.astype(np.float64)
        if data.ndim > 1:
            data = data[:, 0]

        # 2. フレーム抽出と窓関数適用
        N_frame = int(sr * frame_len_ms / 1000)
        start_sample = int(start_time_sec * sr)

        # FFTサイズがフレーム長より大きい場合はフレームをパディング
        N = max(N_frame, n_fft)

        frame = data[start_sample : start_sample + N_frame]

        if len(frame) < N_frame:
            raise ValueError("指定されたフレーム長が音声データを超えています。")

        # --- FFTスペクトル ---
        freq_fft = np.fft.fftfreq(N, 1/sr)
        freq_fft = freq_fft[:N//2]

        # FFTサイズに合わせてフレームをパディング（ゼロ埋め）
        padded_frame = np.pad(frame, (0, N - N_frame), 'constant')

        window = get_window('hann', N, fftbins=True)
        windowed_frame = padded_frame * window

        # 3. ケプストラムの計算
        log_magnitude, cepst_power = calculate_cepstrum(windowed_frame, sr)

        plt.figure(figsize=(10, 6))
        plt.plot(freq_fft, log_magnitude[:N//2], label='FFT Spectrum', color='gray', alpha=0.5)
        plt.plot(freq_fft, cepst_power[:N//2], label='Cepstrum', color='red', alpha=0.5)
        plt.ylabel('Power (dB)')
        plt.xlim(0, rate/2)
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.show()

        # 3. ケプストラム以外の成分を計算
        log_magnitude, cepst_power = calculate_noise(windowed_frame, sr)

        plt.figure(figsize=(10, 6))
        plt.plot(freq_fft, log_magnitude[:N//2], label='FFT Spectrum', color='gray', alpha=0.5)
        plt.plot(freq_fft, cepst_power[:N//2], label='Noise', color='red', alpha=0.5)
        plt.ylabel('Power (dB)')
        plt.xlim(0, rate/2)
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.show()

    except FileNotFoundError:
        print(f"エラー: ファイルが見つかりません: {file_path}")
    except ValueError as e:
        print(f"エラー: {e}")
    except Exception as e:
        print(f"処理中にエラーが発生しました: {e}")
