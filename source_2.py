import os
os.chdir(f"/content/drive/Mydrive/image_audio_class")

import IPython
import wave
import numpy as np


def play(wav_filename):
    wav_file = wave.open(wav_filename, "r" )


    print("オーディオチャンネル数", wav_file.getnchannels())


    print("サンプリングレート", wav_file.getframerate() , "Hz")

    print("bytes( 1 byres = 8 bit)",wav_file.getsampwidth(), "bytes", wav_file.getsampw)


    print("データ長",wav_file.getnframes(), " ", wav_file.getnframes() / wav_file.getf)


    buf = wav_file.readframes(wav_file.getnframes())
    data = np.frombuffer(buf, dtype="int16")

    return IPython.display.Audio(data, rate=wav_file.getframerate())

    
