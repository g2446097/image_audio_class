import os
os.chdir(f"/content/drive/Mydrive/image_audio_class")

import IPython
import wave
import numpy as np


def play(wav_filename):
    wave_file = wave.open(wav_filename, "r" )

    print("オーディオチャンネル数", wav_file_getnchannels())