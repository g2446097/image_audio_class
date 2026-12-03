import cv2
import sys
from IPython.display import Image, display, update_display
import time

def imshow(img, name):
    '''画像を Notebook 上にインラインで表示する。
    '''
    img = cv2.imencode('.png', img)[1]
    update_display(Image(img), display_id=name)

def named_show(name):
    '''画像を Notebook 上にインラインで表示する。
    '''
    display(None, display_id=name)

def show(video_path):
    cap = cv2.VideoCapture(video_path) # VideoCaptureオブジェクトを作成

    # 動画が正常にオープンできたか確認
    if not cap.isOpened():
        print("動画ファイルを開けませんでした。")
        sys.exit(-1) # Exit with success
    else:
        print("動画ファイルが正常にオープンされました。")

    named_show("test") # 画像を表示する枠を作成(授業用自作関数)
    while True: #無限ループする
        ret, frame = cap.read() # 動画からフレームを読み込む
        if not ret:
            break # フレームが読み込めなかったら無限ループを終了

        imshow(frame, "test") # フレームを表示(授業用自作関数)

        time.sleep(0.01) #画像表示時間を用意する

    cap.release() # リソースを解放