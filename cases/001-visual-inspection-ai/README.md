# 【製造業】AIによる品質検査の自動化 — AI活用ケーススタディ

## ビジネス概要
- 対象業種: 地方のプラスチック製品製造業（従業員35名）
- 課題: 最終工程での目視検査に熟練工2名がフル稼働しており、人件費が月額約70万円発生。また、疲労による見落とし（不良品流出）が月平均5件発生し、取引先への謝罪と再送コストが課題。
- 放置した場合のコスト: 年間約840万円の人件費に加え、品質低下による取引停止リスク。

## AIで解決できること
- 解決策の概要: カメラとAI（画像認識）を組み合わせた自動検品システムの導入。製品の正常品・不良品の画像を学習させ、ベルトコンベア上を流れる製品をリアルタイムで判定。
- 期待される効果: 検査工程の80%を自動化。目視検査員を1名に削減し、月間35万円のコスト削減。見落としゼロを目指す。
- 導入の難易度: ★★★☆☆（カメラの設置位置と照明環境の調整に技術的ノウハウが必要なため）

## 必要なツール・費用
- 主要ツール: 産業用カメラ、エッジPC、Custom Vision（Azure）または Amazon Lookout for Vision
- 月間ランニングコスト概算: 約3万円〜
    - クラウド推論費用: 約1.5万円
    - システム保守費: 約1.5万円

## 導入ステップ
1. **画像収集（2週間）**: 正常品と不良品（キズ、汚れ、変形）の写真を各100枚以上撮影し、AI学習用のデータセットを作成します。
2. **AIモデル作成（1週間）**: プログラミング不要のAI構築ツールを使用し、写真をアップロードして「学習」ボタンを押すだけで判定モデルを作成します。
3. **現場テスト（2週間）**: 実際のラインにカメラを仮設置し、判定精度を確認。照明や角度を調整して、誤判定を減らします。

## ROI試算
- 初期費用（構築費）: 約120万円（カメラ・PC代、外部コンサル・構築費含む）
- 月間コスト: 約3万円
- 月間削減効果: 約35万円（人件費1名分）
- 投資回収期間: 約4ヶ月

---

## 技術詳細（エンジニア向け）

### システム構成
```
[産業用USBカメラ] -> [エッジPC (Python/OpenCV)] -> [AIモデル (TensorFlow Lite)]
                                        |
                                        v
[パトライト/NG品排出装置] <---------- [GPIO制御]
```

### 主要APIとコード例
PythonとOpenCV、TensorFlow Liteを使用した判定ロジックの例：

```python
import cv2
import numpy as np
import tflite_runtime.interpreter as tflite

# モデルの読み込み
interpreter = tflite.Interpreter(model_path="quality_check_model.tflite")
interpreter.allocate_tensors()

def check_quality(frame):
    # 画像の前処理
    input_data = cv2.resize(frame, (224, 224))
    input_data = np.expand_dims(input_data, axis=0).astype(np.float32)
    
    # 推論実行
    input_details = interpreter.get_input_details()
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    
    # 結果取得
    output_details = interpreter.get_output_details()
    prediction = interpreter.get_tensor(output_details[0]['index'])
    
    return "OK" if prediction[0][0] > 0.5 else "NG"

# メインループ
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    result = check_quality(frame)
    if result == "NG":
        print("不良品検知！")
        # ここでGPIOを叩いて装置を動かす
```

### 注意点・よくある落とし穴
1. **照明の安定性**: 工場内の光環境（太陽光の差し込み等）が変わると精度が劇的に落ちます。専用の照明フードを設置することが不可欠です。
2. **NG品のバリエーション**: 不良品は発生頻度が低いため、学習データが不足しがちです。意図的に不良品を作成して撮影するか、データ拡張（Augmentation）を駆使する必要があります。
3. **ネットワーク遅延**: 判定をクラウドに投げると遅延が発生するため、現場のライン速度に合わせるにはエッジPC内での推論（エッジAI）を推奨します。
