# Irodori-TTS-rs

[Irodori-TTS](https://github.com/Aratako/Irodori-TTS) の [candle](https://github.com/huggingface/candle) での非公式実装。

## 動作要件

- NVIDIA GPU（compute capability 8.0 以上）

## 対応モデル

- [Irodori-TTS-v4.1-Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small)

## 使い方

```
cargo run --release -- --text "こんにちは、私はAIです。これは音声合成のテストです。" --caption "落ち着いた自然な声" --ref-wavs "ref/ref_01.wav" "ref/ref_02.wav" --output-wav "outputs/sample.wav"
```

## 注意

モデルのライセンスと倫理規定に従ってください。
