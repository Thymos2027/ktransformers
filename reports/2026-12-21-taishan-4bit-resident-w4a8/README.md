# DeepSeek-V4-Flash 4-bit Resident Experts (Scheme 1 W4A8 & Scheme 2 MXFP4)

闅旂瀹為獙鐩綍锛歚/data/deploy/dsv4-4bit-resident-20261220/`

涓嶄慨鏀?`/data/deploy/think-high-eval-20261220-v1`銆乣/data/deploy/dsv4-20261104` 鎴?`/data/llm` 涓嬬殑浠讳綍鐜版湁鏂囦欢銆?
## 鐩綍缁撴瀯

- `mxfp4-kernel/mxfp4_fused_active.cpp` + `libmxfp4active.so`锛歋cheme 2 澧為噺 AscendC kernel锛堣鍙?device 渚?`expert_tokens`锛屼粎瀵规椿璺冨父椹讳笓瀹舵墽琛?MXFP4 鈫?FRACTAL_NZ INT8锛岄浂棰濆 UB锛屾敮鎸佺洿鎺ヨ緭鍑?BF16 scale 涓?ACLGraph 鎹曡幏锛夈€?- `sglang/`锛氶殧绂诲壇鏈紝鏂板 `kt_resident_4bit.py` 骞跺 `kt_ep_wrapper.py` 鍋氭渶灏?env-gated 閽╁瓙锛堣ˉ涓佽 `kt_ep_wrapper.diff`锛沗KT_RESIDENT_4BIT_MODE=off` 鏃?100% 淇濇寔鍘?W8A8 閫昏緫锛夈€?- `gates/gate_w4a8_op.py`锛歋cheme 1 鍗曞眰绠楀瓙闂ㄧ锛坧er-channel minmax/mse + per-group 128/256銆佹湁/鏃?`scale_bias` 鏍￠獙 vs FP32 golden & W8A8銆丄CLGraph 寤惰繜瀵规瘮锛夈€?- `gates/gate_mxfp4_active_op.py`锛歋cheme 2 鍗曞眰绠楀瓙闂ㄧ锛圓CLGraph 璺?replay 鍔ㄦ€佸垏鎹㈡椿璺冧笓瀹堕泦绮惧害瀵规媿銆? 娲昏穬蹇矾寰勩€乣TASK_QUEUE_ENABLE=0/1` 鏍￠獙銆佸欢杩熸壂鎻忥級銆?- `scripts/launch_4bit_tp2.sh`锛歍P=2 闅旂鍚姩鑴氭湰锛坄ARM=w8a8_k64 | w4a8_k128 | w4a8_k160 | mxfp4_k128 | mxfp4_k160`锛岀洃鍚?`127.0.0.1:18084`锛夈€?- `scripts/bench_4bit_tp2.py`锛氫笌 `dual-4way-matrix` 瀵归綈鐨?`in384/in1024 脳 b1/b2/b4/b8 脳 out128` 鍚炲悙 + 6 棰樼‘瀹氭€ц川閲忔娊妫€銆?- `tests/test_kt_resident_4bit_cpu.py`锛氱函 CPU 鍗曞厓娴嬭瘯涓庣湡瀹?Layer 0 GGUF 绂荤嚎閲忓寲绮惧害鏍￠獙銆?
## 绛夊弻鍗＄┖闂插悗鐨勬墽琛岄『搴?
### 1. 鍙屾柟妗堝崟灞傜畻瀛愪笌绮惧害闂ㄧ锛堝崟鍗?NPU 2锛岃€楁椂 ~2 鍒嗛挓锛?
```bash
# Scheme 1: W4A8 INT4 绠楀瓙涓庣簿搴﹂棬绂?sudo docker run --rm --device=/dev/davinci2 --device=/dev/davinci_manager \
  --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /data/deploy/dsv4-20261104:/workspace:ro \
  -v /data/llm:/models:ro \
  -v /data/deploy/dsv4-4bit-resident-20261220:/experiment \
  -e ASCEND_RT_VISIBLE_DEVICES=0 \
  --entrypoint bash dsv4-tp2-trial:20261111-kv-cap -c \
  'source /usr/local/Ascend/cann/set_env.sh && python3 /experiment/gates/gate_w4a8_op.py --k 128 --gguf-tmpl /models/DeepSeek-V4-Flash-0731-CPU-GGUF/dsv4_layer{layer_idx}_mxfp4.gguf'

# Scheme 2: Native MXFP4 Active-Only AscendC 绠楀瓙涓?ACLGraph 闂ㄧ锛堝垎鍒祴 TQ=0 涓?TQ=1锛?for TQ in 0 1; do
  sudo docker run --rm --device=/dev/davinci2 --device=/dev/davinci_manager \
    --device=/dev/devmm_svm --device=/dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v /data/deploy/dsv4-20261104:/workspace:ro \
    -v /data/llm:/models:ro \
    -v /data/deploy/dsv4-4bit-resident-20261220:/experiment \
    -e ASCEND_RT_VISIBLE_DEVICES=0 -e TASK_QUEUE_ENABLE=${TQ} \
    --entrypoint bash dsv4-tp2-trial:20261111-kv-cap -c \
    "source /usr/local/Ascend/cann/set_env.sh && python3 /experiment/gates/gate_mxfp4_active_op.py --k 128 --gguf-tmpl /models/DeepSeek-V4-Flash-0731-CPU-GGUF/dsv4_layer{layer_idx}_mxfp4.gguf --out-json /experiment/logs/gate_mxfp4_active_tq${TQ}.json"
done
```

### 2. 绔埌绔?TP=2 閫熷害涓庤川閲忓姣旓紙`w8a8_k64` vs `w4a8_k128` vs `mxfp4_k128` vs `*_k160`锛?
```bash
# 渚嬶細鍚姩 mxfp4_k128锛堟垨鏇挎崲涓?w4a8_k128 / w4a8_k160 / mxfp4_k160 / w8a8_k64锛?ARM=mxfp4_k128
sudo docker run -d --name "dsv4-4bit-tp2-${ARM}" --network host --shm-size 64g \
  --device=/dev/davinci2 --device=/dev/davinci5 --device=/dev/davinci_manager \
  --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /data/llm:/models:ro \
  -v /data/deploy/dsv4-20261104:/workspace:ro \
  -v /data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python:/opt/pypkg/kt_kernel:ro \
  -v /data/deploy/dsv4-4bit-resident-20261220:/experiment \
  -e ARM="${ARM}" \
  --entrypoint /bin/bash dsv4-tp2-trial:20261111-kv-cap /experiment/scripts/launch_4bit_tp2.sh

# 鍋ュ悍灏辩华鍚庤窇瀵规爣鍘嬫祴
python3 /data/deploy/dsv4-4bit-resident-20261220/scripts/bench_4bit_tp2.py \
  --url http://127.0.0.1:18084 --arm "${ARM}" \
  --out-json "/data/deploy/dsv4-4bit-resident-20261220/logs/bench_${ARM}.json"
```

