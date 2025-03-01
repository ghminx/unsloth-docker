# LLM 훈련 속도를 높이고 VRAM 사용량을 줄이는 Unsloth 라이브러리 활용법

LLM(대형 언어 모델) 훈련은 GPU의 가용 VRAM과 시간 같은 자원에 의해 제한될 수 있습니다. [Unsloth](https://github.com/unslothai/unsloth)는 훈련 속도를 향상시키고 메모리 사용량을 줄이는 데 도움을 주는 라이브러리입니다. [벤치마크](https://github.com/unslothai/unsloth?tab=readme-ov-file#-performance-benchmarking) 결과에 따르면 최대 2배 빠른 속도로, 최대 80% 적은 메모리를 사용하여 훈련할 수 있습니다.

다음 예제는 Unsloth를 사용하여 모델을 훈련하는 최소한의 코드와, Docker 환경에서 이를 실행할 수 있도록 구성한 Dockerfile을 제공합니다.

## 사전 요구 사항
- Docker / Podman

## Unsloth 최소 훈련 코드 예제

아래는 Unsloth를 사용하여 모델을 미세 조정하는 코드 예제입니다. 해당 코드는 [Unsloth GitHub](https://github.com/unslothai/unsloth)에서 제공하는 예제를 기반으로 작성되었습니다.

```python
# 파일명: unsloth_trainer.py
import os
import torch

from transformers import TrainingArguments
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from datasets import Dataset, load_from_disk
from unsloth import FastLanguageModel

MODEL_ID = "unsloth/gemma-7b-bnb-4bit" # Unsloth에서 제공하는 양자화된 모델 사용
TRAINING_DATA_PATH = "path/to/training-dataset"
OUTPUT_DATA_PATH = "path/where/model/is/stored"
NUM_EPOCHS = 1

# 모델 로드
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_ID,
    max_seq_length=2048, # 시퀀스 길이 조정 가능
    dtype=None,
    load_in_4bit=True,
)

# 모델 패치 및 LoRA 가중치 추가
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=32,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing=True,
    random_state=1133,
    use_rslora=False,
    loftq_config=None,
)

dataset = load_from_disk(TRAINING_DATA_PATH)

data_collator = DataCollatorForCompletionOnlyLM()

def format_prompts_func(example):
    return example["text"]

sft_trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    data_collator=data_collator,
    formatting_func=format_prompts_func,
    max_seq_length=2048,
    dataset_num_proc=2,
    packing=False,
    args=TrainingArguments(
        gradient_accumulation_steps=4,
        auto_find_batch_size=True,
        warmup_steps=5,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=2.5e-5,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=1133,
        output_dir=OUTPUT_DATA_PATH,
    ),
)
sft_trainer.train()

# 모델 저장
for save_type in ["merged_16bit", "merged_4bit", "lora"]:
    try:
        model.save_pretrained_merged(
            os.path.join(OUTPUT_DATA_PATH, f"model-{save_type}"),
            tokenizer,
            save_method=save_type,
        )
    except Exception as e:
        print(f"{save_type} 모델 저장 중 오류 발생: {e}")
```

## Unsloth Docker 환경 구성

아래 Dockerfile은 NVIDIA CUDA 기반 이미지를 사용하여 안정적인 실행 환경을 제공합니다. Red Hat OpenShift에서 실행하려면 비특권(non-privileged) 사용자를 추가해야 합니다.

```Dockerfile
# NVIDIA CUDA 기반 이미지 사용
FROM nvidia/cuda:12.1.0-base-ubuntu22.04

# 모델 캐시 디렉토리 설정
ENV TORCH_HOME=/root/.cache/torch

# 필수 패키지 설치
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget build-essential python3.10 python3-pip python3.10-dev \
    git \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# pip 및 setuptools 업데이트
RUN python3.10 -m pip install --upgrade pip setuptools wheel

# Miniconda 설치
ENV CONDA_DIR /opt/conda
RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh && \
    /bin/bash ~/miniconda.sh -b -p /opt/conda

ENV PATH=$CONDA_DIR/bin:$PATH

# PyTorch 및 기타 필수 패키지 설치 (CUDA 12.1 지원)
RUN conda create --name unsloth_env python=3.10
RUN echo "source activate unsloth_env" > ~/.bashrc
ENV PATH /opt/conda/envs/unsloth_env/bin:$PATH

RUN conda install -n unsloth_env -y pytorch-cuda=12.1 pytorch cudatoolkit xformers -c pytorch -c nvidia -c xformers
RUN pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
RUN pip install matplotlib
RUN pip install --no-deps trl peft accelerate bitsandbytes
RUN pip install autoawq

# 훈련 스크립트 복사
COPY ./unsloth_trainer.py /trainer/unsloth_trainer.py

WORKDIR /trainer

# 컨테이너 유지용 무한 실행 명령
CMD [ "/bin/sh" , "-c", "tail -f /dev/null" ]
```

## 추가 정보
이 샘플 코드 및 Dockerfile은 [Github](https://github.com/eightBEC/unsloth-docker/tree/main)에서도 확인할 수 있습니다. 보다 자세한 정보는 [Unsloth GitHub](https://github.com/unslothai/unsloth)에서 최신 업데이트와 모델 정보를 참고하세요. Unsloth는 빠르게 발전하는 라이브러리입니다.

