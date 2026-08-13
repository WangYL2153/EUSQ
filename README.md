# 1. 安装依赖
pip install -r requirements.txt

# 2. 训练（两阶段）
python train.py \
    --dataset hotpotqa \
    --model_name Qwen/Qwen2.5-7B-Instruct \
    --n_simulations 50 \
    --sft_epochs 3 \
    --q_smpo_epochs 5

# 3. 推理
python inference.py \
    --model_path outputs/q_sar \
    --query "Where was the director of The Godfather born?"