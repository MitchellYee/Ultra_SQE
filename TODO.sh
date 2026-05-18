******环境：******
conda create -n ycc_ultra python=3.9 -y
conda activate ycc_ultra

# 安装CUDA工具包（通过conda）
conda install cudatoolkit=11.8 -c nvidia -y

# 使用pip安装PyTorch（指定CUDA 11.8版本）
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118

# 安装PyTorch Geometric相关包
pip install torch-scatter==2.1.2 torch-sparse==0.6.18 torch-cluster==1.6.3 torch-spline-conv==1.2.2 torch-geometric==2.4.0 -f https://data.pyg.org/whl/torch-2.1.0+cu118.html

# 安装其他必需包
pip install easydict==1.13 pyyaml==6.0.2 tqdm==4.67.1 numpy==1.26.4 scipy==1.13.1 scikit-learn==1.6.1 requests==2.32.5 jinja2==3.1.6

******注意路径******
/data/YCC/SQE_data/sampled_data_58_test_try/
├── FB15k-237-betae/
│   ├── id2ent.pkl
│   ├── id2rel.pkl
│   ├── train.txt
│   ├── valid.txt
│   ├── test.txt
│   └── fb15k-237_test_sqe_queries_0.json
│   └── fb15k-237_test_sqe_queries_1.json
│   └── fb15k-237_test_sqe_queries_xx.json
├── FB15k-betae/
│   ├── id2ent.pkl
│   ├── id2rel.pkl
│   ├── train.txt
│   ├── valid.txt
│   ├── test.txt
│   └── fb15k_test_sqe_queries_0.json
│   └── fb15k_test_sqe_queries_1.json
│   └── fb15k_test_sqe_queries_xx.json
└── NELL-betae/
    ├── id2ent.pkl
    ├── id2rel.pkl
    ├── train.txt
    ├── valid.txt
    ├── test.txt
    └── nell_test_sqe_queries_0.json
    └── nell_test_sqe_queries_1.json
    └── nell_test_sqe_queries_xx.json


******命令行：******
python script/run_SQE.py \
     -c config/NELL_SQE.yaml \
     --epochs 0   --bpe null   --gpus [0]   --bs 1   --threshold 0.0  \
     --ultra_ckpt null  --qe_ckpt /data/YCC/ULTRA/ULTRA_SQE/ckpts/ultraquery.pth


python script/run_SQE.py \
     -c config/FB15k_SQE.yaml \
     --epochs 0   --bpe null   --gpus [1]   --bs 1   --threshold 0.0  \
     --ultra_ckpt null  --qe_ckpt /data/YCC/ULTRA/ULTRA_SQE/ckpts/ultraquery.pth

python script/run_SQE.py \
     -c config/FB15k-237_SQE.yaml \
     --epochs 0   --bpe null   --gpus [1]   --bs 1   --threshold 0.0  \
     --ultra_ckpt null  --qe_ckpt /data/YCC/ULTRA/ULTRA_SQE/ckpts/ultraquery.pth