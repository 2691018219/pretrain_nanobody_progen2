#用于背景调整
import os
from datasets import load_dataset
import torch
from tokenizers import Tokenizer
import pandas as pd
import numpy as np
from transformers import TrainerCallback, TrainingArguments, Trainer
from progen.progen2.models.progen.modeling_progen import ProGenForCausalLM#这里要注意去看progen下载在什么地方
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import Trainer, TrainingArguments
import torch.nn.functional as F
import wandb
wandb.login(key="081252e53d96e7f3c14e29de51b09e451eca0417")
wandb.init(project="nanobody-pretrain")
device = torch.device('cuda:0') # 创建一个设备，要把训练的数据与模型加载在同一设备上（cpu和gpu都行）才能被识别

model = ProGenForCausalLM.from_pretrained("/home/ubuntu/progen/progen2/checkpoints/progen2-oas").to(device)
#把模型加载到cuda1上并且赋值给model

from transformers import PreTrainedTokenizerFast#这是进行微调的
#加载progen2的分词器并修改
def create_tokenizer_custom(file):
    with open(file, 'r') as f:
     return Tokenizer.from_str(f.read())#把分词器的文本转化为正确形式的分词器
tokenizer = create_tokenizer_custom(file='./progen/progen2/tokenizer.json')#把progen2的分词器加载，文件地址修改为实际位置！！！
tokenizer.save("progen_custom_tokenizer.json")#保持加载的分词器
tokenizer = PreTrainedTokenizerFast(tokenizer_file="progen_custom_tokenizer.json")#把tokenizer创建的分词器转化为transformer可以用的形式
#new_token=['[sep]']#要添加的分隔符
#因为要添加token,因此要删去一个，保证token数量不变，保证能对应特征向量
#tokenizer.vocab.pop('1', None)
#tokenizer.add_special_tokens({'additional_special_tokens':new_token})#以特殊token的形式加入
tokenizer.pad_token = '<|pad|>'#模型在批处理时要求张量形状一致。对于不同长度的输入，需要把较短序列在末尾（或前面）补齐到同一长度以形成一个矩阵/批次
tokenizer.eos_token = '<|eos|>'#提示序列结束，这两个标识符在tokenizer里面都有
print(str(tokenizer.vocab_size))
input_seqs = pd.read_csv("ngs_sequence.tsv", index_col=None,header=0)#index_col=0把第一列当作索引
input_seqs['SEQ'] =input_seqs['sequence']
length=1024#把最长的序列作为所有序列的长度进行整形

def sequencetokenize(sequences,tokenizer,length):#这个长度用之前所有序列中最长的哪个,这个序列很长
    sequence=[]
    for i in sequences:
        tokens = tokenizer(i, add_special_tokens=True, truncation=True, padding="max_length",
                           max_length=length)
        tokens['labels'] = tokens['input_ids'].copy()
        sequence.append(tokens)
    return sequence

#要把当前的数组形式转化为huggingface标准形式
def trans(sequences,tokenizer,length):
    formersequence=sequencetokenize(sequences, tokenizer, length)
    train_data, test_data = train_test_split(formersequence, test_size=0.1, random_state=42)
    train_dataset = Dataset.from_dict({k: [dic[k] for dic in train_data] for k in train_data[0]})
    test_dataset = Dataset.from_dict({k: [dic[k] for dic in test_data] for k in test_data[0]})
    return train_dataset, test_dataset

train_dataset, test_dataset = trans(input_seqs['SEQ'], tokenizer,length=length)

#定义一个函数来监视训练，继承回调类来记录信息
from transformers import TrainerCallback
from transformers import logging
logging.set_verbosity_info()
class LoggingCallback(TrainerCallback):
    def __init__(self):
        self.log_data = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.log_data.append(logs)

log_callback = LoggingCallback()


training_args = TrainingArguments(
    output_dir="./first_step_results",
    learning_rate=1e-5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=5,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=500,
    save_strategy='epoch',
    save_total_limit=3,
    eval_steps=2000,
    remove_unused_columns=True,
    do_eval=True,
    eval_strategy='steps',
    report_to='wandb',
)

wandb.config.update(vars(training_args))



trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    # compute_metrics=compute_metrics,
)


trainer.train()