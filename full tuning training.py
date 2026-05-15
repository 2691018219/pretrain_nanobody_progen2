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
import pynvml
import wandb
wandb.login(key="081252e53d96e7f3c14e29de51b09e451eca0417")
wandb.init(project="nanobody-pretrain-lasystep")
device = torch.device('cuda:0') # 创建一个设备，要把训练的数据与模型加载在同一设备上（cpu和gpu都行）才能被识别

model = ProGenForCausalLM.from_pretrained("E:/PycharmProjects/pythonProject/progen2-small", dtype=torch.float32).to(device)
#把模型加载到cuda1上并且赋值给model

from transformers import PreTrainedTokenizerFast#这是进行微调的
#加载progen2的分词器并修改
def create_tokenizer_custom(file):
    with open(file, 'r') as f:
     return Tokenizer.from_str(f.read())#把分词器的文本转化为正确形式的分词器
tokenizer = create_tokenizer_custom(file='./progen/progen2/tokenizer.json')#把progen2的分词器加载，文件地址修改为实际位置！！！
tokenizer.save("progen_custom_last_step_tokenizer.json")#保持加载的分词器
tokenizer = PreTrainedTokenizerFast(tokenizer_file="progen_custom_last_step_tokenizer.json")#把tokenizer创建的分词器转化为transformer可以用的形式
new_token=['[sep]']#要添加的分隔符
#因为要添加token,因此要删去一个，保证token数量不变，保证能对应特征向量
tokenizer.vocab.pop('1', None)
tokenizer.add_special_tokens({'additional_special_tokens':new_token})#以特殊token的形式加入
tokenizer.pad_token = '<|pad|>'#模型在批处理时要求张量形状一致。对于不同长度的输入，需要把较短序列在末尾（或前面）补齐到同一长度以形成一个矩阵/批次
tokenizer.eos_token = '<|eos|>'#提示序列结束，这两个标识符在tokenizer里面都有
print(str(tokenizer.vocab_size))
input_seqs = pd.read_csv("E:/2025/AI/data/all_pair_data.csv", index_col=None,header=0)#index_col=0把第一列当作索引
input_seqs['SEQ'] =  input_seqs['seq_antigen'] + '[sep]' + input_seqs['seq_nanobody']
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

#重构损失函数，通过maskloss的方式进行
class seplosstrainer(Trainer):
    def __init__(self, *args, separator_token_id=31, **kwargs):
        super().__init__(*args, **kwargs)
        self.separator_token_id = separator_token_id
    def compute_loss(self,model, inputs, return_outputs=False,num_items_in_batch=None):
        device = next(model.parameters()).device
        input_ids = inputs["input_ids"].to(device)
        batch_size, seq_len = input_ids.shape#序列数量和长度
        targets= input_ids[:, 1:]#左移一位因为预测和原位要能对上
        targets = targets.to(device)
        outputs = model(input_ids=input_ids)
        logits = outputs.logits[:, :-1, :]#得到预测值
        sep_id=tokenizer.vocab['[sep]']
        pad_id = tokenizer.vocab['<|pad|>']
        sep_pos_mask = targets.eq(sep_id)#在targets上查找sep
        sep_idx_full = sep_pos_mask.long().argmax(dim=1)#把sep位置取出来
        positions = torch.arange(seq_len - 1, device=device).unsqueeze(0).expand(batch_size, -1)
        keep_mask = positions >= sep_idx_full.unsqueeze(1)
        pad_mask = targets != pad_id
        keep_mask &= pad_mask
        #把mask的地方设置ignore index
        labels_masked = targets.clone()
        labels_masked[~keep_mask] = -100
        vocab_size = logits.size(-1)
        loss_flat = F.cross_entropy(
            logits.contiguous().view(-1, vocab_size),
            labels_masked.contiguous().view(-1),
            reduction="none",
            ignore_index=-100
        )
        loss_per_pos = loss_flat.view(batch_size, seq_len - 1)
        kept = keep_mask.float().sum()
        final_loss = loss_per_pos.sum() / kept
        return final_loss
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=1e-5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=5,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=500,
    save_strategy = 'epoch',
    save_total_limit=3,
    eval_steps = 200,
    remove_unused_columns=True,
    do_eval=True,
    eval_strategy='steps',
    report_to='wandb',
)
wandb.config.update(vars(training_args))
trainer = seplosstrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    # compute_metrics=compute_metrics,
)


trainer.train()