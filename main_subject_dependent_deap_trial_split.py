import os
import numpy as np
import torch

from data.load.deap import DEAP
from data.dataset import Dataset
from torch.utils.data import DataLoader

from model.LMSANet import LMSA

from trainer import ClassifierTrainer
from lightning.pytorch.loggers import TensorBoardLogger

from utils import set_seed



def prepare_datasets_trial_holdout(subject_data, subject_labels, train_ratio=0.7, batch_size=200, seed=42):
    """
    按trial划分训练集和测试集的简单留出法。
    subject_data: [trial, segments, 62, 128*split_time]
    subject_labels: [trial, segments]
    train_ratio: 训练集比例，剩下的作为测试集
    """
    num_trials = len(subject_data)
    
    # 设置随机种子
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # 生成所有trial的索引并随机打乱
    all_indices = np.arange(num_trials)
    np.random.shuffle(all_indices)
    
    # 按比例划分训练集和测试集
    train_size = int(num_trials * train_ratio)
    train_indices = all_indices[:train_size]
    test_indices = all_indices[train_size:]
    
    print(f"总trial数: {num_trials}")
    print(f"训练集trial数: {len(train_indices)}")
    print(f"测试集trial数: {len(test_indices)}")
    
    # 打印划分的trial索引
    print(f"训练集trial索引: {sorted(train_indices)}")
    print(f"测试集trial索引: {sorted(test_indices)}")
    
    # 计算标签分布（可选，用于验证类别均衡）
    def get_label_distribution(indices, labels):
        all_segment_labels = []
        for idx in indices:
            all_segment_labels.extend(labels[idx])
        return np.bincount(all_segment_labels)
    
    train_label_dist = get_label_distribution(train_indices, subject_labels)
    test_label_dist = get_label_distribution(test_indices, subject_labels)
    print(f"训练集标签分布: {train_label_dist}")
    print(f"测试集标签分布: {test_label_dist}")
    
    # 拼接所有trial的segment
    train_data = np.concatenate([subject_data[i] for i in train_indices], axis=0)      # [train_segments, 62, 200]
    train_labels = np.concatenate([subject_labels[i] for i in train_indices], axis=0)  # [train_segments]
    test_data = np.concatenate([subject_data[i] for i in test_indices], axis=0)
    test_labels = np.concatenate([subject_labels[i] for i in test_indices], axis=0)
    
    print(f"训练集segment数: {len(train_data)}")
    print(f"测试集segment数: {len(test_data)}")
    
    # 转为tensor
    train_data = torch.from_numpy(train_data).float()
    train_labels = torch.from_numpy(train_labels).long()
    test_data = torch.from_numpy(test_data).float()
    test_labels = torch.from_numpy(test_labels).long()
    
    # 计算训练集均值和方差，并标准化
    with torch.no_grad():
        train_mean = train_data.mean(dim=(0, 2), keepdim=True)  # [1, 62, 1]
        train_std = train_data.std(dim=(0, 2), keepdim=True)    # [1, 62, 1]
        train_std[train_std == 0] = 1  # 避免除零

        train_data = (train_data - train_mean) / train_std
        test_data = (test_data - train_mean) / train_std
    
    # 创建数据集
    train_dataset = Dataset(train_data, train_labels)
    test_dataset = Dataset(test_data, test_labels)
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)
    
    return train_loader, test_loader

def print_trial_label_distribution(indices, labels, name):
    labels = [labels[i] for i in indices]
    print(f"{name} 选取的标签:", indices)
    print(f"{name} 标签分布:", np.bincount(labels))

    
if __name__ == '__main__':
    data_path = '/home/yuehao02/EEGDataSet/DEAP/data_preprocessed_matlab/'
    deap = DEAP(data_path)
    split_time = 5  # 5s
    eeg_data, labels = deap.load_data(split_time=split_time, use_baseline=False) #(32, 40, 60, 32, 128) (32, 40, 60, 2)
    label_type='arousal'
    labels = deap.convert_to_categorical(label_type=label_type, threshold=5.0).squeeze() #(32, 40, 60)   
    base_seed=42
    

    for subject_id in range(len(eeg_data)):
        # 设置随机种子
        current_seed = base_seed + subject_id
        set_seed(current_seed)
        
        subject_data = eeg_data[subject_id]  # [trial,segments, 62, 200]
        subject_labels = labels[subject_id]


        print(f"Subject {subject_id} data shape: {len(subject_data)}")
        print(f"Subject {subject_id} labels shape: {len(subject_labels)}")


        # 调用封装函数准备数据加载器
        train_dataloader, test_dataloader = prepare_datasets_trial_holdout(subject_data, subject_labels, train_ratio=0.7, batch_size=200, seed=current_seed)

      
        model = LMSA(chunk_size=128*5,
                    num_electrodes=32,
                    num_classes=2,
                    depth=9) 

        # 定义训练器
        trainer = ClassifierTrainer(model=model, 
                                    num_classes=2, 
                                    lr=1e-3, 
                                    accelerator='gpu', 
                                    devices='1', 
                                    metrics=['accuracy', 'f1score','kappa'])
        epoch=120
        # trainer.ce_fn = torch.nn.NLLLoss()
        # 训练和测试
        trainer.fit(train_loader=train_dataloader, 
                    val_loader=None, 
                    max_epochs=epoch, 
                    logger=TensorBoardLogger(save_dir=os.getcwd(), version=f'subject_train_{subject_id}', name=f"LMSA-{split_time}s-deap-random_seed={base_seed}-epoch={epoch}-{label_type}"),
                    log_every_n_steps=1)

        trainer.test(test_loader=test_dataloader, 
                     logger=TensorBoardLogger(save_dir=os.getcwd(), version=f'subject_test_{subject_id}', name=f"LMSA-{split_time}s-deap-random_seed={base_seed}-epoch={epoch}-{label_type}"),
                     log_every_n_steps=1)
