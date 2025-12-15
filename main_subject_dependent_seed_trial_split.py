import os
import numpy as np
import torch

from data.load.seed import SEED
from data.dataset import Dataset

from model.LMSANet import LMSA

from trainer import ClassifierTrainer
from lightning.pytorch.loggers import TensorBoardLogger

from utils import set_seed

from sklearn.model_selection import StratifiedShuffleSplit

def prepare_datasets_trial_stratified_fixed_seed(subject_data, subject_labels, train_size=9, batch_size=200, seed=42):
    """
    固定trial数量(如15),trial主标签分层划分train/test,保证每个集合类别均衡,无验证集。
    subject_data: [trial, segments, 62, 200]
    subject_labels: [trial, segments]
    """
    num_trials = len(subject_data)
    assert train_size < num_trials, "train_size 必须小于trial总数"
    # 取每个trial的主标签
    trial_labels = [int(np.bincount(trial_label).argmax()) for trial_label in subject_labels]

    # 分层采样，保证类别均衡
    sss = StratifiedShuffleSplit(n_splits=1, train_size=train_size, random_state=seed)
    indices = np.arange(num_trials)
    train_idx, test_idx = next(sss.split(indices, trial_labels))
    train_indices = indices[train_idx]
    test_indices = indices[test_idx]

    # 打印trial主标签分布
    print_trial_label_distribution(train_indices, trial_labels, "训练集")
    print_trial_label_distribution(test_indices, trial_labels, "测试集")

    # 拼接所有trial的segment
    train_data = np.concatenate([subject_data[i] for i in train_indices], axis=0)      # [train_segments, 62, 200]
    train_labels = np.concatenate([subject_labels[i] for i in train_indices], axis=0)  # [train_segments]
    test_data = np.concatenate([subject_data[i] for i in test_indices], axis=0)
    test_labels = np.concatenate([subject_labels[i] for i in test_indices], axis=0)

    # 转为tensor
    train_data = torch.from_numpy(train_data)
    train_labels = torch.from_numpy(train_labels)
    test_data = torch.from_numpy(test_data)
    test_labels = torch.from_numpy(test_labels)

    # 计算训练集均值和方差，并标准化
    with torch.no_grad():
        train_mean = train_data.mean(dim=(0, 2), keepdim=True)  # [1, 62, 1]
        train_std = train_data.std(dim=(0, 2), keepdim=True)    # [1, 62, 1]
        train_std[train_std == 0] = 1

        print(train_mean.shape, train_std.shape)

        train_data = (train_data - train_mean) / train_std
        test_data = (test_data - train_mean) / train_std

    # 创建数据集
    train_dataset = Dataset(train_data, train_labels)
    test_dataset = Dataset(test_data, test_labels)

    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)
    return train_loader, test_loader


def print_trial_label_distribution(indices, labels, name):
    labels = [labels[i] for i in indices]
    print(f"{name} 选取的标签:", indices)
    print(f"{name} 标签分布:", np.bincount(labels))
    
if __name__ == '__main__':
    data_path = '/home/yuehao02/EEGDataSet/SEED/SEED/Preprocessed_EEG/'
    seed = SEED(data_path)
    
    split_time = 1  # 1s
    seed.load_data_per_trial(session_merge=False,split_time=split_time)
    base_seed=42
    
    # all_y_true = []
    # all_y_pred = []

    for subject_id in range(len(seed.eeg_data)):
        # 设置随机种子
        current_seed = base_seed + subject_id
        set_seed(current_seed)
        
        subject_data = seed.eeg_data[subject_id][0]  # [trial,segments, 62, 200hz]
        subject_labels = seed.labels[subject_id][0]

        print(f"Subject {subject_id} data shape: {len(subject_data)}")
        print(f"Subject {subject_id} labels shape: {len(subject_labels)}")


        # 调用封装函数准备数据加载器
        train_dataloader, test_dataloader = prepare_datasets_trial_stratified_fixed_seed(subject_data, subject_labels, train_size=9, batch_size=200, seed=current_seed)

        model = LMSA(chunk_size=200,
                    num_electrodes=62,
                    num_classes=3,
                    depth=9) 
        
        trainer = ClassifierTrainer(model=model, 
                                    num_classes=3, 
                                    lr=1e-3, 
                                    accelerator='gpu', 
                                    devices='1', 
                                    metrics=['accuracy', 'f1score','kappa'])
        
        epoch=300

        # 训练和测试
        trainer.fit(train_loader=train_dataloader, 
                    val_loader=None, 
                    max_epochs=epoch, 
                    logger=TensorBoardLogger(save_dir=os.getcwd(), version=f'subject_train_{subject_id}', name=f"LMSA-{split_time}s-seed-random_seed={base_seed}-epoch={epoch}"),
                    log_every_n_steps=1)

        trainer.test(test_loader=test_dataloader, 
                     logger=TensorBoardLogger(save_dir=os.getcwd(), version=f'subject_test_{subject_id}', name=f"LMSA-{split_time}s-seed-random_seed={base_seed}-epoch={epoch}"),
                     log_every_n_steps=1)

   