import os
import numpy as np
import torch

from data.load.seed_iv import SEED_IV
from data.trial_select_dataset import TrialSelectDataset

from model.LMSANet import LMSA

from trainer import ClassifierTrainer
from lightning.pytorch.loggers import TensorBoardLogger

from utils import set_seed


def prepare_datasets_trial_stratified_fixed(eeg_data, eeg_label, train_size=16, batch_size=32, seed=42):
    """
    固定trial数量(如24),trial主标签分层划分train/test,保证每个集合类别均衡,无验证集。
    train_size: 训练集trial数量,其余为测试集
    """
    num_trials = len(eeg_data)
    assert train_size < num_trials, "train_size 必须小于trial总数"
    # 取每个trial的主标签
    trial_labels = [int(np.bincount(trial_label).argmax()) for trial_label in eeg_label]

    # 分层采样，保证类别均衡
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, train_size=train_size, random_state=seed)
    indices = np.arange(num_trials)
    train_idx, test_idx = next(sss.split(indices, trial_labels))
    train_indices = indices[train_idx]
    test_indices = indices[test_idx]

    # 打印trial主标签分布
    print_trial_label_distribution(train_indices, trial_labels, "训练集")
    print_trial_label_distribution(test_indices, trial_labels, "测试集")

    # 构建数据集
    train_dataset = TrialSelectDataset(eeg_data, eeg_label, train_indices)
    test_dataset = TrialSelectDataset(eeg_data, eeg_label, test_indices)

    # 计算训练集均值和方差
    with torch.no_grad():
        train_data = torch.stack([sample[0] for sample in train_dataset])
        train_mean = train_data.mean(dim=(0, 2), keepdim=False).unsqueeze(1)
        train_std = train_data.std(dim=(0, 2), keepdim=False).unsqueeze(1)

        train_std[train_std == 0] = 1

        def normalize(dataset):
            norm_samples = [((x - train_mean) / train_std, y) for x, y in dataset]
            return torch.utils.data.TensorDataset(
                torch.stack([x for x, y in norm_samples]),
                torch.stack([y for x, y in norm_samples])
            )
        train_dataset = normalize(train_dataset)
        test_dataset = normalize(test_dataset)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)
    return train_loader, test_loader

def print_trial_label_distribution(indices, labels, name):
    labels = [labels[i] for i in indices]
    print(f"{name} 选取的标签:", indices)
    print(f"{name} 标签分布:", np.bincount(labels))



if __name__ == '__main__':
    data_path = '/home/yuehao02/EEGDataSet/SEED/SEED_IV/eeg_raw_data/1/'
    seed = SEED_IV(data_path)

    split_time = 1  # 1s

    # 加载数据
    seed.load_mat_data(split_time=split_time)
    base_seed=42

    for subject_id in range(len(seed.eeg_data)):
        current_seed = base_seed + subject_id
        set_seed(current_seed)
        subject_data = seed.eeg_data[subject_id]   # List[trial][segments, 62, 200]
        subject_labels = seed.eeg_label[subject_id] # List[trial][segments]

        print(f"Subject {subject_id} trial数: {len(subject_data)}")


        train_dataloader, test_dataloader = prepare_datasets_trial_stratified_fixed(subject_data, subject_labels, train_size=20, batch_size=128, seed=current_seed)

        model = LMSA(chunk_size=200,
                    num_electrodes=62,
                    num_classes=4,
                    depth=9) 
        # 定义训练器
        trainer = ClassifierTrainer(model=model, 
                                    num_classes=4, 
                                    lr=1e-3, 
                                    accelerator='gpu', 
                                    devices=1, 
                                    metrics=['accuracy', 'f1score','kappa'])
        
        epoch=300

        # 训练和测试
        trainer.fit(train_loader=train_dataloader, 
                    val_loader=None, 
                    max_epochs=epoch, 
                    logger=TensorBoardLogger(save_dir=os.getcwd(), version=f'subject_train_{subject_id}', name=f"LMSA-{split_time}s-seed_iv-random_seed={base_seed}-epoch={epoch}"),
                    log_every_n_steps=5)
        
        trainer.test(test_loader=test_dataloader, 
                     logger=TensorBoardLogger(save_dir=os.getcwd(), version=f'subject_test_{subject_id}', name=f"LMSA-{split_time}s-seed_iv-random_seed={base_seed}-epoch={epoch}"),
                     log_every_n_steps=5)
