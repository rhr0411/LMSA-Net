"""
This script prepares the seed_iv data for model.
1. 读取.mat文件数据
2. 分割成1s不重叠的片段
"""
import scipy.io as sio
import os
import numpy as np

class SEED_IV():
    def __init__(self, data_path):
        """
        eeg_data: List[List[np.ndarray]]  # [subject][trial][segments, 62, 200]
        eeg_label: List[List[np.ndarray]] # [subject][trial][segments]
        """
        self.data_path = data_path
        self.eeg_data = None  # [subject][trial][segments, 62, 200]
        self.eeg_label = None  # [subject][trial][segments]
        self.labels = [1,2,3,0,2,0,0,1,0,1,2,1,1,1,2,3,2,2,3,3,0,3,0,3]  
    def load_mat_data(self, split_time=1):
        """
        读取 .mat 文件数据
        :param file_name: 文件名
        :return: 数据
        """
        file_list = [f for f in os.listdir(self.data_path) if f.endswith('.mat')]  #[id_date.mat] id:1-15

        # 按照被试编号排序
        file_sorted_list = sorted(file_list, key=lambda x: (int(x.split('_')[0])))
        
        self.eeg_data = [] # [subject,trial,segments,62,200hz]
        self.eeg_label = [] # [subject,trial,segments]
        subject = 0
        for file_name in file_sorted_list:
            subject = subject + 1
            file_path = os.path.join(self.data_path, file_name)
            # 读取数据
            raw_data, raw_label = self.load_one_data(file_path,split_time) 
            # 将数据和标签添加到 eeg_data 和 labels 中
            self.eeg_data.append(raw_data)
            self.eeg_label.append(raw_label)

            print(f"加载数据: subject:{subject},试验:{len(raw_data)}")
        print(f"数据加载完成: {len(self.eeg_data)} subjects, {len(self.eeg_label)} labels")
       

    def load_one_data(self,file_path,split_time=1):
        """
        读取 .mat 文件数据
        :param file_name: 文件名
        :return: 数据
        """
        data = sio.loadmat(file_path)
        keys = list(data.keys())[3:]
        print(keys)
        # 读取数据
        raw_data = []
        raw_label = []
        for i in range(len(keys)):
            trial_data = data[keys[i]] # [62,time]
            segmented_data, segmented_label = self.split_data(trial_data, self.labels[i],split_time)
            print(f"加载数据: {file_path},试验:{i+1},分段:{segmented_data.shape[0]}")
            raw_data.append(segmented_data)
            raw_label.append(segmented_label)
        
        return raw_data,raw_label #[trials,segments,62,200hz] ,[trials,segments]

    def split_data(self, data, label,split_time=1):
        """
        将数据分割成 1s 不重叠的片段
        """
        data = np.array(data)
        split_num = int(data.shape[1] / (200 * split_time))  # 每段 split_time 秒（200 Hz）

        # 初始化分割后的数据和标签
        segmented_data = np.empty((split_num, data.shape[0], 200*split_time))  # [segments, 62, 200hz]
        segmented_label = np.full((split_num), label)  # 每段的标签与原始标签一致

        for tmp_num in range(split_num):
            segmented_data[tmp_num, :, :] = data[:, tmp_num * 200*split_time:(tmp_num + 1) * 200*split_time]

        return segmented_data, segmented_label  # [segments, 62, 200hz], [segments]
    



if __name__ == '__main__':
    data_path = '/home/yuehao02/EEGDataSet/SEED/SEED_IV/eeg_raw_data/1/'
    seed = SEED_IV(data_path)
    seed.load_mat_data()
    
