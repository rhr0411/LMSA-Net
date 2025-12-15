import os
import scipy.io as sio
import numpy as np

class DEAP:
    def __init__(self, data_path):
        self.data_path = data_path
        self.eeg_data = None
        self.labels = None
        
        # DEAP的32个EEG通道名称
        self.eeg_channels = ['Fp1', 'AF3', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1', 'P3', 'P7', 'PO3',
                               'O1', 'Oz', 'Pz', 'Fp2', 'AF4', 'Fz', 'F4', 'F8', 'FC6', 'FC2', 'Cz', 'C4', 'T8', 'CP6',
                               'CP2', 'P4', 'P8', 'PO4', 'O2']

        self.TS = ['Fp1', 'AF3', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1', 'P3', 'P7', 'PO3','O1',
                   'Fp2', 'AF4', 'F4', 'F8', 'FC6', 'FC2', 'C4', 'T8', 'CP6', 'CP2', 'P4', 'P8', 'PO4', 'O2']

    def load_data(self, split_time=1, use_baseline=False):
        """
        加载DEAP数据集
        Args:
            split_time: 分割时间长度(秒)
            use_baseline: 是否使用基线数据(DEAP数据的前3秒是基线)
        """
        # 获取所有数据文件
        file_list = [f for f in os.listdir(self.data_path) if f.startswith('s') and f.endswith('.mat')]
        file_list = sorted(file_list, key=lambda x: int(x[1:3]))  # 按被试编号排序
        
        num_subjects = len(file_list)
        num_trials = 40  # DEAP每个被试有40个trials
        
        # 初始化存储结构
        all_eeg_data = []
        all_labels = []
        
        for file_name in file_list:
            subject_id = int(file_name[1:3]) - 1  # 被试编号从0开始
            print(f"加载数据: {file_name}, 被试: {subject_id + 1}")
            
            # 加载.mat文件
            data = sio.loadmat(os.path.join(self.data_path, file_name))
            
            # 提取EEG数据和标签
            # DEAP数据结构: data包含'data'和'labels'等字段
            eeg_data = data['data']  # 形状: [40, 40, 8064] - [trials, channels, time_points]
            labels = data['labels']  # 形状: [40, 4] - [trials, (valence, arousal, dominance, liking)]
            
            # 处理每个trial
            subject_trials = []
            subject_trial_labels = []
            
            for trial_idx in range(num_trials):
                # 获取当前trial的EEG数据 - 只取前32个EEG通道，忽略后8个其他生理信号
                trial_eeg = eeg_data[trial_idx, :32, :]  # [32, 8064] - 只使用EEG通道
                
                # 获取当前trial的标签（使用valence和arousal）
                trial_label = labels[trial_idx][:2]  # [valence, arousal]
                
                # 分割数据
                segmented_data, segmented_labels = self.split_trial_data(
                    trial_eeg, trial_label, split_time, use_baseline)
                
                subject_trials.append(segmented_data)
                subject_trial_labels.append(segmented_labels)
            
            all_eeg_data.append(subject_trials)
            all_labels.append(subject_trial_labels)
        
        # 转换为numpy数组并重新组织维度
        self.eeg_data = np.array(all_eeg_data)  # [subjects, trials, segments, 32, time_points]
        self.labels = np.array(all_labels)      # [subjects, trials, segments, 2]
        
        print(f"数据加载完成: eeg_data.shape={self.eeg_data.shape}, labels.shape={self.labels.shape}")
        print(f"使用32个EEG通道，已去除其他生理信号通道")
        
        return self.eeg_data, self.labels
    
    def split_trial_data(self, trial_eeg, trial_label, split_time=1, use_baseline=False):
        """
        分割单个trial的数据
        Args:
            trial_eeg: 单个trial的EEG数据 [32, 8064] - 只包含EEG通道
            trial_label: 单个trial的标签 [valence, arousal]
            split_time: 分割时间长度（秒）
            use_baseline: 是否使用基线数据
        Returns:
            segmented_data: 分割后的数据 [segments, 32, time_points]
            segmented_labels: 分割后的标签 [segments, 2]
        """
        sampling_rate = 128  # DEAP采样率为128Hz
        total_seconds = 63   # DEAP每个trial总时长63秒（3秒基线 + 60秒刺激）
        baseline_seconds = 3  # 基线时长3秒
        
        if use_baseline:
            # 使用全部数据（包括基线）
            start_point = 0
            data_seconds = total_seconds
        else:
            # 跳过基线数据，只使用刺激期间的数据
            start_point = baseline_seconds * sampling_rate
            data_seconds = total_seconds - baseline_seconds
        
        # 计算分割参数
        points_per_segment = split_time * sampling_rate
        total_segments = data_seconds // split_time
        
        # 提取有效数据
        valid_data = trial_eeg[:, start_point:start_point + data_seconds * sampling_rate]
        
        # 初始化分割后的数据
        segmented_data = np.zeros((total_segments, valid_data.shape[0], points_per_segment))
        segmented_labels = np.zeros((total_segments, 2))
        
        # 分割数据
        for seg_idx in range(total_segments):
            start_idx = seg_idx * points_per_segment
            end_idx = start_idx + points_per_segment
            
            segmented_data[seg_idx] = valid_data[:, start_idx:end_idx]
            segmented_labels[seg_idx] = trial_label  # 每个片段使用相同的trial标签
        
        return segmented_data, segmented_labels
    
    def convert_to_categorical(self, label_type='valence', threshold=5.0):
        """
        将连续标签转换为二分类标签
        
        Args:
            label_type: 标签类型
                - 'valence': 使用效价进行二分类
                - 'arousal': 使用唤醒度进行二分类
            threshold: 阈值,大于阈值为1,小于等于为0
        
        Returns:
            categorical_labels: 二分类标签 [subjects, trials, segments, 1]
        """
        
        if label_type == 'valence':
            # 使用效价进行二分类
            labels_data = self.labels[..., 0]  # [subjects, trials, segments]
        elif label_type == 'arousal':
            # 使用唤醒度进行二分类
            labels_data = self.labels[..., 1]  # [subjects, trials, segments]
        else:
            raise ValueError(f"不支持的标签类型: {label_type}，只支持 'valence' 或 'arousal'")
        
        # 创建二分类标签
        categorical_labels = np.zeros_like(labels_data, dtype=int)
        categorical_labels[labels_data > threshold] = 1
        
        # 增加一个维度以保持一致性
        categorical_labels = categorical_labels[..., np.newaxis]
        
        print(f"二分类标签转换完成: 类型={label_type}, 阈值={threshold}, 形状={categorical_labels.shape}")
        
        # 输出标签分布
        unique, counts = np.unique(categorical_labels, return_counts=True)
        distribution = dict(zip(unique, counts))
        print(f"标签分布: {distribution}")
        
        return categorical_labels
    
    def get_data_shape(self):
        """返回数据形状"""
        if self.eeg_data is not None and self.labels is not None:
            return {
                'eeg_data': self.eeg_data.shape,
                'labels': self.labels.shape
            }
        else:
            return "数据未加载"
    
    def get_channel_info(self):
        """返回通道信息"""
        return self.eeg_channels
    
    def reorder_channels_to_TS(self, data):
        """
        将EEG数据的通道顺序重新排列为目标顺序 (self.TS)，并只保留目标通道。
        
        Args:
            data: EEG数据，形状为 [subjects, trials, segments, 32, time_points] 或类似，
                  其中32为原始通道数。
        
        Returns:
            reordered_data: 重新排列后的数据，形状为 [..., 28, time_points]，
                            通道顺序匹配 self.TS。
        """
        # 获取目标通道 (self.TS) 在原始通道列表 (self.eeg_channels) 中的索引
        indices = [self.eeg_channels.index(ch) for ch in self.TS]
        
        # 使用索引重新排列通道维度 (假设通道在倒数第二维)
        reordered_data = data[..., indices, :]
        
        print(f"通道重新排列完成: 从 {len(self.eeg_channels)} 个通道减少到 {len(self.TS)} 个通道")
        print(f"目标通道顺序: {self.TS}")
        
        return reordered_data


# 使用示例
if __name__ == '__main__':
    data_path = '/home/yuehao02/EEGDataSet/DEAP/data_preprocessed_matlab/'  # 替换为实际的DEAP数据路径
    
    deap = DEAP(data_path)
    
    # 加载数据，分割为1秒片段，不使用基线数据
    eeg_data, labels = deap.load_data(split_time=1, use_baseline=False)

    eeg_data = deap.reorder_channels_to_TS(eeg_data)

    print(f"EEG数据形状: {eeg_data.shape}")
    print(f"标签形状: {labels.shape}")
    
    # 将连续标签转换为分类标签
    valence_labels = deap.convert_to_categorical(label_type='valence', threshold=5.0)
    arousal_labels = deap.convert_to_categorical(label_type='arousal', threshold=5.0)
    
    # 获取通道信息
    channels = deap.get_channel_info()
    print(f"EEG通道数: {len(channels)}")
    print(f"通道名称: {channels}")
    
    # 数据形状信息
    print(f"数据形状: {deap.get_data_shape()}")