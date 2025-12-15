from torch.utils.data import Dataset
import torch

class TrialSelectDataset(Dataset):
    def __init__(self, eeg_data, eeg_label, trial_indices):
        self.samples = []
        self.labels = []
        for trial_id in trial_indices:
            trial_data = eeg_data[trial_id]      # [segments, 62, 200]
            trial_label = eeg_label[trial_id]    # [segments]
            for seg, lbl in zip(trial_data, trial_label):
                self.samples.append(torch.tensor(seg, dtype=torch.float32))
                self.labels.append(torch.tensor(lbl, dtype=torch.long))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]