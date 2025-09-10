import os
from torch.utils.data import Dataset
import glob
from PIL import Image

# mura_dataset.py
class MURADataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.transform = transform
        for body_part in os.listdir(root_dir):
            body_path = os.path.join(root_dir, body_part)
            if not os.path.isdir(body_path):
                continue
            for patient in os.listdir(body_path):
                patient_path = os.path.join(body_path, patient)
                if not os.path.isdir(patient_path):
                    continue
                for study in os.listdir(patient_path):
                    study_path = os.path.join(patient_path, study)
                    if not os.path.isdir(study_path):
                        continue
                    label = 1 if "positive" in study.lower() else 0
                    for img_file in glob.glob(os.path.join(study_path, "*.png")):
                        self.samples.append((img_file, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label