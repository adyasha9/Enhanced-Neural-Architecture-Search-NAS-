
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image
import json
import os

class VQADataset(Dataset):
    def __init__(self, ann_file, img_dir, tokenizer=None, img_size=224, prompt_template="User: <image>\n{question}\nAssistant:"):
        self.img_dir = img_dir
        self.img_size = img_size
        self.prompt_template = prompt_template
        self.tokenizer = tokenizer
        
        # Load annotations
        if ann_file and os.path.exists(ann_file):
            with open(ann_file, 'r') as f:
                self.data = json.load(f)
        else:
            raise FileNotFoundError(f"Annotation file not found: {ann_file}")

        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.481, 0.457, 0.408], std=[0.268, 0.261, 0.275]) # CLIP standards
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img_path = os.path.join(self.img_dir, item['image_id']) # simplified
        
        try:
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = torch.zeros(3, self.img_size, self.img_size)

        question = item['question']
        text_input = self.prompt_template.format(question=question)
        
        # If tokenizer is provided, tokenized. Else return raw text.
        if self.tokenizer:
            input_ids = self.tokenizer(text_input, return_tensors='pt', padding='max_length', truncation=True, max_length=128).input_ids[0]
        else:
            input_ids = text_input # Raw text if no tokenizer
            
        target = item.get('answer', '') # For training, we need answer logic
        
        return {
            'image': image,
            'input_ids': input_ids,
            'target': target
        }

class MockVQADataset(Dataset):
    def __init__(self, length=100, img_size=224):
        self.length = length
        self.img_size = img_size
        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor()
        ])
    
    def __len__(self):
        return self.length
        
    def __getitem__(self, idx):
        # random image
        image = torch.randn(3, self.img_size, self.img_size)
        return {
            'image': image,
            'input_ids': torch.randint(0, 1000, (32,)),
            'target': "yes"
        }
