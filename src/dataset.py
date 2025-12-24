import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
import pandas as pd
from PIL import Image


class VQADataset(Dataset):
    def __init__(self,
                 df,
                 img_dir,
                 tokenizer,
                 transform,
                 max_len,
                 answer_to_idx=None,
                 is_test=False):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_len = max_len
        self.answer_to_idx = answer_to_idx
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Image
        img_path = self.img_dir / row['image']
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        # Text
        encoding = self.tokenizer(
            str(row['question']),
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        item = {
            'image': image,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'id': row['ID']  # for submission
        }

        if not self.is_test:
            ans = str(row['answer']).lower().strip()
            item['label'] = torch.tensor(self.answer_to_idx[ans], dtype=torch.long)

        return item


def prepare_data(config, test_size=0.15):
    full_train_df = pd.read_csv(config.TRAIN_CSV)
    test_df = pd.read_csv(config.TEST_CSV)

    # dict (Answer -> ID)
    # Top-N most frequent answers, other unk
    full_train_df['answer_norm'] = full_train_df['answer'].str.lower().str.strip()
    top_answers = full_train_df['answer_norm'].value_counts().head(config.NUM_CLASSES).index.tolist()

    answer_to_idx = {ans: i for i, ans in enumerate(top_answers)}
    idx_to_answer = {i: ans for ans, i in answer_to_idx.items()}

    # Filter answers only in top-k
    train_filtered = full_train_df[full_train_df['answer_norm'].isin(top_answers)].copy()

    train_df, val_df = train_test_split(train_filtered, test_size=test_size, random_state=42, stratify=train_filtered['answer_norm'])

    print(f"Train samples: {len(train_df)}")
    print(f"Val samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")

    return train_df, val_df, test_df, answer_to_idx, idx_to_answer
