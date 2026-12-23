import json
import os

import torch
from torch.utils.data import Dataset

class PTDataset(Dataset):
    def __init__(self, index_file, max_samples=None, max_seq_length=None):
        """
        Initialize dataset from index JSON file containing paths to individual .pt samples.
        
        Args:
            index_file: Path to {split}_indexes.json file containing list of sample paths
            max_samples: Limit the number of samples to load
            max_seq_length: Maximum sequence length for truncation (applied at load time)
        """
        with open(index_file, "r") as f:
            index_data = json.load(f)

        if isinstance(index_data, dict):
            self.sample_paths = index_data["sample_paths"]
        elif isinstance(index_data, list):
            self.sample_paths = index_data
        else:
            raise TypeError(
                f"Unsupported index file format in {index_file}: expected dict or list, got {type(index_data).__name__}"
            )

        # Index files written by scripts/prepare_data.py hold paths RELATIVE to the index file,
        # so a prepared tree survives being moved or mounted at a different point. Trees written
        # by the generator hold absolute paths; both work.
        index_dir = os.path.dirname(os.path.abspath(index_file))
        self.sample_paths = [
            p if os.path.isabs(p) else os.path.join(index_dir, p) for p in self.sample_paths
        ]

        if max_samples is not None:
            self.sample_paths = self.sample_paths[:max_samples]
        
        self.max_seq_length = max_seq_length

    @staticmethod
    def _truncate_sample(sample, max_seq_length):
        truncated = dict(sample)
        for key in ["input_ids", "attention_mask", "labels", "mm_token_type_ids"]:
            value = truncated.get(key)
            if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] > max_seq_length:
                truncated[key] = value[:max_seq_length].clone()
        return truncated

    def __len__(self):
        return len(self.sample_paths)

    def __getitem__(self, idx):
        sample = torch.load(self.sample_paths[idx], map_location="cpu")
        if self.max_seq_length is not None:
            sample = self._truncate_sample(sample, self.max_seq_length)
        return sample


# TODO: update this collate to actually support batching

# Per-image tensors some families store next to pixel_values (vlm_drawing/data/model_families.py
# extra_keys). Concatenated along dim 0 like pixel_values and passed to the model only when the
# batch has them: Gemma 4's vision tower needs image_position_ids, Qwen trees never store it.
OPTIONAL_IMAGE_KEYS = ("image_position_ids",)


class SimpleVisionCollator:
    def __init__(self, processor, max_seq_length=None):
            if processor.tokenizer.pad_token_id is None:
                raise Exception("Need to specify a pad_token_id")
            self.pad_token_id = processor.tokenizer.pad_token_id
            self.max_seq_length = max_seq_length
            print("Padding Token is: ", self.pad_token_id) # should be '<|endoftext|>'
    
    def __call__(self, batch):
        def _to_tensor(x, dtype):
            if torch.is_tensor(x):
                return x.detach().clone().to(dtype=dtype)
            return torch.tensor(x, dtype=dtype)
        
        max_len = max(sample["input_ids"].shape[0] for sample in batch) # each sample has size [seq_len]
        if self.max_seq_length is not None:
            max_len = min(max_len, self.max_seq_length)
        input_ids = []
        attention_mask = []
        labels = []
        pixel_values = []
        image_grid_thw = []
        mm_token_type_ids = []
        optional_image = {key: [] for key in OPTIONAL_IMAGE_KEYS}

        for sample in batch:
            if self.max_seq_length is not None and sample["input_ids"].shape[0] > self.max_seq_length:
                sample = PTDataset._truncate_sample(sample, self.max_seq_length)
            
            # determine pad length needed for this sample
            seq_len = sample["input_ids"].shape[0]
            pad_len = max_len - seq_len
            input_ids.append(
                _to_tensor(torch.cat([sample["input_ids"], torch.full((pad_len,), self.pad_token_id, dtype=torch.long)], dim=0), torch.long)
            )
            attention_mask.append(
                _to_tensor(torch.cat([sample["attention_mask"], torch.full((pad_len,), 0, dtype=torch.long)], dim=-1), torch.long)
            )
            labels.append(
                _to_tensor(torch.cat([sample["labels"], torch.full((pad_len,), -100, dtype=torch.long)], dim=-1), torch.long)
            )

            pv = sample["pixel_values"]
            pixel_values.append(pv.detach().clone() if torch.is_tensor(pv) else torch.tensor(pv))
            
            image_grid_thw.append(
                _to_tensor(sample["image_grid_thw"], torch.long)
            )
            mm_token_type_ids.append(
                _to_tensor(torch.cat([sample["mm_token_type_ids"], torch.full((pad_len,), 0, dtype=torch.long)], dim=-1), torch.long)
            )
            for key, values in optional_image.items():
                value = sample.get(key)
                if torch.is_tensor(value) and value.numel() > 0:  # empty for text-only samples
                    values.append(value)

        merged_pixel_values = torch.cat(pixel_values, dim=0)
        merged_image_grid_thw = torch.cat(image_grid_thw, dim=0)
        has_images = merged_pixel_values.numel() > 0

        out = {
            "input_ids": _to_tensor(torch.stack(input_ids, dim=0), torch.long),
            "attention_mask": _to_tensor(torch.stack(attention_mask, dim=0), torch.long),
            "labels": _to_tensor(torch.stack(labels, dim=0), torch.long),
            "pixel_values": merged_pixel_values if has_images else None,
            # empty for families without a Qwen grid (Gemma 4): pass None, not a [0] tensor
            "image_grid_thw": _to_tensor(merged_image_grid_thw, torch.long) if merged_image_grid_thw.numel() > 0 else None,
            "mm_token_type_ids": _to_tensor(torch.stack(mm_token_type_ids, dim=0), torch.long)
        }
        for key, values in optional_image.items():
            if values:
                out[key] = torch.cat(values, dim=0)
        return out
        

