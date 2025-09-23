import os
import glob
from pathlib import Path
from datasets import Dataset, DatasetDict, Image

TRAIN_IMAGES_DIR = "/ocean/projects/cis240120p/emilian/triage_data/person-det-benchmark/f8-v2/data/split-clean-pad/train/images"
VAL_IMAGES_DIR = "/ocean/projects/cis240120p/emilian/triage_data/person-det-benchmark/f8-v2/data/split-clean-pad/val/images"
# MASKS_DIR = "/ocean/projects/cis240120p/emilian/triage_data/person-det-benchmark/f8-v2/person_masks_gray_padded_v2"
MASKS_DIR = "/ocean/projects/cis240120p/emilian/triage_data/person-det-benchmark/f8-v2/person_masks_gray_padded_v3" 
REPO_NAME = "james-emi/dtc-year1-personidis1"

SEMANTIC_CLASS_TO_ID = {
    "person": 1,
    "background": 0,
}

def get_image_paths(directory, extensions=['.jpg', '.jpeg', '.png']):
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(directory, f"*{ext}")))
        image_paths.extend(glob.glob(os.path.join(directory, f"*{ext.upper()}")))
    return sorted(image_paths)

def find_matching_mask(image_path, masks_dir):
    image_name = Path(image_path).stem  # Get filename without extension
    
    # Common mask file patterns - adjust these based on your naming convention
    possible_mask_names = [
        f"{image_name}.png",
        # f"{image_name}_mask.png",
        # f"{image_name}_label.png",
        # f"{image_name}_gt.png",
        # f"{image_name}.jpg",  # in case masks are jpg
    ]
    
    for mask_name in possible_mask_names:
        mask_path = os.path.join(masks_dir, mask_name)
        if os.path.exists(mask_path):
            return mask_path
    print(f"Warning: No mask found for {image_name}")
    return None

def create_image_label_pairs(image_dir, masks_dir):
    image_paths = get_image_paths(image_dir)
    image_label_pairs = []

    for image_path in image_paths:
        mask_path = find_matching_mask(image_path, masks_dir)
        if mask_path:
            image_label_pairs.append((image_path, mask_path))

    return image_label_pairs

def create_dataset(image_label_pairs):
    if not image_label_pairs:
        raise ValueError('No valid image-label pairs found!')
    
    image_paths, label_paths = zip(*image_label_pairs)

    # Create the semantic_class_to_id list - same mapping for each row
    semantic_mappings = [SEMANTIC_CLASS_TO_ID] * len(image_paths)

    dataset = Dataset.from_dict({
        "image": list(image_paths),
        "annotation": list(label_paths),
        "semantic_class_to_id": semantic_mappings
    })

    dataset = dataset.cast_column("image", Image())
    dataset = dataset.cast_column("annotation", Image())

    return dataset

def main():
    print('Creating train set...')
    train_pairs = create_image_label_pairs(TRAIN_IMAGES_DIR, MASKS_DIR)
    print(f"Found {len(train_pairs)} train image-mask pairs")

    print("Creating validation dataset...")
    val_pairs = create_image_label_pairs(VAL_IMAGES_DIR, MASKS_DIR)
    print(f"Found {len(val_pairs)} validation image-mask pairs")

    if not train_pairs or not val_pairs:
        print("Error: No valid pairs found. Please check your paths and file naming.")
        return
    
    train_dataset = create_dataset(train_pairs)
    val_dataset = create_dataset(val_pairs)

    dataset_dict = DatasetDict({
        "train": train_dataset,
        "validation": val_dataset
    })

    print(f'Dataset info:')
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Features: {dataset_dict['train'].features}")

    print(f"Sample semantic_class_to_id: {train_dataset[0]['semantic_class_to_id']}")

    # Push to hub (make sure you've run `huggingface-cli login` first)
    print(f"Pushing dataset to {REPO_NAME}...")
    try:
        dataset_dict.push_to_hub(REPO_NAME)
        print("Dataset successfully uploaded to Hugging Face Hub!")
    except Exception as e:
        print(f"Error uploading to hub: {e}")
        print("Make sure you've authenticated with: huggingface-cli login")
    
    # Optional: Save dataset locally before uploading
    dataset_dict.save_to_disk("./hf_data/dtc-year1-person")
    # Optional: Load and verify the dataset
    # from datasets import load_dataset
    # dataset = load_dataset(REPO_NAME)
    # print(dataset)
    
if __name__ == "__main__":
    main()

    


