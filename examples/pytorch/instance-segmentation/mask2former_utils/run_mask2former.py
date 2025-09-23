import argparse
import os
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
from glob import glob
from tqdm import tqdm

def get_person_mask(results, processor):
    # Resolve person label id from the processor config
    label2id = getattr(processor, 'label2id', None)
    if not label2id:
        # Fallback to common default if not available
        person_label_id = 1
    else:
        # label2id can be dict name->id
        person_label_id = label2id.get('person', 1)

    person_segment_ids = []
    for segment in results['segments_info']:
        if int(segment['label_id']) == int(person_label_id):
            person_segment_ids.append(segment['id'])

    if not person_segment_ids:
        print("No 'person' found in the image.")
        return None
    
    # Now compare the sizes of all the masks corresponding to these IDs
    largest_mask = None
    largest_area = 0

    for person_segment_id in person_segment_ids:
        # Create a mask for the 'person'
        mask = (results['segmentation'].numpy() == person_segment_id)
        mask_area = np.count_nonzero(mask)  # Count the non-zero pixels

        if mask_area > largest_area:
            largest_area = mask_area
            largest_mask = mask

    if largest_mask is None:
        print("No valid 'person' mask found.")
        return None

    visual_mask = (largest_mask * 255).astype(np.uint8)
    visual_mask = Image.fromarray(visual_mask)

    return visual_mask

def visualize_map(image, segmentation_map):
    id2color = {255: (255, 0, 255)}  # magenta for person (mask values are 255, not 0)
    color_seg = np.zeros((segmentation_map.shape[0], segmentation_map.shape[1], 3), dtype=np.uint8)
    for label, color in id2color.items():
        color_seg[segmentation_map == label, :] = color
    img = np.array(image) * 0.5 + color_seg * 0.5
    img = img.astype(np.uint8)

    return img

def main(args):
    print("Starting script...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')

    # Check if input directory exists
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory does not exist: {args.input_dir}")
        return

    print(f"Loading Mask2Former from {args.model_path}!!")
    try:
        processor = AutoImageProcessor.from_pretrained(args.model_path)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(args.model_path).to(device)
        print("Success - Loaded Mask2Former!!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Create output directories
    mask_dir = os.path.join(args.output_dir, 'masks')
    overlay_dir = os.path.join(args.output_dir, 'overlays')
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)
    print(f"Created output directories: {mask_dir}, {overlay_dir}")

    # Get image paths and filter for common image extensions
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob(os.path.join(args.input_dir, ext)))
        image_paths.extend(glob(os.path.join(args.input_dir, ext.upper())))
    
    print(f'Found {len(image_paths)} images to process.')
    
    if len(image_paths) == 0:
        print("No images found! Check your input directory path.")
        return

    processed_count = 0
    success_count = 0

    for image_path in tqdm(image_paths, desc="processing images"):
        processed_count += 1
        try:
            print(f"Processing: {os.path.basename(image_path)}")
            
            # Fixed: RGB not RBG
            image = Image.open(image_path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to(device)

            print("Running Mask2Former model forward pass...")
            with torch.no_grad():
                outputs = model(**inputs)
            print("Done running Mask2Former model forward pass.")

            results = processor.post_process_instance_segmentation(
                outputs, target_sizes=[image.size[::-1]], threshold=0.5  # Lowered threshold
            )[0]
            
            print(f"Found {len(results['segments_info'])} segments")
            
            person_mask = get_person_mask(results, processor)

            if person_mask is not None:
                base_filename = os.path.basename(image_path)
                name, ext = os.path.splitext(base_filename)
                
                # Save mask
                mask_output_path = os.path.join(mask_dir, f"{name}_mask.png")
                person_mask.save(mask_output_path)
                print(f"Saved mask: {mask_output_path}")

                # Save overlay
                overlay_image = visualize_map(image, np.array(person_mask))
                overlay_output_path = os.path.join(overlay_dir, f"{name}_overlay.png")
                Image.fromarray(overlay_image).save(overlay_output_path)
                print(f"Saved overlay: {overlay_output_path}")
                
                success_count += 1
            else:
                print("No person mask generated for this image.")
            
        except Exception as e:
            print(f'Failed to process {image_path}: {e}')
            import traceback
            traceback.print_exc()

    print(f"\nProcessing complete!")
    print(f"Total images processed: {processed_count}")
    print(f"Successfully generated masks: {success_count}")
               
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run Mask2Former for person segmentation.")
    parser.add_argument('--input-dir', type=str, required=True, help="Directory containing input images")
    parser.add_argument('--output-dir', type=str, required=True, help="Directory to save output masks and overlays")
    parser.add_argument('--model-path', type=str, default="facebook/mask2former-swin-large-coco-panoptic", 
                       help="Hugging Face model path")
    
    args = parser.parse_args()
    main(args)