import os
import numpy as np
from PIL import Image
import tifffile
from tqdm import tqdm
import shutil
import glob
import time
from huggingface_hub import hf_hub_download

# Use the specific snapshot directory to avoid HF API rate limits
SNAPSHOT_DIR = '/home/janani/.cache/huggingface/hub/datasets--elliotvincent--b-IAILD/snapshots/a4b5a8810aee0c47dc8a04d7bf209df39062fa2e'
DATA_ROOT = 'Vim/seg/data/b-IAILD'
HF_TOKEN = os.environ.get("HF_TOKEN")
RETRY_COUNT = 3
BACKOFF_FACTOR = 5

# Set this to False if your training code specifically requires 0/1 values
# For visual confirmation, 255 is much better.
SCALE_LABELS = True 

def process_file_with_retry(f, t2_path, l1_path, target_img, target_lbl):
    for attempt in range(RETRY_COUNT):
        try:
            # Ensure images are loaded. PIL's Image.open is lazy, so we convert to np.array to trigger download/load
            img1 = np.array(Image.open(f).convert('RGB'))
            img2 = np.array(Image.open(t2_path).convert('RGB'))
            label = np.array(Image.open(l1_path))
            
            fused = np.concatenate([img1, img2], axis=-1)
            tifffile.imwrite(target_img, fused)
            
            label_bin = (label > 0).astype(np.uint8)
            if SCALE_LABELS:
                label_bin = label_bin * 255
                
            Image.fromarray(label_bin).save(target_lbl)
            return True
        except Exception as e:
            if "429" in str(e) and attempt < RETRY_COUNT - 1:
                wait_time = BACKOFF_FACTOR * (2 ** attempt)
                print(f"\nRate limited (429) for {os.path.basename(f)}. Retrying in {wait_time}s... (Attempt {attempt+1}/{RETRY_COUNT})")
                time.sleep(wait_time)
            else:
                print(f"\nError processing {os.path.basename(f)}: {e}")
                return False
    return False

def prepare_biaild_split():
    print(f"Preparing b-IAILD dataset from local cache... (HF_TOKEN: {'Set' if HF_TOKEN else 'Not Set'})")
    
    t1_pattern = os.path.join(SNAPSHOT_DIR, 'img_t1/train/austin/*.tif')
    all_t1_files = sorted(glob.glob(t1_pattern))
    
    if not all_t1_files:
        print(f"No files found in {t1_pattern}")
        return
        
    print(f"Found {len(all_t1_files)} T1 files in cache. Filtering for complete triplets...")
    
    t1_files = []
    missing_files = []
    for f in all_t1_files:
        t2_path = f.replace('/img_t1/', '/img_t2/')
        l1_path = f.replace('/img_t1/', '/labels_t1/')
        if os.path.exists(t2_path) and os.path.exists(l1_path):
            t1_files.append(f)
        else:
            missing_files.append(os.path.basename(f))
            
    if missing_files:
        print(f"Skipping {len(missing_files)} incomplete triplets: {', '.join(missing_files)}")
    
    print(f"Total valid triplets for processing: {len(t1_files)}")
    
    # Split: 200 for train, the rest for val
    train_files = t1_files[:200]
    val_files = t1_files[200:]
    
    splits = {'train': train_files, 'val': val_files}
    
    for split_name, files in splits.items():
        print(f"Processing {split_name} split ({len(files)} images)...")
        img_dir = os.path.join(DATA_ROOT, split_name, 'images')
        lbl_dir = os.path.join(DATA_ROOT, split_name, 'labels')
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        
        for f in tqdm(files):
            filename = os.path.basename(f)
            t2_path = f.replace('/img_t1/', '/img_t2/')
            l1_path = f.replace('/img_t1/', '/labels_t1/')
            
            target_img = os.path.join(img_dir, filename)
            target_lbl = os.path.join(lbl_dir, filename.replace('.tif', '.png'))
            
            # Resume Support: skip if target files already exist
            if os.path.exists(target_img) and os.path.exists(target_lbl):
                continue
                
            process_file_with_retry(f, t2_path, l1_path, target_img, target_lbl)

if __name__ == "__main__":
    # Removed shutil.rmtree(DATA_ROOT) to allow resume capability
    prepare_biaild_split()
    print("\nDataset preparation complete!")
