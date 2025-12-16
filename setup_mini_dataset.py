
import os
import json
import argparse
import urllib.request
import zipfile
import shutil

def download_file(url, dest):
    print(f"Downloading {url}...")
    with urllib.request.urlopen(url) as response, open(dest, 'wb') as out_file:
        shutil.copyfileobj(response, out_file)

def run(args):
    # 1. Setup Dirs
    base_dir = args.output_dir
    img_dir = os.path.join(base_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    
    # 2. URLs
    q_url = "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Train_mscoco.zip" # Using Train for structure, but Val is smaller. Let's use Val for speed.
    q_url = "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip"
    a_url = "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip"
    
    q_zip = os.path.join(base_dir, "questions.zip")
    a_zip = os.path.join(base_dir, "annotations.zip")
    
    # 3. Download JSONs
    if not os.path.exists(q_zip):
        download_file(q_url, q_zip)
    if not os.path.exists(a_zip):
        download_file(a_url, a_zip)
        
    # 4. Extract
    print("Extracting JSONs...")
    with zipfile.ZipFile(q_zip, 'r') as z:
        z.extractall(base_dir)
        q_file = z.namelist()[0]
    with zipfile.ZipFile(a_zip, 'r') as z:
        z.extractall(base_dir)
        a_file = z.namelist()[0]
        
    # 5. Load and Filter
    print("Loading JSONs...")
    with open(os.path.join(base_dir, q_file), 'r') as f:
        q_data = json.load(f)
    with open(os.path.join(base_dir, a_file), 'r') as f:
        a_data = json.load(f)
        
    questions = q_data['questions']
    annotations = a_data['annotations']
    qid2ann = {ann['question_id']: ann for ann in annotations}
    
    print(f"Selecting first {args.count} images...")
    
    selected_images = set()
    mini_data = []
    
    # Collect unique images until count
    count = 0
    # Group by image
    img_questions = {}
    for q in questions:
        img_id = q['image_id']
        if img_id not in img_questions:
            img_questions[img_id] = []
        img_questions[img_id].append(q)
        
    # Take first N images
    target_img_ids = list(img_questions.keys())[:args.count]
    
    for img_id in target_img_ids:
        # Download Image
        # COCO Val 2014 URL: http://images.cocodataset.org/val2014/COCO_val2014_{id}.jpg
        file_name = f"COCO_val2014_{img_id:012d}.jpg"
        img_url = f"http://images.cocodataset.org/val2014/{file_name}"
        save_path = os.path.join(img_dir, file_name)
        
        if not os.path.exists(save_path):
            try:
                download_file(img_url, save_path)
            except Exception as e:
                print(f"Failed to download {img_url}: {e}")
                continue
        
        # Add matching questions to mini dataset
        for q in img_questions[img_id]:
            entry = {
                'question_id': q['question_id'],
                'image_id': file_name, # Relative path to img_dir
                'question': q['question']
            }
            ann = qid2ann.get(q['question_id'])
            if ann:
                entry['answer'] = ann['multiple_choice_answer']
                
            mini_data.append(entry)
            
    # 6. Save mini json
    out_json = os.path.join(base_dir, "mini_train.json")
    with open(out_json, 'w') as f:
        json.dump(mini_data, f, indent=2)
        
    print(f"\nDone! Mini dataset info:")
    print(f"  Images: {len(target_img_ids)} in {img_dir}")
    print(f"  Entries: {len(mini_data)} in {out_json}")
    
    print("\nUpdate your config.json with:")
    print(f'  "train_ann": "{os.path.abspath(out_json)}"')
    print(f'  "img_dir": "{os.path.abspath(img_dir)}"')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=50, help="Number of images to download")
    parser.add_argument("--output_dir", default="mini_dataset", help="Where to save data")
    args = parser.parse_args()
    run(args)
