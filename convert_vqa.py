
import json
import argparse
import os

def load_json(path):
    print(f"Loading {path}...")
    with open(path, 'r') as f:
        return json.load(f)

def run(args):
    # 1. Load Questions
    # VQAv2 Questions: {"questions": [{"validation": ..., "image_id": ..., "question": ..., "question_id": ...}, ...]}
    q_data = load_json(args.questions)
    questions = q_data['questions']
    
    # 2. Load Annotations
    # VQAv2 Annotations: {"annotations": [{"answer": ..., "image_id": ..., "question_id": ...}, ...]}
    test_mode = False
    if args.annotations:
        a_data = load_json(args.annotations)
        annotations = a_data['annotations']
    else:
        print("No annotations provided. processing in test mode (no answers).")
        test_mode = True
        annotations = []

    # Map question_id to annotation
    if not test_mode:
        print("Mapping annotations...")
        qid2ann = {ann['question_id']: ann for ann in annotations}
    
    # 3. Merge
    print("Merging data...")
    merged_data = []
    
    for q in questions:
        entry = {
            'question_id': q['question_id'],
            'image_id': f"COCO_{args.split}_{q['image_id']:012d}.jpg", # VQAv2 naming convention
            'question': q['question']
        }
        
        if not test_mode:
            ann = qid2ann.get(q['question_id'])
            if ann:
                # VQAv2 has multiple answers. We usually pick the most frequent or "multiple_choice_answer".
                entry['answer'] = ann['multiple_choice_answer']
            else:
                continue # Skip if no annotation found?
                
        merged_data.append(entry)
        
    # 4. Save
    print(f"Saving {len(merged_data)} entries to {args.output}...")
    with open(args.output, 'w') as f:
        json.dump(merged_data, f, indent=2)
    print("Done.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--questions', required=True, help='Path to VQAv2 questions json')
    parser.add_argument('--annotations', help='Path to VQAv2 annotations json (optional for test)')
    parser.add_argument('--full-image-path', action='store_true', help='If set, image_id will contain provided dir')
    parser.add_argument('--split', default='train2014', help='COCO Split name (e.g. train2014)')
    parser.add_argument('--output', required=True, help='Output path for merged JSON')
    args = parser.parse_args()
    run(args)
